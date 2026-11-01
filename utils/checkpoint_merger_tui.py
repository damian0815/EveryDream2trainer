#!/usr/bin/env python3
"""
Interactive terminal UI in front of ``utils/checkpoint_merger_individual.py``.

    python utils/checkpoint_merger_tui.py [--root <folder>] [--root_regex <pattern>]

Walks ``--root`` (default: current directory), keeps the ``*.safetensors`` files that
look like transformer checkpoints (state dicts containing ``transformer_blocks.*``
keys, which is what ``checkpoint_merger_individual.merge_safetensors`` understands),
shows them as a checkbox list, gives you one editable alpha per selected file
(plus optional ``ZEROS`` slots), an output path box, an optional blockwise ramp, and
then runs the merge in a worker thread with a live progress bar.

Browsing and scanning only need the standard library; ``torch`` and ``safetensors``
are imported lazily when a merge is actually started.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import json
import locale
import os
import re
import shlex
import struct
import sys
import threading
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

try:  # curses is stdlib on macOS/Linux, missing on Windows unless windows-curses.
    import curses
except ImportError as _curses_error:  # pragma: no cover - platform dependent
    curses = None
    _CURSES_IMPORT_ERROR: Optional[BaseException] = _curses_error
else:
    _CURSES_IMPORT_ERROR = None

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

SAFETENSORS_EXTENSION = ".safetensors"
TRANSFORMER_KEY_MARKER = "transformer_blocks"

# Mirrors checkpoint_merger_individual.ZEROS_MARKER (imported lazily, so the UI must
# not need torch just to know the placeholder name). Checked against the merger in
# load_merger_module() before a merge runs.
ZEROS_MARKER = "ZEROS"

MAX_HEADER_BYTES = 64 * 1024 * 1024  # sanity limit for the JSON header we read
_HEADER_LENGTH = struct.Struct("<Q")

# Folders never worth walking on a training box (slow filesystem, huge venvs).
SKIP_DIR_NAMES = {
    ".venv", "venv", ".env", "env", "node_modules", "__pycache__", ".git", ".hg",
    ".svn", "site-packages", "dist-packages", ".cache", ".local", ".npm", ".rustup",
    ".cargo", "proc", "sys", "dev", "run",
}
SKIP_DIR_SUFFIXES = (".egg-info", ".dist-info")

NUMERIC_CHARS = set("0123456789.+-eE")
WEIGHT_VALUE_WIDTH = 12  # columns of the editable number cell in a weight row
FIXED_VALUE_WIDTH = 200  # the output/ramp boxes are only limited by the pane width

MIN_WIDTH = 60
MIN_HEIGHT = 18

# ---------------------------------------------------------------------------
# discovery: safetensors headers and tree walking
# ---------------------------------------------------------------------------


def read_safetensors_header(path: str) -> dict:
    """Return the JSON header of a safetensors file without importing torch.

    The layout is: 8-byte little-endian header length, that many bytes of JSON
    describing each tensor, then the tensor data. Reading just the header keeps this
    cheap enough to run over thousands of checkpoints on a slow disk.
    """
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError("too short to be a safetensors file")
        (header_length,) = _HEADER_LENGTH.unpack(raw_length)
        if header_length <= 0 or header_length > MAX_HEADER_BYTES:
            raise ValueError(f"implausible header length ({header_length} bytes)")
        handle.seek(8)
        raw_header = handle.read(header_length)
        if len(raw_header) != header_length:
            raise ValueError("truncated safetensors header")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"unreadable safetensors header: {error}") from error
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a JSON object")
    return header


def tensor_keys(header: dict) -> List[str]:
    return sorted(key for key in header if key != "__metadata__")


def max_block_index_of(keys: Sequence[str]) -> Optional[int]:
    """Highest ``transformer_blocks.<n>`` index in a key set, or None if there is none."""
    indexes = []
    for key in keys:
        if TRANSFORMER_KEY_MARKER in key:
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                indexes.append(int(parts[1]))
    return max(indexes) if indexes else None


def key_fingerprint(keys: Sequence[str]) -> str:
    """Short stable hash of a state-dict key set, for spotting mismatched checkpoints."""
    payload = "\n".join(sorted(keys)).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:12]


@dataclasses.dataclass
class CheckpointFile:
    """One candidate ``*.safetensors`` file plus the few facts the UI displays."""

    path: str
    name: str
    size: int = 0
    mtime: float = 0.0
    num_tensors: int = 0
    max_block_index: Optional[int] = None
    is_transformer: bool = False
    fingerprint: str = ""
    error: Optional[str] = None

    @classmethod
    def unreadable(cls, path: str, error: str) -> "CheckpointFile":
        file = cls(path=path, name=os.path.basename(path), error=error)
        try:
            file.size = os.path.getsize(path)
        except OSError:
            pass
        return file

    def relative_to(self, root: str) -> str:
        try:
            return os.path.relpath(self.path, root)
        except ValueError:  # different drive on Windows
            return self.path


def describe_file(path: str) -> CheckpointFile:
    """Build a :class:`CheckpointFile`, reading only the file's header."""
    try:
        stats = os.stat(path)
    except OSError as error:
        return CheckpointFile.unreadable(path, f"cannot stat: {error.strerror or error}")
    try:
        header = read_safetensors_header(path)
    except (OSError, ValueError) as error:
        return CheckpointFile(path=path, name=os.path.basename(path), size=stats.st_size,
                              mtime=stats.st_mtime, error=str(error))
    keys = tensor_keys(header)
    return CheckpointFile(
        path=path,
        name=os.path.basename(path),
        size=stats.st_size,
        mtime=stats.st_mtime,
        num_tensors=len(keys),
        max_block_index=max_block_index_of(keys),
        is_transformer=any(TRANSFORMER_KEY_MARKER in key for key in keys),
        fingerprint=key_fingerprint(keys),
    )


@functools.lru_cache(maxsize=8)
def compile_path_filter(pattern: str) -> Callable[[str], bool]:
    """Compile ``--root_regex`` once into a path predicate (cached)."""
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error:
        needle = pattern.lower()
        return lambda path: needle in path.lower()
    return lambda path: bool(compiled.search(path) or compiled.search(os.path.basename(path)))


def matches_path_filter(path: str, pattern: Optional[str]) -> bool:
    """True when ``path`` should be offered. The pattern is matched unanchored and
    case-insensitively against both the whole path and the bare file name."""
    if not pattern:
        return True
    return compile_path_filter(pattern)(path)


def should_skip_directory(name: str, include_hidden: bool) -> bool:
    if name in SKIP_DIR_NAMES:
        return True
    if any(name.endswith(suffix) for suffix in SKIP_DIR_SUFFIXES):
        return True
    return bool(not include_hidden and name.startswith("."))


def iter_safetensors_files(root: str, root_regex: Optional[str] = None, include_hidden: bool = False,
                           stop: Optional[Callable[[], bool]] = None,
                           max_files: Optional[int] = None) -> Iterator[str]:
    """Yield ``*.safetensors`` paths below ``root`` that pass ``root_regex``.

    Unreadable directories are skipped silently, symlinks are not followed, and
    ``stop``/``max_files`` allow the caller to bail out early.
    """
    pending = [root]
    found = 0
    while pending:
        if stop is not None and stop():
            return
        directory = pending.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if stop is not None and stop():
                return
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not should_skip_directory(entry.name, include_hidden):
                        pending.append(entry.path)
                    continue
                if not entry.name.lower().endswith(SAFETENSORS_EXTENSION):
                    continue
                if not entry.is_file(follow_symlinks=True):
                    continue
            except OSError:
                continue
            if not matches_path_filter(entry.path, root_regex):
                continue
            found += 1
            yield entry.path
            if max_files is not None and found >= max_files:
                return


_STEP_PATTERNS = (re.compile(r"gs(\d+)"), re.compile(r"step[_-]?(\d+)"), re.compile(r"n(\d+)"), re.compile(r"(\d+)"))


def step_of(name: str) -> int:
    """Best-effort training step number out of a checkpoint file name."""
    for pattern in _STEP_PATTERNS:
        match = pattern.search(name)
        if match:
            return int(match.group(1))
    return 0


def sort_checkpoints(files: Sequence[CheckpointFile], sort_key: str) -> List[CheckpointFile]:
    """Order a snapshot of the found files for display."""
    if sort_key == "mtime":
        return sorted(files, key=lambda file: (-file.mtime, file.path))
    if sort_key == "size":
        return sorted(files, key=lambda file: (-file.size, file.path))
    if sort_key == "step":
        return sorted(files, key=lambda file: (step_of(file.name), file.path))
    return sorted(files, key=lambda file: file.path.casefold())


# ---------------------------------------------------------------------------
# small model of the merge plan
# ---------------------------------------------------------------------------


class TextBox:
    """A tiny mutable line editor, shared by every editable field in the UI."""

    def __init__(self, text: str = "", allowed: Optional[Set[str]] = None) -> None:
        self.text = text
        self.cursor = len(text)
        self.allowed = allowed

    def set(self, text: str) -> None:
        self.text = text
        self.cursor = len(text)

    def insert(self, character: str) -> bool:
        if self.allowed is not None and character not in self.allowed:
            return False
        self.text = self.text[:self.cursor] + character + self.text[self.cursor:]
        self.cursor += 1
        return True

    def backspace(self) -> None:
        if self.cursor == 0:
            return
        self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
        self.cursor -= 1

    def delete(self) -> None:
        self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]

    def clear(self) -> None:
        self.text = ""
        self.cursor = 0

    def left(self) -> None:
        self.cursor = max(0, self.cursor - 1)

    def right(self) -> None:
        self.cursor = min(len(self.text), self.cursor + 1)

    def home(self) -> None:
        self.cursor = 0

    def end(self) -> None:
        self.cursor = len(self.text)

    def nudge(self, amount: float) -> None:
        """Add ``amount`` to the number in the box; leave a broken/empty box alone."""
        value, error = parse_number(self.text)
        if error is None and value is not None:
            self.set(format_number(value + amount))


@dataclasses.dataclass
class WeightRow:
    """One entry of the weight list: either a checkpoint path or a ZEROS slot."""

    box: TextBox
    path: Optional[str] = None  # None means the ZEROS placeholder

    @property
    def is_zeros(self) -> bool:
        return self.path is None

    @classmethod
    def for_file(cls, path: str, value: float = 1.0) -> "WeightRow":
        return cls(box=TextBox(format_number(value), NUMERIC_CHARS), path=path)

    @classmethod
    def zeros(cls, value: float = 1.0) -> "WeightRow":
        """A ZEROS slot defaults to weight 1.0, since diluting is the whole point."""
        return cls(box=TextBox(format_number(value), NUMERIC_CHARS))

    def label(self, root: str = "") -> str:
        if self.is_zeros:
            return ZEROS_MARKER
        return relative_display_path(str(self.path), root)


def relative_display_path(path: str, root: str) -> str:
    try:
        relative = os.path.relpath(path, root)
    except ValueError:
        return os.path.basename(path)
    if relative.startswith(".."):
        return os.path.basename(path)
    return relative


@dataclasses.dataclass
class MergePlan:
    """Everything ``merge_safetensors()`` needs, already validated."""

    paths: List[str]
    alphas: List[float]
    output_path: str
    ramp_blockwise: Optional[List[Tuple[int, float]]] = None

    def normalized_alphas(self) -> List[float]:
        total = sum(self.alphas)
        if total == 0:
            return [0.0] * len(self.alphas)
        return [alpha / total for alpha in self.alphas]

    def real_paths(self) -> List[str]:
        return [path for path in self.paths if path.upper() != ZEROS_MARKER]


def format_number(value: float) -> str:
    """Render a float without trailing-zero noise: 1.0 -> '1', 0.25 -> '0.25'."""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def parse_number(text: str) -> Tuple[Optional[float], Optional[str]]:
    """Parse one weight/ramp value into ``(value, error)``."""
    stripped = text.strip()
    if not stripped:
        return None, "empty"
    try:
        value = float(stripped)
    except ValueError:
        return None, f"not a number: {stripped!r}"
    if value != value or value in (float("inf"), float("-inf")):
        return None, f"not finite: {stripped!r}"
    return value, None


def parse_int(text: str) -> Tuple[Optional[int], Optional[str]]:
    stripped = text.strip()
    if not stripped:
        return None, "empty"
    try:
        return int(stripped), None
    except ValueError:
        return None, f"not an integer: {stripped!r}"


def parse_ramp_points(text: str) -> Tuple[Optional[List[Tuple[int, float]]], Optional[str]]:
    """Parse ``"0 0.2 20 0.8"`` into ``[(0, 0.2), (20, 0.8)]`` sorted by block index."""
    stripped = text.strip().replace(",", " ")
    if not stripped:
        return None, None
    tokens = stripped.split()
    if len(tokens) % 2 != 0:
        return None, "ramp points must be (block index, alpha) pairs"
    points: List[Tuple[int, float]] = []
    for index in range(0, len(tokens), 2):
        block, error = parse_int(tokens[index])
        if error is not None:
            return None, f"ramp block index {tokens[index]!r}: {error}"
        alpha, error = parse_number(tokens[index + 1])
        if error is not None:
            return None, f"ramp alpha {tokens[index + 1]!r}: {error}"
        points.append((int(block), float(alpha)))
    if len({block for block, _ in points}) != len(points):
        return None, "ramp block indexes must be unique"
    points.sort(key=lambda point: point[0])
    return points, None


def build_ramp_blockwise(from_text: str, to_text: str, points_text: str,
                         num_real_files: int) -> Tuple[Optional[List[Tuple[int, float]]], Optional[str]]:
    """Resolve the two mutually exclusive ramp inputs into a list of ramp points."""
    points, error = parse_ramp_points(points_text)
    if error is not None:
        return None, error
    has_from, has_to = bool(from_text.strip()), bool(to_text.strip())
    if points and (has_from or has_to):
        return None, "use either the ramp from/to boxes or the ramp points box, not both"
    if not has_from and not has_to:
        return points, None
    if has_from != has_to:
        return None, "the ramp needs both a 'from' and a 'to' block index"
    if num_real_files != 2:
        return None, f"the simple ramp needs exactly 2 real files (got {num_real_files})"
    first, error = parse_int(from_text)
    if error is not None:
        return None, f"ramp 'from' {error}"
    last, error = parse_int(to_text)
    if error is not None:
        return None, f"ramp 'to' {error}"
    if first == last:
        return None, "ramp 'from' and 'to' block indexes must differ"
    return [(int(first), 0.0), (int(last), 1.0)], None


def default_output_path(paths: Sequence[str], fallback_root: str) -> str:
    """Suggest ``<closest common folder of the selection>/merged.safetensors``."""
    directories = [os.path.dirname(path) for path in paths if os.path.dirname(path)]
    if directories:
        try:
            common = os.path.commonpath(directories)
        except ValueError:  # mixed absolute/relative paths
            common = ""
        if common:
            return os.path.join(common, "merged.safetensors")
    return os.path.join(fallback_root, "merged.safetensors")


def describe_plan(plan: MergePlan) -> str:
    """Multi-line summary of exactly what is about to be merged."""
    lines = []
    for path, alpha, weight in zip(plan.paths, plan.alphas, plan.normalized_alphas()):
        name = ZEROS_MARKER if path.upper() == ZEROS_MARKER else path
        lines.append(f"  {format_number(alpha):>10}  ({weight * 100:5.1f}%)  {name}")
    if plan.ramp_blockwise:
        points = ", ".join(f"block {index} -> {format_number(alpha)}" for index, alpha in plan.ramp_blockwise)
        lines.append(f"  blockwise ramp: {points}  (per-file alphas are ignored by the merger)")
        lines.append("  with a ramp, file #1 is the base and the rest are the target")
    lines.append(f"  output: {plan.output_path}")
    return "\n".join(lines)


def build_cli_command(repo_root: str, plan: MergePlan) -> str:
    """The equivalent command line for ``utils/checkpoint_merger_individual.py``."""
    script = os.path.join(repo_root, "utils", "checkpoint_merger_individual.py")
    argv = [sys.executable or "python", script, *plan.paths]
    argv += ["--alphas"] + [format_number(alpha) for alpha in plan.alphas]
    argv += ["--output", plan.output_path]
    if plan.ramp_blockwise:
        simple = len(plan.ramp_blockwise) == 2 and [alpha for _, alpha in plan.ramp_blockwise] == [0.0, 1.0]
        if simple:
            argv += ["--ramp_blockwise_from", str(plan.ramp_blockwise[0][0]),
                     "--ramp_blockwise_to", str(plan.ramp_blockwise[1][0])]
        else:
            argv += ["--ramp_blockwise_complex"]
            for index, alpha in plan.ramp_blockwise:
                argv += [str(index), format_number(alpha)]
    return " ".join(shlex.quote(argument) for argument in argv)


# ---------------------------------------------------------------------------
# validation (shared by the UI and the tests)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class PlanCheck:
    errors: List[str] = dataclasses.field(default_factory=list)
    warnings: List[str] = dataclasses.field(default_factory=list)
    plan: Optional[MergePlan] = None

    @property
    def ok(self) -> bool:
        return not self.errors and self.plan is not None


def build_plan(rows: Sequence[WeightRow], output_text: str, ramp_from_text: str,
               ramp_to_text: str, ramp_points_text: str,
               known: Optional[Dict[str, CheckpointFile]] = None) -> PlanCheck:
    """Turn the form state into a :class:`MergePlan`, with errors and warnings."""
    check = PlanCheck()
    paths: List[str] = []
    alphas: List[float] = []
    for row in rows:
        value, error = parse_number(row.box.text)
        if error is not None:
            check.errors.append(f"weight for {row.label()}: {error}")
            continue
        paths.append(ZEROS_MARKER if row.is_zeros else str(row.path))
        alphas.append(float(value))

    if not paths:
        check.errors.append("nothing selected - tick at least one file with SPACE")
    real_paths = [path for path in paths if path != ZEROS_MARKER]
    if paths and not real_paths:
        check.errors.append("at least one real (non-ZEROS) checkpoint is required")
    if paths and real_paths and sum(alphas) == 0:
        check.errors.append("the weights add up to zero - the merger would divide by zero")

    output_path = os.path.expanduser(output_text.strip())
    if not output_path:
        check.errors.append("output path is empty")
    elif not output_path.lower().endswith(SAFETENSORS_EXTENSION):
        check.warnings.append(f"output path does not end in {SAFETENSORS_EXTENSION}")

    for path in real_paths:
        if os.path.exists(path):
            continue
        if os.path.isabs(path):
            check.errors.append(f"missing file: {path}")
        else:
            check.warnings.append(f"relative path may not resolve later: {path}")

    ramp, error = build_ramp_blockwise(ramp_from_text, ramp_to_text, ramp_points_text, len(real_paths))
    if error is not None:
        check.errors.append(error)

    if check.errors:
        return check
    if not output_path:
        return check

    if known:
        fingerprints = {path: known[path].fingerprint for path in real_paths if path in known}
        groups: Dict[str, List[str]] = {}
        for path, fingerprint in fingerprints.items():
            groups.setdefault(fingerprint, []).append(os.path.basename(path))
        if len(groups) > 1:
            detail = " vs ".join("+".join(names) for names in groups.values())
            check.warnings.append(f"selected files have different state_dict keys: {detail}")
        if ramp:
            blocks = [known[path].max_block_index for path in real_paths if path in known]
            highest = max((block for block in blocks if block is not None), default=None)
            for index, _ in ramp:
                if highest is not None and index > highest:
                    check.warnings.append(f"ramp block {index} is past the last block ({highest})")
    if os.path.exists(output_path):
        check.warnings.append(f"will overwrite existing file {output_path}")

    check.plan = MergePlan(paths=paths, alphas=alphas, output_path=output_path, ramp_blockwise=ramp)
    return check


# ---------------------------------------------------------------------------
# running the merge
# ---------------------------------------------------------------------------


def merger_module_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoint_merger_individual.py")


def load_merger_module():
    """Import ``checkpoint_merger_individual`` however this script was launched."""
    for module_name in ("utils.checkpoint_merger_individual", "checkpoint_merger_individual"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        return _check_merger(module)
    path = merger_module_path()
    if not os.path.isfile(path):
        raise ImportError(f"cannot find checkpoint_merger_individual.py next to {__file__}")
    spec = importlib.util.spec_from_file_location("checkpoint_merger_individual", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load the merger module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return _check_merger(module)


def _check_merger(module):
    if getattr(module, "ZEROS_MARKER", ZEROS_MARKER) != ZEROS_MARKER:
        raise ImportError("checkpoint_merger_individual changed its ZEROS marker")
    return module


class MergeProgress:
    """Progress state shared between the merge worker thread and the UI thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.num_files = 0
        self.file_index = 0
        self.keys_done = 0
        self.keys_total = 1
        self.current_file = ""
        self.saving = False
        self.done = False

    def snapshot(self) -> Tuple[float, str]:
        with self.lock:
            if self.num_files <= 0:
                return 0.0, "reading checkpoints..."
            if self.saving:
                return 1.0, "saving merged file..."
            within = self.keys_done / max(1, self.keys_total)
            detail = f"file {min(self.file_index + 1, self.num_files)}/{self.num_files} " \
                     f"tensors {self.keys_done}/{self.keys_total}"
            fraction = (self.file_index + within) / max(1, self.num_files)
            return min(0.999, max(0.0, fraction)), detail

    def start_file(self, index: int, total: int, path: str) -> None:
        with self.lock:
            self.num_files = total
            self.file_index = index
            self.current_file = path
            self.keys_done = 0

    def set_file_index(self, index: int, total: int) -> None:
        with self.lock:
            self.file_index = index
            self.num_files = total

    def set_keys_done(self, done: int, total: int) -> None:
        with self.lock:
            self.keys_done = done
            self.keys_total = max(1, total)

    def set_keys_total(self, total: int) -> None:
        with self.lock:
            self.keys_total = max(1, total)
            self.keys_done = 0

    def set_saving(self) -> None:
        with self.lock:
            self.saving = True

    def finish(self) -> None:
        with self.lock:
            self.done = True


def make_tqdm_standin(progress: MergeProgress, log: Callable[[str], None]) -> type:
    """Build a ``tqdm`` look-alike that feeds :class:`MergeProgress` instead of a bar.

    ``checkpoint_merger_individual`` uses tqdm in two nested shapes (an outer bar over
    files, an inner bar over the keys of each file) plus ``pbar.write()`` for blockwise
    ramp information. Substituting it keeps tqdm's terminal writes off the curses screen
    and gives us honest per-tensor progress instead of a per-file bar.
    """
    depth = {"level": 0}

    class ProgressStandin:
        def __init__(self, iterable=None, total=None, **_kwargs):
            self._items = list(iterable) if iterable is not None else []
            self._total = total if total is not None else len(self._items)
            self._level = depth["level"]
            self._done = 0
            depth["level"] += 1
            if self._level == 0:
                progress.start_file(0, self._total, "")
            else:
                progress.set_keys_total(self._total)

        def __enter__(self):
            return self

        def __exit__(self, *_exc_info):
            depth["level"] = max(0, depth["level"] - 1)
            return False

        def __iter__(self):
            for item in self._items:
                self._begin(item)
                yield item
                self._advance()

        def _begin(self, item) -> None:
            if self._level == 0:
                path = item[0] if isinstance(item, (tuple, list)) else ""
                progress.start_file(self._done, self._total, str(path))

        def _advance(self, step: int = 1) -> None:
            self._done += max(0, int(step))
            if self._level == 0:
                progress.set_file_index(self._done, self._total)
            else:
                progress.set_keys_done(self._done, self._total)

        def update(self, count: int = 1) -> None:
            self._advance(count)

        def write(self, message: str) -> None:
            log(str(message))

        def close(self) -> None:
            pass

    return ProgressStandin


@contextlib.contextmanager
def redirect_merger_progress(progress: MergeProgress, log: Callable[[str], None]):
    """Temporarily replace the merger's module-level ``tqdm`` with a progress reporter."""
    module = load_merger_module()
    original = module.tqdm
    module.tqdm = make_tqdm_standin(progress, log)
    try:
        yield module
    finally:
        module.tqdm = original


def execute_merge(plan: MergePlan, progress: MergeProgress, log: Callable[[str], None]) -> str:
    """Run the merge to completion, reporting into ``progress`` and ``log``."""
    output_directory = os.path.dirname(os.path.abspath(plan.output_path))
    if not os.path.isdir(output_directory):
        os.makedirs(output_directory, exist_ok=True)
        log(f"created output folder {output_directory}")
    log("merge plan:\n" + describe_plan(plan))
    with redirect_merger_progress(progress, log) as module:
        module.merge_safetensors(paths=plan.paths, alphas=plan.alphas,
                                 output_path=plan.output_path, ramp_blockwise=plan.ramp_blockwise)
        progress.set_saving()
    progress.finish()
    return plan.output_path


# ---------------------------------------------------------------------------
# the curses UI
# ---------------------------------------------------------------------------

HELP_LINES = [
    "TAB ....... switch pane: files -> weights/form -> log",
    "",
    "FILES pane",
    "  up/down j/k ...... move the cursor        PgUp/PgDn/Home/End jump",
    "  SPACE ........... tick/untick the checkpoint under the cursor",
    "  a n i ........... select all visible / none / invert",
    "  / ............... edit the filter box (ENTER or ESC leaves it)",
    "  o t ............. cycle sort order / toggle 'only transformers'",
    "  r x ............. rescan the root / stop a running scan early",
    "",
    "FORM pane (one row per selected file, then output and ramp)",
    "  up/down j/k ...... pick the row to edit    typing edits that row",
    "  left/right b/f ... move the text cursor    ctrl-a/ctrl-e start/end",
    "  [ ] .............. nudge that weight by -/+ 0.05",
    "  { } .............. move that weight row up/down (reorders files)",
    "  d z = ............ delete row / add a ZEROS row (starts at 1.0) / all weights 1.0",
    "  ENTER m .......... merge, after asking first",
    "  c ............... log the equivalent shell command",
    "",
    "LOG pane",
    "  l to focus, up/down to scroll, c to clear",
    "",
    "  ? F1 help    q quit    the merger itself is utils/checkpoint_merger_individual.py",
]

FILES_TITLE = " checkpoints - SPACE to tick "
FORM_TITLE = " weights / output "
LOG_TITLE = " log "


def clip(text: str, width: int) -> str:
    """Truncate to ``width`` with a single trailing ellipsis."""
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    return text[:width - 1] + "\u2026"


def format_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "K", "M", "G", "T", "P"):
        if value < 1024.0 or unit == "P":
            return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{value:.1f}P"


def format_time(stamp: float) -> str:
    return time.strftime("%m-%d %H:%M", time.localtime(stamp)) if stamp else "-"


@dataclasses.dataclass
class Rect:
    x: int
    y: int
    width: int
    height: int


@dataclasses.dataclass
class FormField:
    """One editable row of the form pane."""

    kind: str  # weight | output | ramp_from | ramp_to | ramp_points
    label: str
    box: TextBox
    row_index: Optional[int] = None

    @property
    def is_weight(self) -> bool:
        return self.kind == "weight"


class MergerTUI:
    """Screen state plus the key handlers of the three panes."""

    LOG_HEIGHT = 6

    def __init__(self, screen, args: argparse.Namespace) -> None:
        self.screen = screen
        self.args = args
        self.root = os.path.abspath(os.path.expanduser(args.root))
        self.repo_root = os.path.dirname(os.path.dirname(merger_module_path()))
        self.colors: Dict[str, int] = {}

        self.lock = threading.Lock()
        self.files: List[CheckpointFile] = []
        self.files_by_path: Dict[str, CheckpointFile] = {}

        self.selected: List[str] = []
        self.rows: List[WeightRow] = []
        self.filter_box = TextBox("", None)
        self.filter_active = False
        self.output_box = TextBox("", None)
        self.ramp_from_box = TextBox("", NUMERIC_CHARS)
        self.ramp_to_box = TextBox("", NUMERIC_CHARS)
        self.ramp_points_box = TextBox("", NUMERIC_CHARS)

        self.pane = 0  # 0 files, 1 form, 2 log
        self.file_cursor = 0
        self.file_scroll = 0
        self.form_cursor = 0
        self.form_scroll = 0
        self.sort_key = args.sort
        self.only_transformer = not args.all_safetensors
        self.field_at_line: Dict[int, Tuple[int, int]] = {}  # field index -> (screen row, value column)

        self.log: List[str] = []
        self.log_scroll = 0
        self.overlay: Optional[str] = None
        self.confirm_lines: List[str] = []
        self.confirm_action: Optional[Callable[[], None]] = None
        self.message: Optional[str] = None
        self.message_is_error = False

        self.scan_thread: Optional[threading.Thread] = None
        self.scan_pending: List[str] = []
        self.stop_scan = False
        self.scanning = False
        self.merge_thread: Optional[threading.Thread] = None
        self.merge_lock = threading.Lock()
        self.progress: Optional[MergeProgress] = None
        self.should_exit = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if not os.path.isdir(self.root):
            self.show_message(f"--root is not a folder: {self.root}", error=True)
            return
        self.start_scan()

    def start_scan(self) -> None:
        """Kick off the background discovery thread (walk, then header reads)."""
        if self.scan_thread is not None and self.scan_thread.is_alive():
            return
        with self.lock:
            self.files = []
            self.files_by_path = {}
        self.scan_pending = []
        self.stop_scan = False
        self.scanning = True
        self.log_line(f"scanning {self.root}" +
                      (f" matching /{self.args.root_regex}/" if self.args.root_regex else ""))
        self.scan_thread = threading.Thread(target=self._scan_worker, daemon=True)
        self.scan_thread.start()

    def _scan_worker(self) -> None:
        try:
            for path in iter_safetensors_files(self.root, self.args.root_regex, self.args.include_hidden,
                                               stop=lambda: self.stop_scan, max_files=self.args.max_files):
                self.scan_pending.append(path)
                if len(self.scan_pending) % 8 == 0:
                    self._describe_pending()
            self._describe_pending()
            self._report_scan_summary()
        except Exception as error:  # noqa: BLE001 - a bad folder must never kill the UI
            self.log_line(f"scan failed: {type(error).__name__}: {error}")
        finally:
            self.scanning = False

    def _describe_pending(self) -> None:
        paths, self.scan_pending = self.scan_pending, []
        if not paths:
            return
        workers = max(1, min(self.args.scan_workers, len(paths)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for file in pool.map(describe_file, paths):
                with self.lock:
                    self.files_by_path[file.path] = file
                    self.files.append(file)

    def _report_scan_summary(self) -> None:
        with self.lock:
            files = list(self.files)
        if not files:
            self.log_line("no safetensors files found")
            return
        transformers = sum(1 for file in files if file.is_transformer)
        unreadable = sum(1 for file in files if file.error)
        self.log_line(f"{len(files)} safetensors read: {transformers} transformers, "
                      f"{unreadable} unreadable")

    def log_line(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            for line in str(text).splitlines() or [""]:
                self.log.append(f"[{stamp}] {line}")
            del self.log[:-300]
        self.log_scroll = 0

    # -- selection state ---------------------------------------------------

    def toggle_file(self, path: str) -> None:
        if path in self.selected:
            self.selected.remove(path)
        else:
            self.selected.append(path)
        self.sync_rows_with_selection()

    def sync_rows_with_selection(self) -> None:
        """Keep the weight rows in tick order; drop rows for unticked files."""
        kept = [row for row in self.rows if row.is_zeros or row.path in self.selected]
        existing = {row.path for row in kept if row.path}
        for path in self.selected:
            if path not in existing:
                kept.append(WeightRow.for_file(path))
        self.rows = kept
        if not self.output_box.text:
            self.output_box.set(default_output_path(self.selected, self.root))
        self.form_cursor = min(self.form_cursor, max(0, len(self.fields()) - 1))

    def select_all_visible(self) -> None:
        for file in self.visible_files():
            if file.path not in self.selected:
                self.selected.append(file.path)
        self.sync_rows_with_selection()

    def select_none(self) -> None:
        self.selected = []
        self.rows = []
        self.form_cursor = 0

    def invert_visible(self) -> None:
        for file in self.visible_files():
            self.toggle_file(file.path)

    def delete_row(self, index: int) -> None:
        if index >= len(self.rows):
            return
        row = self.rows.pop(index)
        if row.path in self.selected:
            self.selected.remove(str(row.path))
        self.form_cursor = min(self.form_cursor, max(0, len(self.fields()) - 1))

    def move_row(self, offset: int) -> None:
        """Reorder weight rows - the merger treats row #1 as the ramp base."""
        if not self.rows:
            return
        index = min(self.form_cursor, len(self.rows) - 1)
        target = index + offset
        if not 0 <= target < len(self.rows):
            return
        self.rows[index], self.rows[target] = self.rows[target], self.rows[index]
        self.form_cursor = target

    def visible_files(self) -> List[CheckpointFile]:
        needle = self.filter_box.text.strip().lower()
        with self.lock:
            files = list(self.files)
        if self.only_transformer:
            files = [file for file in files if file.is_transformer or file.error]
        if needle:
            files = [file for file in files if needle in file.path.lower() or needle in file.name.lower()]
        return sort_checkpoints(files, self.sort_key)

    # -- the form ----------------------------------------------------------

    def fields(self) -> List[FormField]:
        fields = [FormField("weight", row.label(self.root), row.box, index)
                  for index, row in enumerate(self.rows)]
        fields.append(FormField("output", "output path", self.output_box))
        fields.append(FormField("ramp_from", "ramp from block", self.ramp_from_box))
        fields.append(FormField("ramp_to", "ramp to block", self.ramp_to_box))
        fields.append(FormField("ramp_points", "ramp points", self.ramp_points_box))
        return fields

    def current_field(self) -> Optional[FormField]:
        fields = self.fields()
        if not fields:
            return None
        return fields[min(max(self.form_cursor, 0), len(fields) - 1)]

    def field_of_kind(self, kind: str) -> FormField:
        """The single non-weight field of a given kind (output / ramp_*)."""
        for field in self.fields():
            if field.kind == kind:
                return field
        raise KeyError(f"unknown field kind: {kind}")

    def plan_check(self) -> PlanCheck:
        return build_plan(self.rows, self.output_box.text, self.ramp_from_box.text,
                          self.ramp_to_box.text, self.ramp_points_box.text, self.files_by_path)

    # -- merging -----------------------------------------------------------

    def prompt_merge(self) -> None:
        check = self.plan_check()
        for warning in check.warnings:
            self.log_line(f"warning: {warning}")
        if check.plan is None:
            self.show_message(" | ".join(check.errors), error=True)
            return
        lines = ["about to run the merge", "", describe_plan(check.plan), ""]
        lines.append(clip(build_cli_command(self.repo_root, check.plan), 200))
        lines.extend(["", "press 'y' to run it, any other key to cancel"])
        self.confirm(lines, self.run_merge)

    def run_merge(self) -> None:
        check = self.plan_check()
        if not check.ok:
            self.show_message(" | ".join(check.errors), error=True)
            return
        plan = check.plan
        assert plan is not None
        with self.merge_lock:
            if self.merge_thread is not None and self.merge_thread.is_alive():
                self.show_message("a merge is already running", error=True)
                return
            self.progress = MergeProgress()
        self.log_line("starting merge (importing torch + safetensors...)")
        self.merge_thread = threading.Thread(target=self._merge_worker, args=(plan,), daemon=True)
        self.merge_thread.start()

    def _merge_worker(self, plan: MergePlan) -> None:
        progress = self.progress
        assert progress is not None
        try:
            output = execute_merge(plan, progress, self.log_line)
            size = os.path.getsize(output) if os.path.exists(output) else 0
            self.log_line(f"saved {output} ({format_size(size)})")
            self.show_message(f"merged file saved to {output}")
        except ImportError as error:
            self.log_line(f"cannot import the merger: {error}")
            self.show_message("merging needs torch + safetensors in this python env", error=True)
        except BaseException as error:  # noqa: BLE001 - report everything to the log pane
            self.log_line(f"merge failed: {type(error).__name__}: {error}")
            self.show_message(f"merge failed: {error}", error=True)
        finally:
            progress.finish()

    def is_merging(self) -> bool:
        return self.merge_thread is not None and self.merge_thread.is_alive()

    # -- messages / confirms ----------------------------------------------

    def show_message(self, text: str, error: bool = False) -> None:
        self.message = text
        self.message_is_error = error

    def confirm(self, lines: Sequence[str], action: Callable[[], None]) -> None:
        self.confirm_lines = list(lines)
        self.confirm_action = action
        self.overlay = "confirm"

    # -- key handling: a pane returns True when it consumed the key --------

    def handle_key(self, key: int) -> bool:
        """Process one keystroke; returns False when the app should exit."""
        if key == curses.KEY_RESIZE:
            return True
        if self.overlay == "help":
            self.overlay = None
            return True
        if self.overlay == "confirm":
            self._consume_confirm(key)
            return True
        if self.message is not None:
            self.message = None
            return True
        if key in (curses.KEY_F1, ord("?")):
            self.overlay = "help"
            return True
        consumed = {0: self._handle_file_key, 1: self._handle_form_key, 2: self._handle_log_key}[self.pane](key)
        if consumed:
            return not self.should_exit
        return self._handle_global_key(key) and not self.should_exit

    def _consume_confirm(self, key: int) -> None:
        action, self.confirm_action = self.confirm_action, None
        self.overlay = None
        if key in (ord("y"), ord("Y")) and action is not None:
            action()

    def _handle_global_key(self, key: int) -> bool:
        if key == ord("q"):
            return self._quit()
        if key == 9:  # TAB
            self.pane = (self.pane + 1) % 3
            self.filter_active = False
        elif key == curses.KEY_BTAB:
            self.pane = (self.pane - 1) % 3
        elif key == ord("m"):
            self.prompt_merge()
        elif key == ord("c"):
            self._log_command()
        elif key == ord("l"):
            self.pane = 2
        elif key == ord("r"):
            self.stop_scan = False
            self.start_scan()
        elif key == ord("x") and self.scanning:
            self.stop_scan = True
            self.log_line("stopping scan early...")
        return True

    def _quit(self) -> bool:
        if self.is_merging():
            self.confirm(["a merge is still running.", "press 'y' to quit anyway (the worker is killed with it)",
                          "any other key to keep waiting"], lambda: setattr(self, "should_exit", True))
            return True
        return False

    def _log_command(self) -> None:
        check = self.plan_check()
        if check.plan is None:
            self.log_line("nothing valid to merge yet: " + " | ".join(check.errors))
            return
        self.log_line("equivalent command: " + build_cli_command(self.repo_root, check.plan))

    def _handle_file_key(self, key: int) -> bool:
        files = self.visible_files()
        if self.filter_active:
            return self._handle_filter_key(key)
        if key == ord("/"):
            self.filter_active = True
            return True
        if key in (curses.KEY_UP, ord("k")):
            self.file_cursor = max(0, self.file_cursor - 1)
        elif key in (curses.KEY_DOWN, ord("j")):
            self.file_cursor = min(max(0, len(files) - 1), self.file_cursor + 1)
        elif key == curses.KEY_PPAGE:
            self.file_cursor = max(0, self.file_cursor - 10)
        elif key == curses.KEY_NPAGE:
            self.file_cursor = min(max(0, len(files) - 1), self.file_cursor + 10)
        elif key == curses.KEY_HOME:
            self.file_cursor = 0
        elif key == curses.KEY_END:
            self.file_cursor = max(0, len(files) - 1)
        elif key == ord(" "):
            if files:
                self.toggle_file(files[min(self.file_cursor, len(files) - 1)].path)
        elif key == ord("a"):
            self.select_all_visible()
        elif key == ord("n"):
            self.select_none()
        elif key == ord("i"):
            self.invert_visible()
        elif key == ord("o"):
            self._cycle_sort()
        elif key == ord("t"):
            self.only_transformer = not self.only_transformer
        elif key in (10, 13):
            self.pane = 1
            self.form_cursor = 0
        else:
            return False
        return True

    def _handle_filter_key(self, key: int) -> bool:
        box = self.filter_box
        if self._is_typeable(key, box):
            box.insert(chr(key))
            self.file_cursor = 0
            return True
        if key in (10, 13, 27):
            self.filter_active = False
            self.file_cursor = 0
        elif key == curses.KEY_LEFT:
            box.left()
        elif key == curses.KEY_RIGHT:
            box.right()
        elif key in (curses.KEY_BACKSPACE, 127, 8):
            box.backspace()
        elif key == curses.KEY_DC:
            box.delete()
        elif key == 21:  # ctrl-u
            box.clear()
        return True

    def _cycle_sort(self) -> None:
        order = ["path", "mtime", "size", "step"]
        self.sort_key = order[(order.index(self.sort_key) + 1) % len(order)]
        self.file_cursor = 0

    @staticmethod
    def _is_typeable(key: int, box: TextBox) -> bool:
        """A key types a character when the field accepts it; otherwise it is a shortcut.

        This is what lets 'd' delete a weight row but still be typed into the output
        path, and keeps 'q'/'m'/'r' working while a numeric box is focused.
        """
        if not 32 <= key < 127:
            return False
        character = chr(key)
        return box.allowed is None or character in box.allowed

    def _handle_form_key(self, key: int) -> bool:  # noqa: C901 - a flat key map reads best
        field = self.current_field()
        box = field.box if field is not None else None
        if box is not None and self._is_typeable(key, box):
            box.insert(chr(key))
            return True
        if key in (curses.KEY_UP, ord("k")):
            self.form_cursor = max(0, self.form_cursor - 1)
            return True
        if key in (curses.KEY_DOWN, ord("j")):
            self.form_cursor = min(max(0, len(self.fields()) - 1), self.form_cursor + 1)
            return True
        if key == curses.KEY_PPAGE:
            self.form_cursor = max(0, self.form_cursor - 5)
            return True
        if key == curses.KEY_NPAGE:
            self.form_cursor = min(max(0, len(self.fields()) - 1), self.form_cursor + 5)
            return True
        if box is None:
            return False
        if key == curses.KEY_LEFT:
            box.left()
        elif key == curses.KEY_RIGHT:
            box.right()
        elif key in (curses.KEY_HOME, 1):  # ctrl-a
            box.home()
        elif key in (curses.KEY_END, 5):  # ctrl-e
            box.end()
        elif key in (curses.KEY_BACKSPACE, 127, 8):
            box.backspace()
        elif key == curses.KEY_DC:
            box.delete()
        elif key == 21:  # ctrl-u
            box.clear()
        elif field.is_weight and key == ord("["):
            box.nudge(-0.05)
        elif field.is_weight and key == ord("]"):
            box.nudge(0.05)
        elif field.is_weight and key == ord("{"):
            self.move_row(-1)
        elif field.is_weight and key == ord("}"):
            self.move_row(1)
        elif key == ord("d"):
            self.delete_row(self.form_cursor)
        elif key == ord("z"):
            self.rows.append(WeightRow.zeros())
            self.form_cursor = len(self.rows) - 1
        elif key == ord("="):
            for row in self.rows:
                row.box.set("1")
        elif key in (10, 13):
            self.prompt_merge()
        else:
            return False
        return True

    def _handle_log_key(self, key: int) -> bool:
        if key in (curses.KEY_UP, ord("k")):
            self.log_scroll += 1
            return True
        if key in (curses.KEY_DOWN, ord("j")):
            self.log_scroll = max(0, self.log_scroll - 1)
            return True
        if key == ord("c"):
            with self.lock:
                self.log = []
            self.log_scroll = 0
            return True
        return False

    # -- layout ------------------------------------------------------------

    def layout(self) -> Dict[str, Rect]:
        height, width = self.screen.getmaxyx()
        log_top = height - 1 - self.LOG_HEIGHT
        files_width = max(30, min(76, width - 42))
        body_height = log_top - 2
        return {
            "files": Rect(0, 2, files_width - 1, body_height),
            "form": Rect(files_width, 2, width - files_width, body_height),
            "log": Rect(0, log_top, width, self.LOG_HEIGHT),
        }

    # -- drawing -----------------------------------------------------------

    def setup_colors(self) -> None:
        if not curses.has_colors():
            return
        pairs = [
            ("title", curses.COLOR_WHITE, curses.COLOR_BLUE),
            ("header", curses.COLOR_YELLOW, curses.COLOR_DEFAULT),
            ("tick", curses.COLOR_GREEN, curses.COLOR_DEFAULT),
            ("active", curses.COLOR_BLACK, curses.COLOR_CYAN),
            ("field", curses.COLOR_MAGENTA, curses.COLOR_DEFAULT),
            ("warn", curses.COLOR_YELLOW, curses.COLOR_DEFAULT),
            ("error", curses.COLOR_RED, curses.COLOR_DEFAULT),
            ("dim", curses.COLOR_BLUE, curses.COLOR_DEFAULT),
        ]
        for index, (name, foreground, background) in enumerate(pairs, start=1):
            try:
                curses.init_pair(index, foreground, background)
                self.colors[name] = curses.color_pair(index)
            except curses.error:  # pragma: no cover - depends on the terminal
                self.colors[name] = 0

    def style(self, *names: str, bold: bool = False) -> int:
        attribute = curses.A_BOLD if bold else 0
        for name in names:
            attribute |= self.colors.get(name, 0)
        return attribute

    def put(self, y: int, x: int, text: str, attribute: int = 0) -> None:
        """Draw ``text`` at (y, x), clipped to the screen; never touches the last cell."""
        height, width = self.screen.getmaxyx()
        if y < 0 or y >= height or x < 0 or x >= width or not text:
            return
        try:
            self.screen.addstr(y, x, clip(text, width - x), attribute)
        except curses.error:  # pragma: no cover - terminals refuse the bottom-right cell
            pass

    def draw(self) -> None:
        height, width = self.screen.getmaxyx()
        self.screen.erase()
        self.field_at_line = {}
        if width < MIN_WIDTH or height < MIN_HEIGHT:
            self.put(0, 0, f"terminal too small ({width}x{height}); need {MIN_WIDTH}x{MIN_HEIGHT}",
                      self.style("error", bold=True))
            self.put(1, 0, "resize the window, or press 'q' to quit", self.style("warn"))
            self.screen.refresh()
            return
        self.draw_title_bar(width)
        panes = self.layout()
        self.draw_files_pane(panes["files"])
        self.draw_form_pane(panes["form"])
        self.draw_log_pane(panes["log"])
        self.draw_hint_bar(width, height)
        if self.overlay == "help":
            self.draw_overlay([clip(line, width - 6) for line in HELP_LINES], width, height, " help ",
                              self.style("header"))
        elif self.overlay == "confirm":
            self.draw_overlay(wrap_lines(self.confirm_lines, width - 8), width, height, " confirm ",
                              self.style("header", bold=True))
        elif self.message is not None:
            style = self.style("error", bold=True) if self.message_is_error else self.style("tick", bold=True)
            self.draw_overlay(wrap_lines([self.message, "", "(press any key)"], width - 8), width, height,
                              "", style)
        self.place_cursor()
        self.screen.refresh()

    def draw_title_bar(self, width: int) -> None:
        title = " EveryDream checkpoint merger "
        status = self.status_line(width - len(title) - 2)
        self.put(0, 0, title, self.style("title", bold=True))
        self.put(0, len(title), clip(status, width - len(title)), self.style("dim"))

    def status_line(self, width: int) -> str:
        if self.scanning:
            inspected = len(self.files_by_path)
            return f"scanning... {inspected} read, {len(self.scan_pending)} waiting  (x stops)"
        with self.lock:
            total = len(self.files)
            transformers = sum(1 for file in self.files if file.is_transformer)
        return f"root {clip(self.root, max(10, width - 40))} | {total} safetensors | " \
               f"{transformers} transformer | {len(self.selected)} selected | sort {self.sort_key}"

    def draw_files_pane(self, rect: Rect) -> None:
        self.put(rect.y, rect.x, clip(FILES_TITLE, rect.width), self.style("header", bold=True))
        prompt = ">" if self.filter_active else "/"
        self.put(rect.y + 1, rect.x, clip(f" {prompt} {self.filter_box.text}", rect.width),
                 self.style("field", bold=self.filter_active))
        list_rect = Rect(rect.x, rect.y + 2, rect.width, rect.height - 4)
        files = self.visible_files()
        self.file_scroll = clamp_scroll(self.file_cursor, self.file_scroll, list_rect.height, len(files))
        order = {path: position + 1 for position, path in enumerate(self.selected)}
        for position in range(list_rect.height):
            index = self.file_scroll + position
            if index >= len(files):
                break
            file = files[index]
            tick = order.get(file.path)
            marker = (f"[{tick:>2}]" if tick else "[  ]") + " "
            name = clip(file.relative_to(self.root), max(10, rect.width - 26))
            details = f" {format_size(file.size):>6} {format_time(file.mtime):>11}"
            if file.error:
                details += " unreadable"
            elif file.max_block_index is not None:
                details += f" b{file.max_block_index}"
            attribute = self.style("tick") if tick else 0
            if index == self.file_cursor and self.pane == 0:
                attribute = self.style("active", bold=True)
            self.put(list_rect.y + position, rect.x, clip(f"{marker} {name}{details}", rect.width), attribute)
        if not files:
            hint = "(nothing found yet)" if self.scanning else "(no match - try '/' or 't')"
            self.put(list_rect.y, rect.x, clip(hint, rect.width), self.style("dim"))
        self.put(rect.y + rect.height - 1, rect.x,
                 clip(f" {len(files)} shown | {len(self.selected)} ticked | "
                      f"{'transformers only' if self.only_transformer else 'ALL safetensors'}", rect.width),
                 self.style("dim"))

    def draw_form_pane(self, rect: Rect) -> None:
        check = self.plan_check()
        ramp_active = bool(check.plan and check.plan.ramp_blockwise)
        normalized = check.plan.normalized_alphas() if check.plan else []
        self.put(rect.y, rect.x, clip(FORM_TITLE, rect.width), self.style("header", bold=True))
        line = rect.y + 1
        line = self.draw_weight_rows(rect, line, normalized, ramp_active)
        line = self.draw_fixed_fields(rect, line)
        self.draw_plan_status(rect, line, check, ramp_active)

    def weight_label_width(self, rect: Rect) -> int:
        """Room left for the file name: pane width minus index, brackets and percent."""
        return max(10, rect.width - 34)

    def weight_rows_height(self, rect: Rect) -> int:
        """Available weight rows: pane height minus title, hint, blank, 4 fields, status."""
        return rect.height - (1 + 1 + 1 + 4 + 1 + 3)

    def draw_weight_rows(self, rect: Rect, line: int, normalized: Sequence[float],
                         ramp_active: bool) -> int:
        available = max(1, self.weight_rows_height(rect))
        hidden = max(0, len(self.rows) - available)
        hint = " weights   z ZEROS  d delete  = all 1.0  [ ] nudge  { } reorder"
        if hidden:
            hint += f"  ({hidden} more)"
        self.put(line, rect.x, clip(hint, rect.width), self.style("dim"))
        line += 1
        cursor_row = min(self.form_cursor, max(0, len(self.rows) - 1))
        self.form_scroll = clamp_scroll(cursor_row, self.form_scroll, available, len(self.rows))
        label_width = self.weight_label_width(rect)
        value_column = rect.x + label_width + 8
        for position in range(available):
            index = self.form_scroll + position
            if index >= len(self.rows):
                break
            row = self.rows[index]
            active = index == self.form_cursor and self.pane == 1
            weight = normalized[index] * 100 if index < len(normalized) else 0.0
            text = (f" {'>' if active else ' '}{index + 1:>3} {clip(row.label(self.root), label_width):<{label_width}} "
                    f"[{clip(row.box.text, WEIGHT_VALUE_WIDTH)}] {weight:5.1f}%"
                    + ("  (ignored by ramp)" if ramp_active else ""))
            style = self.style("active", bold=True) if active else (self.style("dim") if row.is_zeros else 0)
            self.put(line + position, rect.x, clip(text, rect.width), style)
            self.field_at_line[index] = (line + position, value_column)
        if not self.rows:
            self.put(line, rect.x, clip("(tick files on the left)", rect.width), self.style("dim"))
            line += 1
        return line + 1

    def draw_fixed_fields(self, rect: Rect, line: int) -> int:
        specs = [
            ("output", "output"),
            ("ramp_from", "ramp from blk"),
            ("ramp_to", "ramp to blk"),
            ("ramp_points", "ramp points"),
        ]
        for position, (kind, label) in enumerate(specs):
            field_index = len(self.rows) + position
            box = self.field_of_kind(kind).box
            active = self.pane == 1 and self.form_cursor == field_index
            box_width = max(8, rect.width - 22)
            text = f" {'>' if active else ' '}{label:<14}[{clip(box.text, box_width)}]"
            self.put(line + position, rect.x, clip(text, rect.width),
                     self.style("active", bold=True) if active else self.style("field"))
            self.field_at_line[field_index] = (line + position, rect.x + 17)
        return line + len(specs) + 1

    def draw_plan_status(self, rect: Rect, line: int, check: PlanCheck, ramp_active: bool) -> None:
        if ramp_active:
            self.put(line, rect.x, clip("ramp on: file #1 is the base, alphas ignored", rect.width),
                     self.style("tick", bold=True))
            line += 1
        if check.errors:
            self.put(line, rect.x, clip("x " + " | ".join(check.errors), rect.width), self.style("error"))
            return
        if check.warnings:
            self.put(line, rect.x, clip("! " + check.warnings[0], rect.width), self.style("warn"))
            line += 1
        if check.plan:
            self.put(line, rect.x, clip("ready: press 'm' to merge", rect.width), self.style("tick"))

    def draw_log_pane(self, rect: Rect) -> None:
        merging = "  MERGING" if self.is_merging() else ""
        self.put(rect.y, rect.x, clip(LOG_TITLE + merging, rect.width), self.style("header", bold=True))
        with self.lock:
            lines = list(self.log)
        if self.log_scroll:
            lines = lines[:-self.log_scroll] if self.log_scroll < len(lines) else []
        body = rect.height - 2
        for position in range(body):
            index = len(lines) - body + position
            if 0 <= index < len(lines):
                self.put(rect.y + 1 + position, rect.x, clip(" " + lines[index], rect.width))
        fraction, detail = self.progress.snapshot() if self.progress else (0.0, "")
        if self.is_merging() or (self.progress is not None and self.progress.saving):
            bar_width = max(6, rect.width - 24)
            filled = int(round(fraction * bar_width))
            bar = "[" + "#" * filled + "-" * (bar_width - filled) + "]"
            self.put(rect.y + rect.height - 1, rect.x,
                     clip(f" {bar} {fraction * 100:5.1f}% {detail}", rect.width), self.style("tick", bold=True))

    def draw_hint_bar(self, width: int, height: int) -> None:
        panes = ["files", "form", "log"]
        hint = "TAB pane | SPACE tick | / filter | ENTER weight rows | m merge | ? help | q quit"
        self.put(height - 1, 0, clip(f" [{panes[self.pane]}] {hint}", width), self.style("title"))

    def draw_overlay(self, lines: Sequence[str], width: int, height: int, title: str, attribute: int) -> None:
        lines = list(lines)
        box_width = min(width - 2, max(len(title) + 4, max((len(line) for line in lines), default=10) + 2))
        reserved = 2 if title else 0
        box_height = min(height - 2, len(lines) + reserved)
        top = max(1, (height - box_height) // 2)
        left = max(0, (width - box_width) // 2)
        for y in range(top, top + box_height):
            self.put(y, left, " " * box_width, self.style("active") | curses.A_REVERSE)
        if title:
            self.put(top, left + 1, title, curses.A_BOLD)
        first = top + reserved
        for position in range(min(len(lines), box_height - reserved)):
            self.put(first + position, left + 1, clip(lines[position], box_width - 2), attribute)

    def place_cursor(self) -> None:
        if self.pane == 0 and self.filter_active:
            self.move_cursor(self.layout()["files"].y + 1, 3 + self.filter_box.cursor)
            return
        if self.pane != 1:
            hide_cursor()
            return
        field = self.current_field()
        position = self.field_at_line.get(self.form_cursor) if field else None
        if field is None or position is None:
            hide_cursor()
            return
        row, column = position
        limit = WEIGHT_VALUE_WIDTH if field.is_weight else FIXED_VALUE_WIDTH
        self.move_cursor(row, column + min(field.box.cursor, limit))

    def move_cursor(self, y: int, x: int) -> None:
        height, width = self.screen.getmaxyx()
        if not (0 <= y < height and 0 <= x < width):
            hide_cursor()
            return
        try:
            curses.curs_set(1)
        except curses.error:  # pragma: no cover - a few terminals have no visible cursor
            pass
        self.screen.move(y, x)


def clamp_scroll(cursor: int, scroll: int, window: int, total: int) -> int:
    """Keep the cursor inside a scrolling list window."""
    if window <= 0 or total <= 0:
        return 0
    scroll = max(0, min(scroll, max(0, total - window)))
    if cursor < scroll:
        return cursor
    if cursor >= scroll + window:
        return cursor - window + 1
    return scroll


def hide_cursor() -> None:
    try:
        curses.curs_set(0)
    except curses.error:  # pragma: no cover - some terminals cannot hide the cursor
        pass


def wrap_lines(lines: Sequence[str], width: int) -> List[str]:
    """Hard-wrap long lines so overlays stay inside the box."""
    wrapped: List[str] = []
    for line in lines:
        if not line:
            wrapped.append("")
            continue
        while len(line) > width:
            wrapped.append(line[:width])
            line = line[width:]
        wrapped.append(line)
    return wrapped


def run_app(screen, args: argparse.Namespace) -> None:
    """Main curses loop: draw, wait up to 120 ms for a key, repeat."""
    curses.cbreak()
    curses.use_default_colors()
    screen.keypad(True)
    screen.timeout(120)
    hide_cursor()
    app = MergerTUI(screen, args)
    app.setup_colors()
    app.start()
    try:
        while True:
            app.draw()
            key = screen.getch()
            if key == -1:
                continue
            if not app.handle_key(key):
                break
    finally:
        try:
            curses.curs_set(1)
        except curses.error:
            pass


# ---------------------------------------------------------------------------
# command line + non-interactive listing
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TUI in front of utils/checkpoint_merger_individual.py: tick transformer "
                    "safetensors files, set their weights, choose an output, merge.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", type=str, default=os.getcwd(),
                        help="folder to search for safetensors checkpoints")
    parser.add_argument("--root_regex", type=str, default=None,
                        help="only offer paths whose full path or file name matches this regex "
                             "(case insensitive, unanchored). Can be combined with --root.")
    parser.add_argument("--sort", type=str, default="path", choices=["path", "mtime", "size", "step"],
                        help="initial sort order of the file list")
    parser.add_argument("--max-files", type=int, default=5000, dest="max_files",
                        help="stop scanning after this many safetensors files")
    parser.add_argument("--scan-workers", type=int, default=8, dest="scan_workers",
                        help="how many file headers to read at the same time")
    parser.add_argument("--include-hidden", action="store_true", dest="include_hidden",
                        help="also walk dot-directories")
    parser.add_argument("--all-safetensors", action="store_true", dest="all_safetensors",
                        help=f"offer every safetensors file, not just those with {TRANSFORMER_KEY_MARKER} keys")
    parser.add_argument("--list", action="store_true",
                        help="skip the UI: print the files that would be offered, then exit")
    return parser


def list_mode(args: argparse.Namespace) -> int:
    """Non-interactive discovery, useful for scripting and for headless checks."""
    root = os.path.abspath(os.path.expanduser(args.root))
    if not os.path.isdir(root):
        print(f"error: --root is not a folder: {root}", file=sys.stderr)
        return 2
    paths = list(iter_safetensors_files(root, args.root_regex, args.include_hidden, max_files=args.max_files))
    if not paths:
        print(f"# no safetensors files under {root}")
        return 0
    workers = max(1, min(args.scan_workers, len(paths)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(describe_file, paths))
    rows = sort_checkpoints(files, args.sort)
    if not args.all_safetensors:
        rows = [file for file in rows if file.is_transformer or file.error]
    for file in rows:
        if file.error:
            print(f"unreadable\t{file.path}\t{file.error}")
            continue
        blocks = "-" if file.max_block_index is None else str(file.max_block_index)
        kind = "transformer" if file.is_transformer else "other"
        print(f"{kind}\t{format_size(file.size)}\t{format_time(file.mtime)}\tblocks={blocks}\t{file.path}")
    print(f"# {len(rows)} of {len(files)} safetensors shown (root={root})")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.list:
        return list_mode(args)
    if curses is None:
        print("error: this UI needs the 'curses' module (stdlib on macOS/Linux): "
              f"{_CURSES_IMPORT_ERROR}", file=sys.stderr)
        return 2
    locale.setlocale(locale.LC_ALL, "")
    try:
        curses.wrapper(run_app, args)
    except KeyboardInterrupt:
        print("interrupted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
