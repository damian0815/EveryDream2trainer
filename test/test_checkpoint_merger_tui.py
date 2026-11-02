"""
Unit tests for utils/checkpoint_merger_tui.py.

Covers the logic that is hairy enough to get wrong: safetensors header parsing, the
file walk, weight parsing, plan validation and the merge itself (run for real through
the progress shim that replaces the merger's tqdm, when torch is available).

The curses UI is driven without a terminal by handing MergerTUI a FakeScreen, so key
bindings, selection state and the plan that a merge would use are all covered here.
"""
import json
import os
import struct
import tempfile
import time
import unittest

try:  # the UI class needs curses constants; some minimal environments lack it
    import curses
except ImportError:
    curses = None

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from utils.checkpoint_merger_tui import (
    CheckpointFile,
    MergeProgress,
    MergerTUI,
    TextBox,
    WeightRow,
    build_argparser,
    build_cli_command,
    build_plan,
    clamp_scroll,
    default_output_path,
    describe_file,
    describe_plan,
    execute_merge,
    format_number,
    iter_safetensors_files,
    max_block_index_of,
    parse_number,
    read_safetensors_header,
    should_skip_directory,
    sort_checkpoints,
    step_of,
    wrap_lines,
    ZEROS_MARKER,
)


def write_fake_safetensors(path, keys):
    """Write a minimal but valid safetensors file: header JSON plus one float per tensor."""
    header = {key: {"dtype": "F32", "shape": [1], "data_offsets": [index * 4, index * 4 + 4]}
              for index, key in enumerate(keys)}
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        handle.write(b"\x00" * (4 * len(keys)))


TRANSFORMER_KEYS = [
    "patch_embed.proj.weight",
    "scale_shift_table",
    "transformer_blocks.0.attn.q.weight",
    "transformer_blocks.27.attn.q.weight",
    "proj_out.weight",
]


class TestHeaderParsing(unittest.TestCase):
    def test_describe_file_finds_transformer_keys_and_blocks(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "transformer_gs000100_n00050.safetensors")
            write_fake_safetensors(path, TRANSFORMER_KEYS)
            file = describe_file(path)
            self.assertTrue(file.is_transformer)
            self.assertEqual(file.max_block_index, 27)
            self.assertEqual(file.num_tensors, len(TRANSFORMER_KEYS))
            self.assertIsNone(file.error)
            self.assertEqual(file.fingerprint, describe_file(path).fingerprint)

    def test_non_transformer_file_is_flagged(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "unet.safetensors")
            write_fake_safetensors(path, ["input_blocks.0.weight", "conv_out.weight"])
            file = describe_file(path)
            self.assertFalse(file.is_transformer)
            self.assertIsNone(file.max_block_index)

    def test_garbage_file_reports_error_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "broken.safetensors")
            with open(path, "wb") as handle:
                handle.write(b"not a safetensors file at all")
            file = describe_file(path)
            self.assertIsNotNone(file.error)
            self.assertFalse(file.is_transformer)

    def test_missing_file_reports_error(self):
        file = describe_file(os.path.join(tempfile.gettempdir(), "definitely-not-here.safetensors"))
        self.assertIsNotNone(file.error)

    def test_read_header_rejects_absurd_header_length(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "huge.safetensors")
            with open(path, "wb") as handle:
                handle.write(struct.pack("<Q", 10 ** 12))
            with self.assertRaises(ValueError):
                read_safetensors_header(path)

    def test_max_block_index_of_ignores_non_numeric(self):
        self.assertEqual(max_block_index_of(["transformer_blocks.7.w", "transformer_blocks.x.w"]), 7)
        self.assertIsNone(max_block_index_of(["unet.0.w"]))


class TestWalk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with (cleaned up in tearDown)
        self.root = self.tmp.name
        for folder in ("logs/run1", "logs/run2", ".venv/lib", "node_modules/pkg",
                       "ignored", ".hidden_run3/__pycache__"):
            os.makedirs(os.path.join(self.root, folder), exist_ok=True)
        for folder, name in (("logs/run1", "transformer_gs000100_n00050.safetensors"),
                             ("logs/run1", "transformer_ema.safetensors"),
                             ("logs/run2", "transformer_gs000200_n00100.SAFETENSORS"),
                             ("logs/run2", "notes.txt"),
                             (".venv/lib", "site.safetensors"),
                             ("node_modules/pkg", "dep.safetensors"),
                             ("ignored", "other.safetensors"),
                             (".hidden_run3", "hidden.safetensors"),
                             (".hidden_run3/__pycache__", "cached.safetensors")):
            write_fake_safetensors(os.path.join(self.root, folder, name), TRANSFORMER_KEYS)

    def tearDown(self):
        self.tmp.cleanup()

    def _names(self, paths):
        return sorted(os.path.basename(path) for path in paths)

    def test_walk_skips_junk_and_hidden_dirs(self):
        found = list(iter_safetensors_files(self.root))
        self.assertEqual(self._names(found),
                         ["other.safetensors", "transformer_ema.safetensors",
                          "transformer_gs000100_n00050.safetensors",
                          "transformer_gs000200_n00100.SAFETENSORS"])
        for path in found:
            self.assertNotIn("node_modules", path)
            self.assertNotIn(".venv", path)
            self.assertNotIn("__pycache__", path)
        self.assertTrue(any(path.endswith(".SAFETENSORS") for path in found),
                        "the extension check is case insensitive")

    def test_include_hidden_adds_dot_dirs_but_not_always_skipped_ones(self):
        found = list(iter_safetensors_files(self.root, include_hidden=True))
        self.assertIn("hidden.safetensors", self._names(found))
        self.assertNotIn("site.safetensors", self._names(found), ".venv is skipped either way")
        self.assertNotIn("cached.safetensors", self._names(found), "__pycache__ is skipped either way")

    def test_root_regex_filters_by_name_and_full_path(self):
        by_name = list(iter_safetensors_files(self.root, root_regex="transformer_ema"))
        self.assertEqual([os.path.basename(path) for path in by_name], ["transformer_ema.safetensors"])
        by_dir = list(iter_safetensors_files(self.root, root_regex=r"run2"))
        self.assertTrue(by_dir, "run2 should match the uppercase .SAFETENSORS file too")
        self.assertTrue(all("run2" in path for path in by_dir))

    def test_root_regex_is_matched_case_insensitively(self):
        self.assertTrue(any("HIDDEN" in path.upper() for path in
                            iter_safetensors_files(self.root, root_regex="hidden", include_hidden=True)))
        self.assertEqual(list(iter_safetensors_files(self.root, root_regex="nothing_matches_this")), [])

    def test_max_files_stops_the_walk(self):
        self.assertEqual(len(list(iter_safetensors_files(self.root, max_files=1))), 1)

    def test_stop_callback_aborts(self):
        self.assertEqual(list(iter_safetensors_files(self.root, stop=lambda: True)), [])

    def test_nonexistent_root_yields_nothing(self):
        self.assertEqual(list(iter_safetensors_files(os.path.join(self.root, "no_such_dir"))), [])

    def test_should_skip_directory_rules(self):
        self.assertTrue(should_skip_directory("__pycache__", include_hidden=True))
        self.assertTrue(should_skip_directory(".venv", include_hidden=True))
        self.assertTrue(should_skip_directory(".cache", include_hidden=True), "named skips beat hiddenness")
        self.assertFalse(should_skip_directory("torch", include_hidden=False))
        self.assertTrue(should_skip_directory(".mydata", include_hidden=False))
        self.assertFalse(should_skip_directory(".mydata", include_hidden=True))
        self.assertTrue(should_skip_directory("mypkg.egg-info", include_hidden=True))


class TestNumberParsing(unittest.TestCase):
    def test_parse_number(self):
        self.assertEqual(parse_number("1"), (1.0, None))
        self.assertEqual(parse_number(" 0.25 "), (0.25, None))
        self.assertEqual(parse_number("-2"), (-2.0, None))
        self.assertEqual(parse_number(""), (None, "empty"))
        self.assertEqual(parse_number("abc"), (None, "not a number: 'abc'"))
        self.assertIsNotNone(parse_number("nan")[1])
        self.assertIsNotNone(parse_number("1e400")[1])

    def test_format_number_drops_trailing_zeros(self):
        self.assertEqual(format_number(1.0), "1")
        self.assertEqual(format_number(0.25), "0.25")
        self.assertEqual(format_number(0.0), "0")
        self.assertEqual(format_number(-1.5), "-1.5")


class TestTextBox(unittest.TestCase):
    def test_insert_respects_allowed_charset(self):
        box = TextBox("1", {"0", "1", "."})
        self.assertFalse(box.insert("x"))
        self.assertFalse(box.insert("5"), "'5' is outside the allowed charset")
        self.assertEqual(box.text, "1")
        self.assertTrue(box.insert("0"))
        self.assertEqual(box.text, "10")
        self.assertTrue(box.insert("."))
        self.assertEqual(box.text, "10.")

    def test_cursor_editing(self):
        box = TextBox("abc")
        box.home()
        box.insert("z")
        self.assertEqual(box.text, "zabc")
        box.right()
        box.backspace()
        self.assertEqual(box.text, "zbc")
        box.home()
        box.right()
        box.delete()  # forward delete
        self.assertEqual(box.text, "zc")
        box.clear()
        self.assertEqual((box.text, box.cursor), ("", 0))

    def test_nudge_on_a_broken_value_is_a_no_op(self):
        box = TextBox("abc")
        box.nudge(0.05)
        self.assertEqual(box.text, "abc")
        box.set("1")
        box.nudge(0.05)
        self.assertEqual(box.text, "1.05")

    def test_select_then_type_replaces_the_old_value(self):
        box = TextBox("1")
        box.select()
        box.insert("3")
        self.assertEqual(box.text, "3")
        self.assertEqual(box.cursor, 1)
        self.assertFalse(box.replacing, "the selection is consumed by the first keystroke")
        box.insert("7")
        self.assertEqual(box.text, "37")

    def test_cursor_movement_cancels_the_selection(self):
        box = TextBox("0.5", replacing=True)
        box.left()  # cursor now sits before the '5'
        self.assertFalse(box.replacing)
        box.insert("9")
        self.assertEqual(box.text, "0.95")

    def test_backspace_and_clear_cancel_the_selection(self):
        box = TextBox("10", replacing=True)
        box.backspace()
        self.assertEqual(box.text, "1")
        box.select()
        box.clear()
        self.assertEqual(box.text, "")
        self.assertFalse(box.replacing)


class TestBuildPlan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with (cleaned up in tearDown)
        self.first = os.path.join(self.tmp.name, "transformer_ema.safetensors")
        self.second = os.path.join(self.tmp.name, "transformer_gs000100_n00050.safetensors")
        for path in (self.first, self.second):
            write_fake_safetensors(path, TRANSFORMER_KEYS)
        self.out = os.path.join(self.tmp.name, "merged.safetensors")

    def tearDown(self):
        self.tmp.cleanup()

    def _rows(self, *values):
        paths = (self.first, self.second)
        if not values:
            values = ("1", "1")
        return [WeightRow(box=TextBox(value, None), path=path) for value, path in zip(values, paths)]

    def test_happy_path_normalizes_weights(self):
        check = build_plan(self._rows("3", "1"), self.out)
        self.assertTrue(check.ok, check.errors)
        self.assertEqual(check.plan.alphas, [3.0, 1.0])
        self.assertEqual(check.plan.normalized_alphas(), [0.75, 0.25])

    def test_empty_selection_is_an_error(self):
        check = build_plan([], self.out)
        self.assertFalse(check.ok)
        self.assertTrue(any("nothing selected" in error for error in check.errors))

    def test_zeros_only_selection_is_rejected(self):
        check = build_plan([WeightRow.zeros(1)], self.out)
        self.assertTrue(any("non-ZEROS" in error for error in check.errors))

    def test_weights_summing_to_zero_are_rejected(self):
        check = build_plan(self._rows("1", "-1"), self.out)
        self.assertTrue(any("add up to zero" in error for error in check.errors))

    def test_bad_number_names_the_offending_row(self):
        rows = self._rows("1", "1")
        rows[1].box.set("oops")
        check = build_plan(rows, self.out)
        self.assertTrue(any("not a number" in error for error in check.errors))

    def test_missing_file_is_an_error(self):
        rows = [WeightRow(box=TextBox("1", None), path="/nope/does_not_exist.safetensors")]
        check = build_plan(rows, self.out)
        self.assertTrue(any("missing file" in error for error in check.errors))

    def test_empty_output_is_an_error(self):
        check = build_plan(self._rows("1", "1"), "   ")
        self.assertFalse(check.ok)
        self.assertTrue(any("output path is empty" in error for error in check.errors))

    def test_wrong_extension_is_only_a_warning(self):
        check = build_plan(self._rows("1", "1"), os.path.join(self.tmp.name, "merged.ckpt"))
        self.assertTrue(check.ok, check.errors)
        self.assertTrue(any("does not end in" in warning for warning in check.warnings))

    def test_tilde_in_output_is_expanded(self):
        check = build_plan(self._rows("1", "1"), "~/merged.safetensors")
        self.assertTrue(check.ok, check.errors)
        self.assertEqual(check.plan.output_path, os.path.join(os.path.expanduser("~"), "merged.safetensors"))

    def test_overwrite_is_a_warning(self):
        open(self.out, "w").close()
        check = build_plan(self._rows("1", "1"), self.out)
        self.assertTrue(check.ok)
        self.assertTrue(any("overwrite" in warning for warning in check.warnings))

    def test_differing_key_sets_warn(self):
        known = {
            self.first: CheckpointFile(path=self.first, name="a", fingerprint="aaa"),
            self.second: CheckpointFile(path=self.second, name="b", fingerprint="bbb"),
        }
        check = build_plan(self._rows("1", "1"), self.out, known)
        self.assertTrue(any("different state_dict keys" in warning for warning in check.warnings))

    def test_matching_key_sets_do_not_warn(self):
        known = {
            self.first: CheckpointFile(path=self.first, name="a", fingerprint="aaa"),
            self.second: CheckpointFile(path=self.second, name="b", fingerprint="aaa"),
        }
        check = build_plan(self._rows("1", "1"), self.out, known)
        self.assertTrue(check.ok, check.errors)
        self.assertEqual(check.warnings, [])

    def test_zeros_row_is_kept_in_the_plan(self):
        rows = [WeightRow.for_file(self.first), WeightRow.zeros(0.5)]
        check = build_plan(rows, self.out)
        self.assertTrue(check.ok, check.errors)
        self.assertEqual(check.plan.paths, [self.first, ZEROS_MARKER])
        self.assertEqual(check.plan.real_paths(), [self.first])


class TestRenderingHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with (cleaned up in tearDown)
        self.first = os.path.join(self.tmp.name, "transformer_ema.safetensors")
        self.second = os.path.join(self.tmp.name, "transformer_gs000100_n00050.safetensors")
        for path in (self.first, self.second):
            write_fake_safetensors(path, TRANSFORMER_KEYS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_output_uses_common_folder(self):
        paths = ["/a/logs/run1/x.safetensors", "/a/logs/run1/y.safetensors"]
        self.assertEqual(default_output_path(paths, "/tmp"), "/a/logs/run1/merged.safetensors")
        mixed = ["/a/x.safetensors", "b/y.safetensors"]
        self.assertEqual(default_output_path(mixed, "/fallback"), "/fallback/merged.safetensors")
        self.assertEqual(default_output_path([], "/fallback"), "/fallback/merged.safetensors")

    def test_cli_command_quotes_paths_and_lists_alphas(self):
        rows = [WeightRow.for_file(self.first), WeightRow.zeros()]
        plan = build_plan(rows, os.path.join(self.tmp.name, "merged.safetensors")).plan
        self.assertIsNotNone(plan)
        command = build_cli_command("/repo", plan)
        self.assertIn("checkpoint_merger_individual.py", command)
        self.assertIn(self.first, command)
        self.assertIn("--alphas 1 1", command)
        self.assertIn(ZEROS_MARKER, command)
        self.assertIn("--output", command)

    def test_describe_plan_lists_every_entry(self):
        plan = build_plan([WeightRow.for_file(self.first), WeightRow.zeros()],
                          os.path.join(self.tmp.name, "merged.safetensors")).plan
        text = describe_plan(plan)
        self.assertIn("50.0%", text)
        self.assertIn(ZEROS_MARKER, text)
        self.assertIn("merged.safetensors", text)

    def test_step_of_reads_common_names(self):
        self.assertEqual(step_of("transformer_gs000100_n00050.safetensors"), 100)
        self.assertEqual(step_of("transformer_ema.safetensors"), 0)

    def test_sort_checkpoints_orders(self):
        files = [CheckpointFile(path="/b/x", name="x", mtime=2, size=10),
                 CheckpointFile(path="/a/y", name="y", mtime=1, size=100)]
        self.assertEqual([f.path for f in sort_checkpoints(files, "path")], ["/a/y", "/b/x"])
        self.assertEqual([f.path for f in sort_checkpoints(files, "mtime")], ["/b/x", "/a/y"])
        self.assertEqual([f.path for f in sort_checkpoints(files, "size")], ["/a/y", "/b/x"])

    def test_clamp_scroll_keeps_cursor_visible(self):
        self.assertEqual(clamp_scroll(0, 0, 5, 100), 0)
        self.assertEqual(clamp_scroll(9, 0, 5, 100), 5)
        self.assertEqual(clamp_scroll(2, 8, 5, 100), 2)
        self.assertEqual(clamp_scroll(99, 0, 5, 100), 95)
        self.assertEqual(clamp_scroll(0, 0, 0, 0), 0)

    def test_wrap_lines(self):
        self.assertEqual(wrap_lines(["abcdef"], 3), ["abc", "def"])
        self.assertEqual(wrap_lines(["", "x"], 3), ["", "x"])


class TestMergeProgress(unittest.TestCase):
    def test_snapshot_reports_file_and_tensor_position(self):
        progress = MergeProgress()
        self.assertEqual(progress.snapshot(), (0.0, "reading checkpoints..."))
        progress.start_file(1, 4, "/x")
        progress.set_keys_total(100)
        progress.set_keys_done(50)
        fraction, detail = progress.snapshot()
        self.assertAlmostEqual(fraction, (1 + 0.5) / 4)
        self.assertIn("file 2/4", detail)
        self.assertIn("tensors 50/100", detail)

    def test_saving_stage_is_last(self):
        progress = MergeProgress()
        progress.start_file(2, 2, "/x")
        progress.set_saving()
        self.assertEqual(progress.snapshot(), (1.0, "saving merged file..."))


class FakeScreen:
    """Stand-in for the curses window so the UI logic can be tested without a terminal.

    Only the handful of window methods the app calls are needed; the curses module
    functions (curs_set, has_colors) are never reached from the code paths under test
    except through try/except curses.error guards.
    """

    def __init__(self, rows=45, cols=150):
        self.rows, self.cols = rows, cols
        self.cells = {}

    def getmaxyx(self):
        return (self.rows, self.cols)

    def erase(self):
        self.cells = {}

    def addstr(self, y, x, text, attribute=0):
        self.cells[(y, x)] = text

    def addch(self, y, x, character, attribute=0):
        self.cells[(y, x)] = character

    def move(self, y, x):
        pass

    def refresh(self):
        pass

    def keypad(self, flag):
        pass

    def timeout(self, milliseconds):
        pass


def press(app, *keys):
    """Send keystrokes to the app; a string counts as one key per character."""
    for key in keys:
        values = [ord(character) for character in key] if isinstance(key, str) else [key]
        for value in values:
            app.handle_key(value)
    app.draw()


@unittest.skipIf(curses is None, "the UI needs the curses module")
class TestUIInteraction(unittest.TestCase):
    """Drives the real key handlers and renderer through a fake screen."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with (cleaned up in tearDown)
        self.ema = os.path.join(self.tmp.name, "logs", "run1", "transformer_ema.safetensors")
        self.gs = os.path.join(self.tmp.name, "logs", "run1", "transformer_gs000100_n00050.safetensors")
        self.unet = os.path.join(self.tmp.name, "logs", "run2", "plain_unet.safetensors")
        for path in (self.ema, self.gs, self.unet):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        write_fake_safetensors(self.ema, TRANSFORMER_KEYS)
        write_fake_safetensors(self.gs, TRANSFORMER_KEYS)
        write_fake_safetensors(self.unet, ["input_blocks.0.weight"])
        self.out = os.path.join(self.tmp.name, "merged.safetensors")

    def tearDown(self):
        self.tmp.cleanup()

    def make_app(self, argv=()):
        args = build_argparser().parse_args(["--root", self.tmp.name, *argv])
        app = MergerTUI(FakeScreen(), args)
        found = [describe_file(path) for path in (self.ema, self.gs, self.unet)]
        app.files = found
        app.files_by_path = {file.path: file for file in found}
        app.scanning = False
        app.draw()
        return app

    def test_transformer_filter_hides_the_unet(self):
        app = self.make_app()
        names = [file.name for file in app.visible_files()]
        self.assertNotIn("plain_unet.safetensors", names)
        press(app, "t")
        self.assertIn("plain_unet.safetensors", [file.name for file in app.visible_files()])

    def test_filter_narrows_the_list(self):
        app = self.make_app()
        press(app, "/", "ema", 27)
        names = [file.name for file in app.visible_files()]
        self.assertEqual(names, ["transformer_ema.safetensors"])

    def test_ticking_creates_weight_rows_in_tick_order(self):
        app = self.make_app()
        press(app, " ", curses.KEY_DOWN, " ")
        self.assertEqual(len(app.selected), 2)
        self.assertEqual([row.path for row in app.rows], [self.ema, self.gs])
        self.assertEqual([row.box.text for row in app.rows], ["1", "1"])
        press(app, curses.KEY_UP, " ")
        self.assertEqual(len(app.selected), 1)
        self.assertEqual(len(app.rows), 1)

    def test_select_all_and_none(self):
        app = self.make_app()
        press(app, "a")
        self.assertEqual(len(app.selected), 2)
        press(app, "n")
        self.assertEqual(app.selected, [])
        self.assertEqual(app.rows, [])

    def test_tab_to_form_selects_the_weight_for_retyping(self):
        app = self.make_app()
        press(app, " ", 9)
        self.assertEqual(app.pane, 1)
        self.assertTrue(app.rows[0].box.replacing)
        press(app, "3")
        self.assertEqual(app.rows[0].box.text, "3")

    def test_field_order_is_weights_then_output(self):
        app = self.make_app()
        press(app, " ", curses.KEY_DOWN, " ", 9)
        kinds = [field.kind for field in app.fields()]
        self.assertEqual(kinds, ["weight", "weight", "output"])
        press(app, curses.KEY_DOWN, curses.KEY_DOWN)
        self.assertEqual(app.current_field().kind, "output")

    def test_typing_the_output_path_replaces_the_suggestion(self):
        app = self.make_app()
        typed = os.path.join(self.tmp.name, "custom.safetensors")
        press(app, " ", 9, curses.KEY_DOWN, typed)
        self.assertEqual(app.output_box.text, typed)
        plan = app.plan_check().plan
        self.assertEqual(plan.output_path, typed)

    def test_suggestion_follows_selection_until_edited(self):
        app = self.make_app()
        press(app, " ", curses.KEY_DOWN, " ")
        self.assertEqual(app.output_box.text,
                         os.path.join(self.tmp.name, "logs", "run1", "merged.safetensors"))
        press(app, 9, curses.KEY_DOWN, curses.KEY_DOWN, "mine.safetensors")
        self.assertEqual(app.output_box.text, "mine.safetensors")
        press(app, 9, 9, " ")  # tab to the log pane, tab to the files pane, untick one file
        self.assertEqual(len(app.selected), 1)
        self.assertEqual(app.output_box.text, "mine.safetensors",
                         "a hand-typed output path must not be clobbered by the suggestion")

    def test_zeros_row_nudge_and_reset(self):
        app = self.make_app()
        press(app, " ", 9, "z")
        self.assertEqual(len(app.rows), 2)
        self.assertTrue(app.rows[1].is_zeros)
        self.assertEqual(app.rows[1].box.text, "1")
        press(app, "[")
        self.assertEqual(app.rows[1].box.text, "0.95")
        press(app, "]", "]", "]")
        self.assertEqual(app.rows[1].box.text, "1.1")
        press(app, "=")
        self.assertEqual([row.box.text for row in app.rows], ["1", "1"])

    def test_delete_row_unticks_its_file(self):
        app = self.make_app()
        press(app, " ", curses.KEY_DOWN, " ", 9)
        press(app, curses.KEY_DOWN, "d")  # cursor on the second weight row
        self.assertEqual(len(app.rows), 1)
        self.assertEqual(app.selected, [self.ema])

    def test_reorder_changes_file_order(self):
        app = self.make_app()
        press(app, " ", curses.KEY_DOWN, " ", 9, "}")
        self.assertEqual([row.path for row in app.rows], [self.gs, self.ema])
        press(app, "{")
        self.assertEqual([row.path for row in app.rows], [self.ema, self.gs])

    def test_sort_cycles(self):
        app = self.make_app()
        self.assertEqual(app.sort_key, "path")
        press(app, "o")
        self.assertEqual(app.sort_key, "mtime")

    def test_plan_invalid_when_nothing_ticked(self):
        app = self.make_app()
        check = app.plan_check()
        self.assertFalse(check.ok)
        self.assertTrue(any("nothing selected" in error for error in check.errors))

    def test_merge_goes_through_a_confirm_overlay(self):
        app = self.make_app()
        press(app, " ", 9, curses.KEY_DOWN, self.out, 9, "m")
        self.assertEqual(app.overlay, "confirm")
        press(app, "n")
        self.assertIsNone(app.overlay)
        self.assertFalse(os.path.exists(self.out))

    def test_messages_absorb_the_next_key(self):
        app = self.make_app()
        press(app, "m")  # nothing ticked -> an error message, not a confirm
        self.assertIsNotNone(app.message)
        self.assertIsNone(app.overlay)
        press(app, "m")  # this key only dismisses the message
        self.assertIsNone(app.message)
        self.assertIsNone(app.overlay)

    def test_help_overlay_opens_and_closes(self):
        app = self.make_app()
        press(app, "?")
        self.assertEqual(app.overlay, "help")
        press(app, "x")
        self.assertIsNone(app.overlay)

    def test_command_is_logged(self):
        app = self.make_app()
        press(app, " ", 9, "c")
        joined = " ".join(app.log)
        self.assertIn("checkpoint_merger_individual.py", joined)
        self.assertIn("--alphas", joined)

    def test_quit_without_a_running_merge(self):
        app = self.make_app()
        self.assertFalse(app.handle_key(ord("q")))

    def test_resize_is_harmless(self):
        app = self.make_app()
        self.assertTrue(app.handle_key(curses.KEY_RESIZE))

    def test_tiny_terminal_does_not_crash(self):
        app = self.make_app()
        app.screen.rows, app.screen.cols = 10, 40
        app.draw()

    @unittest.skipUnless(HAS_TORCH, "merging needs torch + safetensors")
    def test_merge_from_the_ui_writes_the_expected_tensor(self):
        base = os.path.join(self.tmp.name, "base.safetensors")
        target = os.path.join(self.tmp.name, "target.safetensors")
        for path, value in ((base, 1.0), (target, 5.0)):
            save_file({key: torch.full((1,), value) for key in TRANSFORMER_KEYS}, path)
        app = self.make_app()
        app.files = [describe_file(base), describe_file(target)]
        app.files_by_path = {file.path: file for file in app.files}

        press(app, " ", curses.KEY_DOWN, " ")            # tick base then target
        press(app, 9, "3", curses.KEY_DOWN, "1",         # weights 3 and 1
              curses.KEY_DOWN, self.out)                # output path
        press(app, 10, "y")                             # ENTER merges; 'y' confirms
        deadline = time.time() + 30
        while app.is_merging() and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(os.path.exists(self.out), " | ".join(app.log))
        with safe_open(self.out, framework="pt", device="cpu") as handle:
            merged = float(handle.get_tensor("transformer_blocks.0.attn.q.weight")[0])
        self.assertAlmostEqual(merged, 2.0)              # (3*1 + 1*5) / 4


@unittest.skipUnless(HAS_TORCH, "merging needs torch + safetensors")
class TestMergeEndToEnd(unittest.TestCase):
    """Really run checkpoint_merger_individual through the TUI's progress shim."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with (cleaned up in tearDown)
        self.keys = ["scale_shift_table", "transformer_blocks.0.w", "transformer_blocks.1.w", "proj_out.weight"]

    def tearDown(self):
        self.tmp.cleanup()

    def _make(self, name, value):
        path = os.path.join(self.tmp.name, name)
        save_file({key: torch.full((2,), float(value)) for key in self.keys}, path)
        return path

    def _read(self, path):
        with safe_open(path, framework="pt", device="cpu") as handle:
            return {key: handle.get_tensor(key).clone() for key in handle.keys()}

    def test_weighted_merge_and_progress(self):
        first = self._make("a.safetensors", 1.0)
        second = self._make("b.safetensors", 3.0)
        out = os.path.join(self.tmp.name, "merged.safetensors")
        plan = build_plan([WeightRow.for_file(first, 3), WeightRow.for_file(second, 1)], out).plan
        self.assertIsNotNone(plan)
        progress, logs = MergeProgress(), []
        execute_merge(plan, progress, logs.append)
        merged = self._read(out)["transformer_blocks.1.w"]
        self.assertTrue(torch.allclose(merged, torch.full((2,), 1.5)))  # (3*1 + 1*3) / 4
        self.assertTrue(progress.done)
        self.assertEqual(progress.snapshot()[0], 1.0)
        self.assertTrue(any("merge plan" in line for line in logs))

    def test_equal_weights_by_default(self):
        first = self._make("a.safetensors", 2.0)
        second = self._make("b.safetensors", 4.0)
        out = os.path.join(self.tmp.name, "merged.safetensors")
        plan = build_plan([WeightRow.for_file(first), WeightRow.for_file(second)], out).plan
        execute_merge(plan, MergeProgress(), lambda _text: None)
        self.assertTrue(torch.allclose(self._read(out)["transformer_blocks.0.w"], torch.full((2,), 3.0)))

    def test_zeros_entry_dilutes_the_result(self):
        first = self._make("a.safetensors", 2.0)
        out = os.path.join(self.tmp.name, "merged.safetensors")
        plan = build_plan([WeightRow.for_file(first, 1), WeightRow.zeros(1)], out).plan
        execute_merge(plan, MergeProgress(), lambda _text: None)
        self.assertTrue(torch.allclose(self._read(out)["transformer_blocks.0.w"], torch.full((2,), 1.0)))

    def test_output_folder_is_created(self):
        first = self._make("a.safetensors", 1.0)
        out = os.path.join(self.tmp.name, "nested", "deep", "merged.safetensors")
        plan = build_plan([WeightRow.for_file(first)], out).plan
        execute_merge(plan, MergeProgress(), lambda _text: None)
        self.assertTrue(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
