"""
Unit tests for utils/checkpoint_merger_tui.py.

The TUI itself (curses) is not exercised here; these tests cover the logic that is
hairy enough to get wrong: safetensors header parsing, the file walk, weight/ramp
parsing and validation, and - when torch is available - an actual merge run through
the progress shim that replaces the merger's tqdm.
"""
import json
import os
import struct
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import save_file
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from utils.checkpoint_merger_tui import (
    CheckpointFile,
    TextBox,
    WeightRow,
    build_cli_command,
    build_plan,
    build_ramp_blockwise,
    clamp_scroll,
    default_output_path,
    describe_plan,
    describe_file,
    execute_merge,
    format_number,
    iter_safetensors_files,
    max_block_index_of,
    parse_number,
    parse_ramp_points,
    read_safetensors_header,
    should_skip_directory,
    sort_checkpoints,
    step_of,
    wrap_lines,
    MergeProgress,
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
        self.tmp = tempfile.TemporaryDirectory()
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
        found = list(iter_safetensors_files(self.root, max_files=1))
        self.assertEqual(len(found), 1)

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

    def test_parse_ramp_points_sorts_and_validates(self):
        points, error = parse_ramp_points("20 0.8 0 0.2")
        self.assertIsNone(error)
        self.assertEqual(points, [(0, 0.2), (20, 0.8)])
        self.assertEqual(parse_ramp_points(""), (None, None))
        self.assertIsNotNone(parse_ramp_points("1")[1])
        self.assertIsNotNone(parse_ramp_points("1 0.5, 1 0.2")[1])
        self.assertIsNotNone(parse_ramp_points("x 0.5")[1])

    def test_build_ramp_from_to(self):
        points, error = build_ramp_blockwise("0", "28", "", 2)
        self.assertIsNone(error)
        self.assertEqual(points, [(0, 0.0), (28, 1.0)])
        self.assertIsNotNone(build_ramp_blockwise("0", "", "", 2)[1])
        self.assertIsNotNone(build_ramp_blockwise("3", "3", "", 2)[1])
        self.assertIsNotNone(build_ramp_blockwise("0", "28", "", 3)[1])
        self.assertIsNotNone(build_ramp_blockwise("0", "28", "0 0.5", 2)[1])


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


class TestBuildPlan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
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
        check = build_plan(self._rows("3", "1"), self.out, "", "", "")
        self.assertTrue(check.ok, check.errors)
        self.assertEqual(check.plan.alphas, [3.0, 1.0])
        self.assertEqual(check.plan.normalized_alphas(), [0.75, 0.25])

    def test_empty_selection_is_an_error(self):
        check = build_plan([], self.out, "", "", "")
        self.assertFalse(check.ok)
        self.assertTrue(any("nothing selected" in error for error in check.errors))

    def test_zeros_only_selection_is_rejected(self):
        check = build_plan([WeightRow.zeros(1)], self.out, "", "", "")
        self.assertTrue(any("non-ZEROS" in error for error in check.errors))

    def test_weights_summing_to_zero_are_rejected(self):
        check = build_plan(self._rows("1", "-1"), self.out, "", "", "")
        self.assertTrue(any("add up to zero" in error for error in check.errors))

    def test_bad_number_names_the_offending_row(self):
        rows = self._rows("1", "1")
        rows[1].box.set("oops")
        check = build_plan(rows, self.out, "", "", "")
        self.assertTrue(any("not a number" in error for error in check.errors))

    def test_missing_file_is_an_error(self):
        rows = [WeightRow(box=TextBox("1", None), path="/nope/does_not_exist.safetensors")]
        check = build_plan(rows, self.out, "", "", "")
        self.assertTrue(any("missing file" in error for error in check.errors))

    def test_empty_output_is_an_error(self):
        check = build_plan(self._rows("1", "1"), "   ", "", "", "")
        self.assertFalse(check.ok)
        self.assertTrue(any("output path is empty" in error for error in check.errors))

    def test_wrong_extension_is_only_a_warning(self):
        check = build_plan(self._rows("1", "1"), os.path.join(self.tmp.name, "merged.ckpt"), "", "", "")
        self.assertTrue(check.ok, check.errors)
        self.assertTrue(any("does not end in" in warning for warning in check.warnings))

    def test_tilde_in_output_is_expanded(self):
        home = os.path.expanduser("~")
        check = build_plan(self._rows("1", "1"), "~/merged.safetensors", "", "", "")
        self.assertTrue(check.ok, check.errors)
        self.assertEqual(check.plan.output_path, os.path.join(home, "merged.safetensors"))

    def test_overwrite_is_a_warning(self):
        open(self.out, "w").close()
        check = build_plan(self._rows("1", "1"), self.out, "", "", "")
        self.assertTrue(check.ok)
        self.assertTrue(any("overwrite" in warning for warning in check.warnings))

    def test_differing_key_sets_warn(self):
        known = {
            self.first: CheckpointFile(path=self.first, name="a", fingerprint="aaa"),
            self.second: CheckpointFile(path=self.second, name="b", fingerprint="bbb"),
        }
        check = build_plan(self._rows("1", "1"), self.out, "", "", "", known)
        self.assertTrue(any("different state_dict keys" in warning for warning in check.warnings))

    def test_ramp_beyond_last_block_warns(self):
        known = {
            self.first: CheckpointFile(path=self.first, name="a", fingerprint="aaa", max_block_index=27),
            self.second: CheckpointFile(path=self.second, name="b", fingerprint="aaa", max_block_index=27),
        }
        check = build_plan(self._rows("1", "1"), self.out, "0", "99", "", known)
        self.assertTrue(check.ok)
        self.assertTrue(any("past the last block" in warning for warning in check.warnings))

    def test_zeros_row_is_kept_in_the_plan(self):
        rows = [WeightRow.for_file(self.first), WeightRow.zeros(0.5)]
        check = build_plan(rows, self.out, "", "", "")
        self.assertTrue(check.ok, check.errors)
        self.assertEqual(check.plan.paths, [self.first, ZEROS_MARKER])
        self.assertEqual(check.plan.real_paths(), [self.first])


class TestRenderingHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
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

    def test_cli_command_quotes_paths_with_spaces(self):
        rows = [WeightRow.for_file(self.first), WeightRow.zeros()]
        plan = build_plan(rows, os.path.join(self.tmp.name, "merged.safetensors"), "", "", "").plan
        self.assertIsNotNone(plan)
        command = build_cli_command("/repo", plan)
        self.assertIn("checkpoint_merger_individual.py", command)
        self.assertIn(self.first, command)
        self.assertIn("--alphas 1 1", command)
        self.assertIn(ZEROS_MARKER, command)

    def test_cli_command_covers_both_ramp_variants(self):
        rows = [WeightRow.for_file(self.first), WeightRow.for_file(self.second)]
        ramped = build_plan(rows, os.path.join(self.tmp.name, "m1.safetensors"), "0", "27", "").plan
        self.assertIn("--ramp_blockwise_from 0 --ramp_blockwise_to 27", build_cli_command("/repo", ramped))

        complex_plan = build_plan(rows, os.path.join(self.tmp.name, "m2.safetensors"), "", "", "0 0.1 27 0.9").plan
        self.assertIn("--ramp_blockwise_complex 0 0.1 27 0.9", build_cli_command("/repo", complex_plan))

    def test_describe_plan_shows_weights_and_ramp(self):
        plan = build_plan([WeightRow.for_file(self.first), WeightRow.zeros()],
                          os.path.join(self.tmp.name, "merged.safetensors"), "", "", "").plan
        text = describe_plan(plan)
        self.assertIn("50.0%", text)
        self.assertIn(ZEROS_MARKER, text)
        self.assertIn("merged.safetensors", text)

        ramped = build_plan([WeightRow.for_file(self.first), WeightRow.for_file(self.second)],
                            os.path.join(self.tmp.name, "merged.safetensors"), "0", "27", "").plan
        self.assertIn("blockwise ramp", describe_plan(ramped))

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


@unittest.skipUnless(HAS_TORCH, "merging needs torch + safetensors")
class TestMergeEndToEnd(unittest.TestCase):
    """Really run checkpoint_merger_individual through the TUI's progress shim."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.keys = ["scale_shift_table", "transformer_blocks.0.w", "transformer_blocks.1.w", "proj_out.weight"]

    def tearDown(self):
        self.tmp.cleanup()

    def _make(self, name, value):
        from safetensors import safe_open
        path = os.path.join(self.tmp.name, name)
        tensors = {key: torch.full((2,), float(value)) for key in self.keys}
        save_file(tensors, path)
        return path

    def _read(self, path):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as handle:
            return {key: handle.get_tensor(key).clone() for key in handle.keys()}

    def test_weighted_merge_and_progress(self):
        first = self._make("a.safetensors", 1.0)
        second = self._make("b.safetensors", 3.0)
        out = os.path.join(self.tmp.name, "merged.safetensors")
        plan = build_plan([WeightRow.for_file(first, 3), WeightRow.for_file(second, 1)],
                          out, "", "", "").plan
        self.assertIsNotNone(plan)
        progress, logs = MergeProgress(), []
        execute_merge(plan, progress, logs.append)
        merged = self._read(out)["transformer_blocks.1.w"]
        self.assertTrue(torch.allclose(merged, torch.full((2,), 1.5)))  # (3*1 + 1*3) / 4
        self.assertTrue(progress.done)
        self.assertEqual(progress.snapshot()[0], 1.0)

    def test_zeros_entry_dilutes_the_result(self):
        first = self._make("a.safetensors", 2.0)
        out = os.path.join(self.tmp.name, "merged.safetensors")
        plan = build_plan([WeightRow.for_file(first, 1), WeightRow.zeros(1)], out, "", "", "").plan
        execute_merge(plan, MergeProgress(), lambda _text: None)
        merged = self._read(out)["transformer_blocks.0.w"]
        self.assertTrue(torch.allclose(merged, torch.full((2,), 1.0)))

    def test_blockwise_ramp_uses_two_files(self):
        base = self._make("a.safetensors", 0.0)
        target = self._make("b.safetensors", 10.0)
        out = os.path.join(self.tmp.name, "ramped.safetensors")
        plan = build_plan([WeightRow.for_file(base, 1), WeightRow.for_file(target, 1)],
                          out, "0", "1", "").plan
        execute_merge(plan, MergeProgress(), lambda _text: None)
        merged = self._read(out)
        self.assertAlmostEqual(float(merged["transformer_blocks.0.w"][0]), 0.0, places=5)
        self.assertAlmostEqual(float(merged["transformer_blocks.1.w"][0]), 10.0, places=5)

    def test_output_folder_is_created(self):
        first = self._make("a.safetensors", 1.0)
        out = os.path.join(self.tmp.name, "nested", "deep", "merged.safetensors")
        plan = build_plan([WeightRow.for_file(first)], out, "", "", "").plan
        execute_merge(plan, MergeProgress(), lambda _text: None)
        self.assertTrue(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
