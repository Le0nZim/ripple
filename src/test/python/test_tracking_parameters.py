"""Unit tests for tracking parameter validation helpers."""

import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "main" / "python"))
from tracking_server import _correction_style as correction_style
from tracking_server import _normalize_blob_search_radius as normalize_blob_search_radius
from tracking_server import _suggest_range as suggest_range


class TrackingParameterValidationTest(unittest.TestCase):
    def test_blob_search_radius_below_five(self):
        self.assertEqual(2, normalize_blob_search_radius(2))
        self.assertEqual(1, normalize_blob_search_radius(1))
        self.assertEqual(4, normalize_blob_search_radius(4.4))

    def test_blob_search_radius_rejects_invalid(self):
        self.assertEqual(15, normalize_blob_search_radius(0))
        self.assertEqual(15, normalize_blob_search_radius(-1))
        self.assertEqual(15, normalize_blob_search_radius("bad"))

    def test_suggest_range_is_clip_local(self):
        self.assertIsNone(suggest_range({}, 0))
        self.assertEqual((31, 91), suggest_range({"suggest_first": 31, "suggest_last": 91}, 0))
        self.assertEqual((1, 61), suggest_range({"suggest_first": 31, "suggest_last": 91}, 30))
        self.assertEqual((None, 5), suggest_range({"suggest_last": 35}, 30))
        self.assertIsNone(suggest_range({"suggest_first": "x"}, 0))

    def test_correction_style_defaults_to_riptide(self):
        for value, style in ((None, "riptide"), ("", "riptide"), (" riptide ", "riptide"),
                             ("full_blend", "full_blend"), ("blob_assisted", "blob_assisted")):
            log = io.StringIO()
            with self.subTest(value=value), contextlib.redirect_stderr(log):
                request = {} if value is None else {"correction_method": value}
                self.assertEqual(style, correction_style(request))
                self.assertEqual("", log.getvalue())

    def test_removed_or_unknown_style_runs_as_riptide_and_says_so(self):
        for value in ("corridor_dp", "no_such_style"):
            log = io.StringIO()
            with self.subTest(value=value), contextlib.redirect_stderr(log):
                self.assertEqual("riptide", correction_style({"correction_method": value}))
                self.assertEqual(1, len(log.getvalue().splitlines()))
                self.assertIn(value, log.getvalue())


if __name__ == "__main__":
    unittest.main()
