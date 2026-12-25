import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import validate


def valid_pair():
    observations = [
        {
            "observation_id": "obs_a",
            "crop_id": "crop_a",
            "source_id": "src_a",
            "time_sec": 1.5,
            "frame_width": 640,
            "frame_height": 360,
            "bbox_xyxy": [10, 20, 40, 50],
        },
        {
            "observation_id": "obs_b",
            "crop_id": "crop_b",
            "source_id": "src_b",
            "time_sec": 2.0,
            "frame_width": 640,
            "frame_height": 360,
            "bbox_xyxy": [100, 120, 160, 180],
        },
    ]
    crops = [
        {
            "crop_id": "crop_a",
            "representative_observation_id": "obs_a",
            "split": "train",
            "category": "street_name",
            "category_conflict": False,
            "crop_width": 30,
            "crop_height": 30,
            "label_status": "machine_unverified",
        },
        {
            "crop_id": "crop_b",
            "representative_observation_id": "obs_b",
            "split": "val",
            "category": "route_direction",
            "category_conflict": False,
            "crop_width": 60,
            "crop_height": 60,
            "label_status": "machine_unverified",
        },
    ]
    return observations, crops


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_pair(directory, observations, crops, names=("obs.jsonl", "crops.jsonl")):
    obs_path = Path(directory) / names[0]
    crop_path = Path(directory) / names[1]
    write_jsonl(obs_path, observations)
    write_jsonl(crop_path, crops)
    return obs_path, crop_path


class ValidateDatasetTests(unittest.TestCase):
    def errors_for(self, observations, crops):
        errors, _ = validate.validate_dataset(observations, crops)
        return errors

    def assert_error_contains(self, errors, fragment):
        self.assertTrue(
            any(fragment in error for error in errors),
            f"expected an error containing {fragment!r}, got {errors!r}",
        )

    def test_accepts_valid_pair(self):
        observations, crops = valid_pair()
        errors, stats = validate.validate_dataset(observations, crops)
        self.assertEqual(errors, [])
        self.assertEqual(
            stats,
            {
                "observations": 2,
                "crops": 2,
                "sources": 2,
                "splits": ["train", "val"],
            },
        )

    def test_accepts_conflict_and_float_truncation(self):
        observations, crops = valid_pair()
        observations[0]["bbox_xyxy"] = [10.9, 20.2, 40.8, 50.7]
        crops[0]["category"] = None
        crops[0]["category_conflict"] = True
        self.assertEqual(self.errors_for(observations, crops), [])

    def test_rejects_missing_and_extra_fields(self):
        for field in ("time_sec", "bbox_xyxy"):
            with self.subTest(observation_missing=field):
                observations, crops = valid_pair()
                del observations[0][field]
                errors = self.errors_for(observations, crops)
                self.assert_error_contains(errors, f"missing field(s): {field}")
        with self.subTest(observation_extra="text"):
            observations, crops = valid_pair()
            observations[0]["text"] = "North Lake Rd"
            errors = self.errors_for(observations, crops)
            self.assert_error_contains(errors, "extra field(s): text")
        with self.subTest(crop_missing="label_status"):
            observations, crops = valid_pair()
            del crops[0]["label_status"]
            errors = self.errors_for(observations, crops)
            self.assert_error_contains(errors, "missing field(s): label_status")
        with self.subTest(crop_extra="text"):
            observations, crops = valid_pair()
            crops[0]["text"] = "North Lake Rd"
            errors = self.errors_for(observations, crops)
            self.assert_error_contains(errors, "extra field(s): text")

    def test_rejects_duplicate_ids(self):
        observations, crops = valid_pair()
        observations.append(copy.deepcopy(observations[0]))
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(errors, "duplicate observation_id 'obs_a'")

        observations, crops = valid_pair()
        crops.append(copy.deepcopy(crops[0]))
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(errors, "duplicate crop_id 'crop_a'")

    def test_rejects_invalid_time_and_frame_dimensions(self):
        for value in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(time_sec=value):
                observations, crops = valid_pair()
                observations[0]["time_sec"] = value
                errors = self.errors_for(observations, crops)
                self.assert_error_contains(errors, "time_sec")
        for field, value in (
            ("frame_width", 0),
            ("frame_width", 640.0),
            ("frame_height", True),
        ):
            with self.subTest(field=field, value=value):
                observations, crops = valid_pair()
                observations[0][field] = value
                errors = self.errors_for(observations, crops)
                self.assert_error_contains(errors, f"{field} must be a positive integer")

    def test_rejects_invalid_bboxes(self):
        cases = [
            ([10, 20, 30], "four numbers"),
            (["10", 20, 40, 50], "finite numbers"),
            ([-1, 20, 40, 50], "nonnegative"),
            ([40, 20, 40, 50], "x1 must be < x2"),
            ([10, 50, 40, 50], "y1 must be < y2"),
            ([100, 20, 700, 50], "x2 exceeds frame_width"),
            ([10, 20, 40, 400], "y2 exceeds frame_height"),
            ([10, 20, float("inf"), 50], "finite numbers"),
            ([True, 20, 40, 50], "finite numbers"),
        ]
        for bbox, fragment in cases:
            with self.subTest(bbox=bbox):
                observations, crops = valid_pair()
                observations[0]["bbox_xyxy"] = bbox
                errors = self.errors_for(observations, crops)
                self.assert_error_contains(errors, fragment)

    def test_rejects_invalid_or_mismatched_crop_dimensions(self):
        for field, value, fragment in (
            ("crop_width", 0, "positive integer"),
            ("crop_width", 30.0, "positive integer"),
            ("crop_height", 31, "do not match truncated representative bbox"),
        ):
            with self.subTest(field=field, value=value):
                observations, crops = valid_pair()
                crops[0][field] = value
                errors = self.errors_for(observations, crops)
                self.assert_error_contains(errors, fragment)

        observations, crops = valid_pair()
        observations[0]["bbox_xyxy"] = [10.9, 20.1, 10.99, 30.0]
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(errors, "truncates to an empty crop")

    def test_rejects_invalid_labels(self):
        cases = [
            (
                {"category": "unknown", "category_conflict": False},
                "category must be one of",
            ),
            (
                {"category": None, "category_conflict": False},
                "category must be one of",
            ),
            (
                {"category": "street_name", "category_conflict": True},
                "category must be null when category_conflict is true",
            ),
            (
                {"category_conflict": "false"},
                "category_conflict must be a boolean",
            ),
            ({"split": "validation"}, "split must be one of"),
            ({"label_status": "verified"}, "label_status must be"),
        ]
        for updates, fragment in cases:
            with self.subTest(updates=updates):
                observations, crops = valid_pair()
                crops[0].update(updates)
                errors = self.errors_for(observations, crops)
                self.assert_error_contains(errors, fragment)

    def test_rejects_dangling_joins(self):
        observations, crops = valid_pair()
        observations[0]["crop_id"] = "missing_crop"
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(
            errors, "dangling observation crop_id 'missing_crop'"
        )
        self.assert_error_contains(errors, "dangling crop_id 'crop_a'")

        observations, crops = valid_pair()
        crops.append(
            {
                "crop_id": "crop_unused",
                "representative_observation_id": "obs_a",
                "split": "train",
                "category": "street_name",
                "category_conflict": False,
                "crop_width": 30,
                "crop_height": 30,
                "label_status": "machine_unverified",
            }
        )
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(errors, "dangling crop_id 'crop_unused'")

    def test_rejects_mismatched_representatives(self):
        observations, crops = valid_pair()
        crops[0]["representative_observation_id"] = "obs_missing"
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(
            errors, "representative_observation_id 'obs_missing' does not exist"
        )

        observations, crops = valid_pair()
        crops[0]["representative_observation_id"] = "obs_b"
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(
            errors, "mismatched representative_observation_id 'obs_b'"
        )

    def test_rejects_split_overlap_by_source(self):
        observations, crops = valid_pair()
        observations[1]["source_id"] = "src_a"
        errors = self.errors_for(observations, crops)
        self.assert_error_contains(
            errors, "split overlap: source_id 'src_a' appears in multiple splits"
        )

        crops[1]["split"] = "train"
        self.assertEqual(self.errors_for(observations, crops), [])


class ValidateJsonlTests(unittest.TestCase):
    def test_rejects_extra_fields_and_nonfinite_json(self):
        observations, crops = valid_pair()
        with tempfile.TemporaryDirectory() as directory:
            obs_path, crop_path = write_pair(directory, observations, crops)
            errors, _ = validate.validate_files(obs_path, crop_path)
            self.assertEqual(errors, [])

            extra_obs = copy.deepcopy(observations)
            extra_obs[0]["text"] = "North Lake Rd"
            write_jsonl(obs_path, extra_obs)
            errors, _ = validate.validate_files(obs_path, crop_path)
            self.assertTrue(any("extra field(s): text" in error for error in errors))

            nan_obs = copy.deepcopy(observations)
            nan_obs[0]["time_sec"] = float("nan")
            write_jsonl(obs_path, nan_obs)
            errors, _ = validate.validate_files(obs_path, crop_path)
            self.assertTrue(any("non-standard JSON constant" in error for error in errors))

            inf_obs = copy.deepcopy(observations)
            inf_obs[0]["bbox_xyxy"] = [10, 20, float("inf"), 50]
            write_jsonl(obs_path, inf_obs)
            errors, _ = validate.validate_files(obs_path, crop_path)
            self.assertTrue(any("non-standard JSON constant" in error for error in errors))

    def test_rejects_duplicate_json_keys_malformed_and_blank_lines(self):
        observations, crops = valid_pair()
        with tempfile.TemporaryDirectory() as directory:
            obs_path, crop_path = write_pair(directory, observations, crops)
            valid_line = json.dumps(observations[0])
            duplicate_key_line = valid_line.replace(
                '"observation_id": "obs_a"',
                '"observation_id": "obs_a", "observation_id": "obs_x"',
            )
            obs_path.write_text(
                duplicate_key_line + "\nnot json\n\n[]\n",
                encoding="utf-8",
            )
            errors, _ = validate.validate_files(obs_path, crop_path)
            self.assertTrue(any("duplicate object key" in error for error in errors))
            self.assertTrue(any("invalid JSON" in error for error in errors))
            self.assertTrue(any("empty line" in error for error in errors))
            self.assertTrue(any("row must be a JSON object" in error for error in errors))

    def test_cli_exit_codes(self):
        observations, crops = valid_pair()
        with tempfile.TemporaryDirectory() as directory:
            obs_path, crop_path = write_pair(directory, observations, crops)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = validate.main(
                    ["--observations", str(obs_path), "--crops", str(crop_path)]
                )
            self.assertEqual(code, 0)
            self.assertIn("OK:", stdout.getvalue())

            observations[0]["extra"] = True
            write_jsonl(obs_path, observations)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = validate.main(
                    ["--observations", str(obs_path), "--crops", str(crop_path)]
                )
            self.assertEqual(code, 1)
            self.assertIn("INVALID:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
