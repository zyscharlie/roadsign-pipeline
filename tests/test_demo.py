import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import demo
import validate


def load_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line
    ]


def boxes_do_not_overlap(first, second):
    return (
        first[2] <= second[0]
        or second[2] <= first[0]
        or first[3] <= second[1]
        or second[3] <= first[1]
    )


class DemoExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name) / "example"
        cls.summary = demo.generate(cls.out)
        cls.observations = load_jsonl(cls.out / "observations.jsonl")
        cls.crops = load_jsonl(cls.out / "crops.jsonl")
        cls.report = json.loads(
            (cls.out / "grouping_report.json").read_text(encoding="utf-8")
        )
        cls.provenance = json.loads(
            (cls.out / "PROVENANCE.json").read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def crops_by_text(self):
        result = {}
        for crop in self.report["crops"]:
            for text in crop["texts"]:
                result.setdefault(text, []).append(crop)
        return result

    def test_manifests_validate_with_exact_schema_and_counts(self):
        errors, stats = validate.validate_files(
            self.out / "observations.jsonl", self.out / "crops.jsonl"
        )
        self.assertEqual(errors, [])
        self.assertEqual(stats["observations"], 9)
        self.assertEqual(stats["crops"], 7)
        self.assertEqual(stats["sources"], 4)
        self.assertEqual(stats["splits"], ["test", "train", "val"])
        self.assertEqual(self.summary["observations"], 9)
        self.assertEqual(self.summary["crops"], 7)
        self.assertEqual(self.summary["sources"], 4)
        self.assertEqual(
            self.summary["split_counts"], {"train": 5, "val": 1, "test": 1}
        )
        for row in self.observations:
            self.assertEqual(set(row), set(validate.OBSERVATION_FIELDS))
        for row in self.crops:
            self.assertEqual(set(row), set(validate.CROP_FIELDS))

    def test_required_example_scenarios_are_present(self):
        by_text = self.crops_by_text()

        # Valid word signs.
        self.assertIn("North Lake Rd", by_text)
        self.assertIn("No Entry", by_text)

        # Mixed script and its plain-text fixture.
        mixed_text = (
            PROJECT_ROOT / "fixtures" / "mixed_script.txt"
        ).read_text(encoding="utf-8").strip()
        self.assertEqual(mixed_text, "北山 / Beishan")
        self.assertEqual(by_text[mixed_text][0]["texts"], [mixed_text])

        # Digits-only candidate is rejected before it can enter either manifest.
        self.assertEqual(len(self.report["rejections"]), 1)
        rejection = self.report["rejections"][0]
        self.assertTrue(rejection["synthetic_fixture"])
        self.assertEqual(rejection["text"], "2026")
        self.assertEqual(rejection["reason"], "digits_only")
        observation_ids = {row["observation_id"] for row in self.observations}
        self.assertNotIn("synth_obs_orchard_primary_digits", observation_ids)
        self.assertFalse(any("2026" in crop["texts"] for crop in self.report["crops"]))

        # Two non-overlapping same-text panels in one frame, each a distinct crop.
        northlake = by_text["North Lake Rd"]
        self.assertEqual(len(northlake), 2)
        self.assertNotEqual(northlake[0]["crop_id"], northlake[1]["crop_id"])
        first_box = tuple(northlake[0]["truncated_crop_box_xyxy"])
        second_box = tuple(northlake[1]["truncated_crop_box_xyxy"])
        self.assertTrue(boxes_do_not_overlap(first_box, second_box))
        self.assertFalse(boxes_do_not_overlap(first_box, first_box))

        # Each panel repeats exactly across the two uploads of the same source.
        for crop in northlake:
            self.assertEqual(len(crop["observations"]), 2)
            self.assertEqual(
                {obs["upload_id"] for obs in crop["observations"]},
                {
                    "synth_upload_northlake_primary",
                    "synth_upload_northlake_reupload",
                },
            )
            self.assertEqual(
                {obs["source_id"] for obs in crop["observations"]},
                {"synth_src_northlake"},
            )
            self.assertEqual(crop["split"], "train")

        # Inconsistent cached predictions become null + conflict flag.
        conflict = by_text["Old Mill Lane"][0]
        self.assertTrue(conflict["category_conflict"])
        self.assertIsNone(conflict["category"])
        self.assertEqual(
            conflict["predicted_categories"],
            sorted(["street_name", "public_wayfinding"]),
        )

        # All non-conflict category values are represented and all splits are used.
        resolved = {
            crop["category"]
            for crop in self.report["crops"]
            if not crop["category_conflict"]
        }
        self.assertEqual(resolved, set(demo.CATEGORIES))
        self.assertEqual(
            {crop["split"] for crop in self.report["crops"]},
            {"train", "val", "test"},
        )

    def test_crop_ids_files_and_representatives(self):
        observations_by_id = {
            row["observation_id"]: row for row in self.observations
        }
        for crop in self.crops:
            crop_id = crop["crop_id"]
            crop_path = self.out / "crops" / f"{crop_id}.png"
            self.assertTrue(crop_path.is_file())
            raw = crop_path.read_bytes()
            self.assertEqual(
                crop_id, "synth_crop_" + hashlib.sha256(raw).hexdigest()
            )
            with Image.open(io.BytesIO(raw)) as image:
                self.assertEqual(
                    image.size, (crop["crop_width"], crop["crop_height"])
                )

            matching = [
                row for row in self.observations if row["crop_id"] == crop_id
            ]
            self.assertTrue(matching)
            representative_id = crop["representative_observation_id"]
            self.assertEqual(
                representative_id,
                min(row["observation_id"] for row in matching),
            )
            representative = observations_by_id[representative_id]
            self.assertEqual(representative["crop_id"], crop_id)
            x1, y1, x2, y2 = (
                math.trunc(value) for value in representative["bbox_xyxy"]
            )
            self.assertEqual(crop["crop_width"], x2 - x1)
            self.assertEqual(crop["crop_height"], y2 - y1)
            self.assertEqual(crop["label_status"], "machine_unverified")
            self.assertIn(crop["split"], ("train", "val", "test"))

            preview_path = self.out / "previews" / f"{crop_id}.png"
            self.assertTrue(preview_path.is_file())
            with Image.open(preview_path) as preview:
                self.assertEqual(preview.size, (992, 392))

        for source_id in {row["source_id"] for row in self.observations}:
            self.assertTrue((self.out / "frames" / f"{source_id}.png").is_file())

    def test_inputs_and_outputs_are_labelled_synthetic_and_use_relative_paths(self):
        fixture = json.loads(
            (PROJECT_ROOT / "fixtures" / "machine_observations.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertTrue(fixture["synthetic_fixture"])
        self.assertTrue(fixture["candidates"])
        for candidate in fixture["candidates"]:
            self.assertTrue(candidate["synthetic_fixture"])
        self.assertTrue(self.report["synthetic_fixture"])
        self.assertTrue(self.provenance["synthetic_fixture"])

        for relative in (
            "observations.jsonl",
            "crops.jsonl",
            "grouping_report.json",
            "PROVENANCE.json",
        ):
            text = (self.out / relative).read_text(encoding="utf-8")
            self.assertNotIn(str(PROJECT_ROOT), text)
            for prefix in (
                "/" + "Users" + "/",
                "/" + "home" + "/",
                "/" + "tmp" + "/",
            ):
                self.assertNotIn(prefix, text)

        for crop in self.report["crops"]:
            self.assertFalse(Path(crop["crop_file"]).is_absolute())
            self.assertFalse(Path(crop["preview_file"]).is_absolute())
            for observation in crop["observations"]:
                self.assertFalse(Path(observation["frame_file"]).is_absolute())

    def test_generation_is_byte_for_byte_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            second_out = Path(directory) / "example"
            second_summary = demo.generate(second_out)
            self.assertEqual(second_summary, self.summary)

            def snapshot(root):
                return {
                    path.relative_to(root).as_posix(): path.read_bytes()
                    for path in sorted(root.rglob("*"))
                    if path.is_file()
                }

            self.assertEqual(snapshot(second_out), snapshot(self.out))

    def test_text_filter_and_cjk_vector_glyphs(self):
        self.assertEqual(demo.validate_sign_text("North Lake Rd"), (True, None))
        self.assertEqual(demo.validate_sign_text("北山 / Beishan"), (True, None))
        self.assertEqual(demo.validate_sign_text("2026"), (False, "digits_only"))
        self.assertEqual(demo.validate_sign_text("   "), (False, "empty_text"))
        self.assertEqual(demo.validate_sign_text("---"), (False, "no_letters"))
        self.assertIn("北", demo.CJK_STROKES)
        self.assertIn("山", demo.CJK_STROKES)


if __name__ == "__main__":
    unittest.main()
