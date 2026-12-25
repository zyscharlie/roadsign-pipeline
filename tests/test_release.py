import json
import tempfile
import unittest
from pathlib import Path

import build_release
import demo
import inspect_sign
import validate


def record(i):
    return dict(proposal_id=f"img_{i:06d}_b0", source_id=f"BV{i:010d}",
                frame_id=f"img_{i:06d}", time_sec=3.5, frame_width=40, frame_height=40,
                bbox_xyxy=[1.9, 2.7, 32.1, 28], crop_width=31, crop_height=26,
                image_sha256="a"*64, frame_image_sha256="b"*64, split="train",
                split_group_id="group", visual_group_id="visual",
                quality_status="machine_screened_unverified",
                model_verdict={"category": "traffic_rule", "reason": "PRIVATE"},
                original_ocr_text="PRIVATE", source_frame="PRIVATE")


class ReleaseTests(unittest.TestCase):
    def test_group_and_redact(self):
        a, b = record(1), record(2)
        b["model_verdict"]["category"] = "street_name"
        b["split"] = "test"
        with self.assertRaises(ValueError):
            build_release.project([a, b])
        pairs = [(a["source_id"], b["source_id"])]
        obs, crops, stats = build_release.project([b, a], pairs)
        self.assertEqual((obs, crops, stats), build_release.project([a, b], pairs))
        self.assertEqual(stats["changed"], 1)
        self.assertEqual(len(crops), 1)
        self.assertTrue(crops[0]["category_conflict"])
        self.assertIsNone(crops[0]["category"])
        self.assertEqual(crops[0]["representative_observation_id"], a["proposal_id"])
        self.assertNotIn("PRIVATE", json.dumps([obs, crops]))
        obs[1]["bbox_xyxy"][2] = 31
        self.assertTrue(validate.validate_dataset(obs, crops)[0])

    def test_refuse_hidden_split_leak(self):
        for field in build_release.GROUP_KEYS:
            a, b = record(1), record(2)
            b.update(split="test", image_sha256="c"*64, frame_image_sha256="d"*64,
                     visual_group_id="other", split_group_id="other")
            b[field] = a[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_release.project([a, b])

    def test_refuse_empty_or_bad_inputs(self):
        self.assertTrue(validate.validate_dataset([], [])[0])
        for patch in ({"source_id": "PRIVATE"}, {"proposal_id": "PRIVATE"},
                      {"image_sha256": "PRIVATE"}, {"reasons": ["reject"]},
                      {"bbox_xyxy": [1, 2, 3, 4]}, {"time_sec": float("nan")}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                build_release.project([{**record(1), **patch}])

    def test_frozen_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            m = Path(temp)/"fixture"
            m.write_text(json.dumps(record(1)), encoding="utf-8")
            out = Path(temp)/"output"
            with self.assertRaises(ValueError):
                build_release.build(m, out, frozen=True)
            self.assertFalse(out.exists())
            build_release.build(m, out)
            self.assertEqual(len(list(inspect_sign.read(out))), 1)
            with self.assertRaises(FileExistsError):
                build_release.build(m, out)

    def test_recover_every_demo_crop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            demo.generate(root)
            for row in inspect_sign.read(root):
                frame = root/"frames"/(row["source_id"]+".png")
                self.assertTrue(inspect_sign.check(row, frame)[1])
