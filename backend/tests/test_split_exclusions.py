import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from app.services.splits import (
    build_research_split,
    recommend_class_roles,
    resolve_exclusion_manifest_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
XRAY_BAGGAGE_ROOT = REPO_ROOT / "datasets" / "xray-baggage"

EXPECTED_EXCLUDED_TRAIN_FILENAMES = [
    "024594_jpg.rf.2accf7b7f9266e1d052e27253d7dfec1.jpg",
    "034776_jpg.rf.f4cb293ad51d2d43d1e2e737088a049f.jpg",
    "025990_jpg.rf.069b504b1404b4132e78684252d40c0f.jpg",
    "035109_jpg.rf.9954f2d7cf339f0d1766a61b7054e1d4.jpg",
    "029796_jpg.rf.8566824595092fb453d788ed71641b96.jpg",
    "039787_jpg.rf.9aa35efd75bb68313dcdff2af93b61cd.jpg",
    "037476_jpg.rf.dbc29f1f266b071e5a48281ba02d84cf.jpg",
    "042798_jpg.rf.1e16bebdd2ec91f40f376fad21fafcef.jpg",
    "042459_jpg.rf.dd605b7f58fb6b25ae0affcb9a950160.jpg",
    "035803_jpg.rf.3c03f0e4e4baaec030a83ced34c38568.jpg",
    "034799_jpg.rf.2d1a475ac3ca53a6d9b6aa8ee4206059.jpg",
    "038446_jpg.rf.3166ad25b35f6366c1fe09fd6fe89c18.jpg",
    "042646_jpg.rf.9766457aba6750e9fc76e83c5b726bce.jpg",
]


def _make_mini_yolo_dataset(root: Path) -> None:
    colors = [
        (210, 50, 50),
        (50, 190, 80),
        (60, 80, 210),
        (210, 180, 40),
        (180, 60, 200),
    ]
    for sp_idx, (sp, n_per_cls) in enumerate((("train", 4), ("valid", 2), ("test", 2))):
        (root / sp / "images").mkdir(parents=True, exist_ok=True)
        (root / sp / "labels").mkdir(parents=True, exist_ok=True)
        for cid, color in enumerate(colors):
            for idx in range(n_per_cls):
                fname = f"{sp}_cls{cid}_{idx}.jpg"
                img = Image.new("RGB", (64, 64), (240 - sp_idx * 5, 240, 240))
                draw = ImageDraw.Draw(img)
                draw.rectangle([12 + idx, 12 + sp_idx * 3, 44 + idx, 48], fill=color)
                img.save(root / sp / "images" / fname, format="JPEG", quality=92)
                (root / sp / "labels" / f"{Path(fname).stem}.txt").write_text(
                    f"{cid} 0.50 0.50 0.50 0.50\n",
                    encoding="utf-8",
                )
    (root / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\nnc: 5\nnames: ['0', '1', '2', '3', '4']\n",
        encoding="utf-8",
    )


class SplitExclusionTests(unittest.TestCase):
    def test_xray_baggage_exclusion_manifest_has_exact_13_entries(self):
        manifest_path = resolve_exclusion_manifest_path(XRAY_BAGGAGE_ROOT)
        self.assertIsNotNone(manifest_path)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        exclusions = payload["exclusions"]
        self.assertEqual(len(exclusions), 13)
        self.assertEqual(
            [item["filename"] for item in exclusions],
            EXPECTED_EXCLUDED_TRAIN_FILENAMES,
        )
        self.assertTrue(all(item["split"] == "train" for item in exclusions))
        self.assertEqual(sum(1 for item in exclusions if item["counterpart_split"] == "valid"), 9)
        self.assertEqual(sum(1 for item in exclusions if item["counterpart_split"] == "test"), 4)
        self.assertTrue(all(bool(item["reason"].strip()) for item in exclusions))

    def test_explicit_manifest_filtering_does_not_drop_unlisted_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "synthetic_ds"
            _make_mini_yolo_dataset(ds_dir)

            excl_path = root / "exclusions.json"
            excl_path.write_text(
                json.dumps(
                    {
                        "exclusions": [
                            {
                                "split": "train",
                                "filename": "train_cls0_0.jpg",
                                "counterpart_split": "valid",
                                "counterpart_filename": "valid_cls0_0.jpg",
                                "reason": "Synthetic near-duplicate test exclusion",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Without exclusion manifest: all 20 train images remain
            clean_default = build_research_split(
                dataset_root=ds_dir,
                output_dir=root / "split_default",
                seed=42,
            )
            self.assertEqual(clean_default["split_summary"]["train"]["total_images"], 20)
            self.assertEqual(clean_default["excluded_images"], [])
            self.assertIsNone(clean_default["exclusion_manifest"])

            # With explicit exclusion manifest: exactly 1 train image is excluded
            filtered = build_research_split(
                dataset_root=ds_dir,
                output_dir=root / "split_filtered",
                seed=42,
                exclude_manifest_path=excl_path,
            )
            self.assertEqual(filtered["split_summary"]["train"]["total_images"], 19)
            self.assertEqual(filtered["split_summary"]["val"]["total_images"], 10)
            self.assertEqual(filtered["split_summary"]["test"]["total_images"], 10)
            self.assertEqual(len(filtered["excluded_images"]), 1)
            self.assertEqual(filtered["excluded_images"][0]["filename"], "train_cls0_0.jpg")
            self.assertEqual(
                filtered["excluded_images"][0]["reason"],
                "Synthetic near-duplicate test exclusion",
            )
            train_roi_names = {Path(r["image_path"]).name for r in filtered["rois"]["train"]}
            self.assertNotIn("train_cls0_0.jpg", train_roi_names)
            val_roi_names = {Path(r["image_path"]).name for r in filtered["rois"]["val"]}
            self.assertIn("valid_cls0_0.jpg", val_roi_names)

            # Guard against excluding val/test images
            bad_excl = root / "bad_exclusions.json"
            bad_excl.write_text(
                json.dumps({"exclusions": [{"split": "val", "filename": "valid_cls0_0.jpg"}]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Only 'train' split exclusions"):
                build_research_split(
                    dataset_root=ds_dir,
                    output_dir=root / "split_bad",
                    exclude_manifest_path=bad_excl,
                )

    @unittest.skipUnless(XRAY_BAGGAGE_ROOT.is_dir(), "datasets/xray-baggage not present")
    def test_xray_baggage_clean_split_exclusions_retention_isolation_and_determinism(self):
        # Confirm original dataset counts are untouched before and after
        self.assertEqual(len(list((XRAY_BAGGAGE_ROOT / "train" / "images").glob("*"))), 6181)
        self.assertEqual(len(list((XRAY_BAGGAGE_ROOT / "valid" / "images").glob("*"))), 1766)
        self.assertEqual(len(list((XRAY_BAGGAGE_ROOT / "test" / "images").glob("*"))), 883)

        manifest_path = resolve_exclusion_manifest_path(XRAY_BAGGAGE_ROOT)
        excl_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_val_counterparts = {
            e["counterpart_filename"] for e in excl_payload["exclusions"] if e["counterpart_split"] == "valid"
        }
        expected_test_counterparts = {
            e["counterpart_filename"] for e in excl_payload["exclusions"] if e["counterpart_split"] == "test"
        }
        roles = recommend_class_roles(["0", "1", "2", "3", "4"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m1 = build_research_split(
                dataset_root=XRAY_BAGGAGE_ROOT,
                output_dir=root / "split_run1",
                base_classes=roles["base_classes"],
                novel_classes=roles["novel_classes"],
                unknown_classes=roles["unknown_classes"],
                seed=42,
            )
            m2 = build_research_split(
                dataset_root=XRAY_BAGGAGE_ROOT,
                output_dir=root / "split_run2",
                base_classes=roles["base_classes"],
                novel_classes=roles["novel_classes"],
                unknown_classes=roles["unknown_classes"],
                seed=42,
            )

            # All 13 train duplicates excluded; val (1766) and test (883) preserved
            self.assertEqual(m1["split_summary"]["train"]["total_images"], 6181 - 13)
            self.assertEqual(m1["split_summary"]["val"]["total_images"], 1766)
            self.assertEqual(m1["split_summary"]["test"]["total_images"], 883)
            self.assertEqual(m1["base_classes"], ["0", "1", "3"])
            self.assertEqual(m1["novel_classes"], ["4"])
            self.assertEqual(m1["unknown_classes"], ["2"])

            excluded_names = [e["filename"] for e in m1["excluded_images"]]
            self.assertEqual(len(excluded_names), 13)
            self.assertEqual(set(excluded_names), set(EXPECTED_EXCLUDED_TRAIN_FILENAMES))
            self.assertTrue(all(bool(e["reason"].strip()) for e in m1["excluded_images"]))

            # Excluded files absent from train RoIs, support pools, and generated YOLO train dirs
            train_roi_names = {Path(r["image_path"]).name for r in m1["rois"]["train"]}
            self.assertEqual(train_roi_names & set(EXPECTED_EXCLUDED_TRAIN_FILENAMES), set())

            base_yolo_train = {
                p.name for p in (root / "split_run1" / "base_yolo" / "images" / "train").glob("*")
            }
            prop_yolo_train = {
                p.name for p in (root / "split_run1" / "proposal_yolo" / "images" / "train").glob("*")
            }
            self.assertEqual(base_yolo_train & set(EXPECTED_EXCLUDED_TRAIN_FILENAMES), set())
            self.assertEqual(prop_yolo_train & set(EXPECTED_EXCLUDED_TRAIN_FILENAMES), set())

            for k_str, by_cls in m1["support_pools"].items():
                for cname, idxs in by_cls.items():
                    for idx in idxs:
                        rec = m1["rois"]["train"][idx]
                        self.assertEqual(rec["class_name"], cname)
                        self.assertIn(rec["role"], {"base", "novel"})
                        self.assertNotIn(Path(rec["image_path"]).name, EXPECTED_EXCLUDED_TRAIN_FILENAMES)

            # All 13 validation/test counterparts retained
            val_roi_names = {Path(r["image_path"]).name for r in m1["rois"]["val"]}
            test_roi_names = {Path(r["image_path"]).name for r in m1["rois"]["test"]}
            self.assertTrue(expected_val_counterparts.issubset(val_roi_names))
            self.assertTrue(expected_test_counterparts.issubset(test_roi_names))

            # SHA-256 train vs eval isolation still passes
            train_hashes = {r["image_sha256"] for r in m1["rois"]["train"]}
            eval_hashes = set(m1["eval_image_hashes"])
            self.assertEqual(train_hashes & eval_hashes, set())

            # Deterministic repeatability across runs
            self.assertEqual(m1["split_summary"], m2["split_summary"])
            self.assertEqual(m1["excluded_images"], m2["excluded_images"])
            self.assertEqual(m1["support_pools"], m2["support_pools"])
            self.assertEqual(m1["rois"], m2["rois"])

        # Original dataset untouched after test
        self.assertEqual(len(list((XRAY_BAGGAGE_ROOT / "train" / "images").glob("*"))), 6181)
        self.assertEqual(len(list((XRAY_BAGGAGE_ROOT / "valid" / "images").glob("*"))), 1766)
        self.assertEqual(len(list((XRAY_BAGGAGE_ROOT / "test" / "images").glob("*"))), 883)


if __name__ == "__main__":
    unittest.main()
