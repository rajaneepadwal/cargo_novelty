"""
Synthetic Unit & Methodology Audit Tests for Meta-XRay.

NOTE: All tests in this module construct tiny synthetic RGB images in temporary
directories to verify split invariants, leakage prevention, calibration
isolation, and fair baseline execution. They do NOT represent real X-ray
dataset experiments or real-world detection/open-set performance.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageDraw

from app.services.experiments import run_research_experiment
from app.services.meta_xray import (
    ROI_CROP_MARGIN,
    MetaXRayEncoder,
    _compute_fpr_at_tpr,
    _select_known_tpr_threshold,
    adapt_few_shot_model,
    build_pretrained_prototype_baseline,
    calibrate_and_evaluate_open_set,
    calibrate_open_set_threshold,
    crop_box_xyxy,
    evaluate_open_set,
    load_meta_checkpoint,
    train_conventional_classifier,
    train_episodic_meta_model,
)
from app.services.splits import (
    build_research_split,
    compute_bytes_sha256,
    compute_file_sha256,
)


def _make_synthetic_dataset(
    root: Path,
    include_test: bool = True,
    val_include_unknown: bool = True,
    color_shift: int = 0,
) -> None:
    colors = [
        ((220 + color_shift) % 255, 60, 60),    # class 0 (base)
        (60, (180 + color_shift) % 255, 90),    # class 1 (base)
        (70, 110, (230 - color_shift) % 255),   # class 2 (unknown)
        ((220 - color_shift) % 255, 175, 45),   # class 3 (base)
        (170, 70, (210 - color_shift) % 255),   # class 4 (novel)
    ]
    splits = [("train", 6), ("val", 4)]
    if include_test:
        splits.append(("test", 3))

    for sp_idx, (split_name, count) in enumerate(splits):
        img_dir = root / split_name / "images"
        lbl_dir = root / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for cls_id, color in enumerate(colors):
            if split_name == "val" and not val_include_unknown and cls_id == 2:
                continue
            for idx in range(count):
                bg = (234 + sp_idx, 232 + (idx % 5), 224 + (color_shift % 7))
                img = Image.new("RGB", (96, 96), bg)
                draw = ImageDraw.Draw(img)
                dx = (idx % 3) - 1
                dy = (sp_idx % 3) - 1
                draw.rectangle([24 + dx, 24 + dy, 72 + dx, 72 + dy], fill=color)
                stem = f"{split_name}_c{cls_id}_{idx}"
                img.save(img_dir / f"{stem}.jpg")
                (lbl_dir / f"{stem}.txt").write_text(
                    f"{cls_id} 0.5 0.5 0.5 0.5\n", encoding="utf-8"
                )

    yaml_lines = [
        "train: train/images",
        "val: val/images",
    ]
    if include_test:
        yaml_lines.append("test: test/images")
    yaml_lines.extend([
        "nc: 5",
        "names: ['0', '1', '2', '3', '4']",
    ])
    (root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


class SyntheticLeakageAuditTests(unittest.TestCase):
    """Synthetic unit tests checking train/val/test isolation and role separation."""

    def test_train_val_test_images_and_support_pools_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=True)

            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=split_dir,
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )

            train_imgs = {r["image_path"] for r in manifest["rois"]["train"]}
            val_imgs = {r["image_path"] for r in manifest["rois"]["val"]}
            test_imgs = {r["image_path"] for r in manifest["rois"]["test"]}

            self.assertEqual(train_imgs & val_imgs, set())
            self.assertEqual(train_imgs & test_imgs, set())
            self.assertEqual(val_imgs & test_imgs, set())

            for shot_key, class_map in manifest["support_pools"].items():
                self.assertNotIn("2", class_map, f"Unknown class leaked into {shot_key}-shot support pool")
                for indices in class_map.values():
                    support_imgs = {manifest["rois"]["train"][i]["image_path"] for i in indices}
                    self.assertEqual(support_imgs & val_imgs, set())
                    self.assertEqual(support_imgs & test_imgs, set())

    def test_unknown_class_excluded_from_base_yolo_and_episodic_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=True)

            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=split_dir,
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )

            for sp in ("train", "val"):
                for lbl in (split_dir / "base_yolo" / "labels" / sp).glob("*.txt"):
                    self.assertNotIn("_c2_", lbl.stem)
                    self.assertNotIn("_c4_", lbl.stem)

            seen_training_classes: set[str] = set()
            from app.services import meta_xray as mx_mod
            original_batch_fn = mx_mod._tensor_batch_from_records

            def spy_batch(records, train=False, domain_name="source_clean"):
                if train:
                    for rec in records:
                        seen_training_classes.add(rec["class_name"])
                return original_batch_fn(records, train=train, domain_name=domain_name)

            with patch("app.services.meta_xray._tensor_batch_from_records", side_effect=spy_batch):
                train_episodic_meta_model(
                    manifest_path=Path(manifest["manifest_path"]),
                    checkpoint_path=root / "meta.pt",
                    backbone_name="lightconv",
                    episodes=4,
                    k_shot=2,
                    q_query=2,
                    use_pretrained=False,
                    seed=42,
                )

            self.assertEqual(seen_training_classes, {"0", "1", "3"})

    def test_missing_test_split_creates_stratified_mutually_exclusive_val_and_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=False, val_include_unknown=True)

            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=split_dir,
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )

            self.assertEqual(manifest["eval_source"], "val_partitioned")
            val_imgs = {r["image_path"] for r in manifest["rois"]["val"]}
            test_imgs = {r["image_path"] for r in manifest["rois"]["test"]}
            self.assertTrue(len(val_imgs) > 0)
            self.assertTrue(len(test_imgs) > 0)
            self.assertEqual(val_imgs & test_imgs, set())

            val_classes = {r["class_name"] for r in manifest["rois"]["val"]}
            test_classes = {r["class_name"] for r in manifest["rois"]["test"]}
            self.assertEqual(val_classes, {"0", "1", "2", "3", "4"})
            self.assertEqual(test_classes, {"0", "1", "2", "3", "4"})

    def test_cross_split_duplicate_image_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=True)

            # Copy an exact train image into test to simulate cross-split hash leakage
            src_img = ds_dir / "train" / "images" / "train_c0_0.jpg"
            dup_img = ds_dir / "test" / "images" / "test_c0_0.jpg"
            dup_img.write_bytes(src_img.read_bytes())

            with self.assertRaisesRegex(ValueError, "hash leakage"):
                build_research_split(
                    dataset_root=ds_dir,
                    output_dir=split_dir,
                    base_classes=["0", "1", "3"],
                    novel_classes=["4"],
                    unknown_classes=["2"],
                    seed=42,
                )

    def test_manifest_eval_hashes_detect_support_image_duplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=True)
            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=split_dir,
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            eval_hashes = set(manifest["eval_image_hashes"])
            test_hash = compute_file_sha256(ds_dir / "test" / "images" / "test_c4_0.jpg")
            train_hash = compute_bytes_sha256((ds_dir / "train" / "images" / "train_c4_0.jpg").read_bytes())
            self.assertIn(test_hash, eval_hashes)
            self.assertNotIn(train_hash, eval_hashes)


class SyntheticCalibrationIsolationTests(unittest.TestCase):
    """Synthetic unit tests verifying that test data is never used for threshold calibration."""

    def test_calibration_must_reject_when_validation_lacks_unknown_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=False)

            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=split_dir,
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            ckpt = root / "meta.pt"
            train_episodic_meta_model(
                manifest_path=Path(manifest["manifest_path"]),
                checkpoint_path=ckpt,
                backbone_name="lightconv",
                episodes=4,
                k_shot=2,
                q_query=2,
                use_pretrained=False,
                seed=42,
            )

            with self.assertRaises(ValueError):
                calibrate_and_evaluate_open_set(
                    checkpoint_path=ckpt,
                    manifest_path=Path(manifest["manifest_path"]),
                    threshold=None,
                    save_calibration=False,
                    calibration_method="youden_j",
                )

            known_only_res = calibrate_and_evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=Path(manifest["manifest_path"]),
                threshold=None,
                save_calibration=False,
                calibration_method="known_tpr_95",
            )
            self.assertEqual(known_only_res["calibration_method"], "known_tpr_95")
            self.assertFalse(known_only_res["uses_unknown_samples"])
            self.assertEqual(known_only_res["val_unknown_count"], 0)
            self.assertIsNotNone(known_only_res["fpr_at_95_tpr"])

    def test_calibrated_threshold_is_invariant_to_test_set_perturbation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=True)

            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=split_dir,
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            ckpt = root / "meta.pt"
            train_episodic_meta_model(
                manifest_path=Path(manifest["manifest_path"]),
                checkpoint_path=ckpt,
                backbone_name="lightconv",
                episodes=5,
                k_shot=2,
                q_query=2,
                use_pretrained=False,
                seed=42,
            )

            res_clean = calibrate_and_evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=Path(manifest["manifest_path"]),
                threshold=None,
                domain_name="source_clean",
                save_calibration=False,
            )
            res_shifted = calibrate_and_evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=Path(manifest["manifest_path"]),
                threshold=None,
                domain_name="high_clutter_contrast",
                save_calibration=False,
            )
            self.assertEqual(res_clean["threshold"], res_shifted["threshold"])

    def test_frozen_threshold_reused_across_domain_shifts_and_external_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_ds = root / "src_ds"
            ext_ds = root / "ext_ds"
            _make_synthetic_dataset(src_ds, include_test=True, val_include_unknown=True, color_shift=0)
            _make_synthetic_dataset(ext_ds, include_test=True, val_include_unknown=True, color_shift=40)

            manifest = build_research_split(
                dataset_root=src_ds,
                output_dir=root / "src_split",
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            ckpt = root / "meta.pt"
            train_episodic_meta_model(
                manifest_path=Path(manifest["manifest_path"]),
                checkpoint_path=ckpt,
                backbone_name="lightconv",
                episodes=6,
                k_shot=2,
                q_query=2,
                use_pretrained=False,
                seed=42,
            )

            res = run_research_experiment(
                experiment_id=10,
                experiment_type="Cross-dataset generalization",
                dataset_path=src_ds,
                model_name=None,
                configuration={
                    "split_name": "audit_cross_src",
                    "backbone": "lightconv",
                    "episodes": 6,
                    "shots": 5,
                    "use_pretrained": False,
                    "meta_checkpoint": str(ckpt),
                },
                external_dataset_path=ext_ds,
            )
            frozen_thr = res["frozen_threshold"]
            self.assertEqual(res["calibration_split"], "val")
            self.assertEqual(len(res["domain_results"]), 5)
            for dom_entry in res["domain_results"]:
                self.assertEqual(dom_entry["threshold"], frozen_thr)

            # Verify evaluate_open_set never mutates checkpoint's calibrated_threshold
            adapted_ckpt = Path(root / "src_split").parent.parent
            # Also verify standalone evaluate_open_set rejects uncalibrated checkpoint when threshold=None
            with self.assertRaisesRegex(ValueError, "not calibrated"):
                evaluate_open_set(
                    checkpoint_path=ckpt,
                    manifest_path=Path(manifest["manifest_path"]),
                    threshold=None,
                )
            cal = calibrate_open_set_threshold(
                checkpoint_path=ckpt,
                manifest_path=Path(manifest["manifest_path"]),
                save_calibration=True,
            )
            before_payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            eval_out = evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=Path(manifest["manifest_path"]),
                threshold=None,
            )
            after_payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(eval_out["threshold"], cal["threshold"])
            self.assertEqual(before_payload["calibrated_threshold"], after_payload["calibrated_threshold"])


class SyntheticBaselineAndInferenceTests(unittest.TestCase):
    """Synthetic tests for fair linear-head fine-tuning and consistent RoI crop margin."""

    def test_conventional_finetune_preserves_head_weights_and_uses_linear_head_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=True)
            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=root / "split",
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            conv_ckpt = root / "conv.pt"
            train_conventional_classifier(
                manifest_path=Path(manifest["manifest_path"]),
                checkpoint_path=conv_ckpt,
                backbone_name="lightconv",
                epochs=2,
                use_pretrained=False,
                seed=42,
            )
            adapted_conv = root / "conv_5shot.pt"
            res = adapt_few_shot_model(
                base_checkpoint=conv_ckpt,
                manifest_path=Path(manifest["manifest_path"]),
                novel_class="4",
                shots=5,
                adapted_checkpoint_path=adapted_conv,
                method="conventional_finetune",
                seed=42,
            )
            payload = torch.load(adapted_conv, map_location="cpu", weights_only=False)
            self.assertEqual(payload["model_kind"], "conventional_finetuned")
            self.assertEqual(payload["head_classes"], ["0", "1", "3", "4"])
            self.assertIn("weight", payload["head_state_dict"])
            self.assertEqual(payload["head_state_dict"]["weight"].shape[0], 4)
            self.assertIsNotNone(res["metrics"]["f1"])

    def test_crop_box_xyxy_applies_consistent_margin(self):
        img = Image.new("RGB", (200, 200), (10, 20, 30))
        crop = crop_box_xyxy(img, [50, 50, 150, 150], margin=ROI_CROP_MARGIN)
        # Box is 100x100; 15% margin on each side expands 100 -> 130
        self.assertEqual(crop.size, (130, 130))


class KnownOnlyCalibrationAndFPR95Tests(unittest.TestCase):
    """Tests for Phase 2 known-only calibration (known_tpr_95) and FPR@95TPR diagnostics."""

    def test_select_known_tpr_threshold_retention_ties_and_validation(self):
        # 20 distinct scores: 19/20 retained = exact 0.95 TPR at second-lowest score
        scores = [round(0.05 * i, 4) for i in range(1, 21)]  # 0.05 .. 1.00
        thr, retained = _select_known_tpr_threshold(list(reversed(scores)), target_tpr=0.95)
        self.assertEqual(thr, 0.1)
        self.assertEqual(retained, 0.95)

        # Tied scores at boundary: must stay deterministic and retain >= 95%
        tied_scores = [0.2, 0.4, 0.4, 0.4] + [0.8] * 16
        thr_tied, retained_tied = _select_known_tpr_threshold(tied_scores, target_tpr=0.95)
        self.assertEqual(thr_tied, 0.4)
        self.assertEqual(retained_tied, 0.95)

        # All scores identical
        thr_all, retained_all = _select_known_tpr_threshold([0.75] * 10, target_tpr=0.95)
        self.assertEqual(thr_all, 0.75)
        self.assertEqual(retained_all, 1.0)

        # Empty or invalid inputs rejected explicitly
        with self.assertRaises(ValueError):
            _select_known_tpr_threshold([], target_tpr=0.95)
        with self.assertRaises(ValueError):
            _select_known_tpr_threshold([0.5, float("nan")], target_tpr=0.95)
        with self.assertRaises(ValueError):
            _select_known_tpr_threshold([0.5, 0.6], target_tpr=0.0)
        with self.assertRaises(ValueError):
            _select_known_tpr_threshold([0.5, 0.6], target_tpr=1.2)

    def test_compute_fpr_at_tpr_synthetic_scores_ties_and_edge_cases(self):
        # Perfect separation -> FPR@95TPR = 0.0
        self.assertEqual(_compute_fpr_at_tpr([0.8, 0.9, 0.95], [0.1, 0.2, 0.3]), 0.0)

        # 20 known scores (0.05..1.00): 95% TPR reached at 0.10; 2 of 10 unknowns >= 0.10 -> FPR=0.2
        known = [round(0.05 * i, 2) for i in range(1, 21)]
        unknown = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.15, 0.50]
        self.assertEqual(_compute_fpr_at_tpr(known, unknown, target_tpr=0.95), 0.2)

        # Tied scores between known & unknown: conservative tie-grouped ROC point
        known_ties = [0.9] * 18 + [0.5] * 2
        unknown_ties = [0.5] * 3 + [0.1] * 7
        self.assertEqual(_compute_fpr_at_tpr(known_ties, unknown_ties, target_tpr=0.95), 0.3)

        # Complete score tie across known & unknown -> FPR@95TPR = 1.0
        self.assertEqual(_compute_fpr_at_tpr([0.5] * 5, [0.5] * 5, target_tpr=0.95), 1.0)

        # Empty edge cases -> None; invalid score/target -> ValueError
        self.assertIsNone(_compute_fpr_at_tpr([], [0.5]))
        self.assertIsNone(_compute_fpr_at_tpr([0.5], []))
        with self.assertRaises(ValueError):
            _compute_fpr_at_tpr([float("inf")], [0.2])
        with self.assertRaises(ValueError):
            _compute_fpr_at_tpr([0.8], [0.2], target_tpr=1.5)

    def test_known_tpr_95_calibration_freezes_threshold_ignores_unknowns_and_computes_fpr95(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_with_val_unk = root / "ds_with_unk"
            ds_no_val_unk = root / "ds_no_unk"
            _make_synthetic_dataset(ds_with_val_unk, include_test=True, val_include_unknown=True)
            _make_synthetic_dataset(ds_no_val_unk, include_test=True, val_include_unknown=False)

            m_with = build_research_split(
                dataset_root=ds_with_val_unk,
                output_dir=root / "split_with",
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            m_no = build_research_split(
                dataset_root=ds_no_val_unk,
                output_dir=root / "split_no",
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )

            # Alter test unknown image content in a copy of m_no to verify test unknowns never alter calibration
            ckpt = root / "meta.pt"
            train_episodic_meta_model(
                manifest_path=Path(m_no["manifest_path"]),
                checkpoint_path=ckpt,
                backbone_name="lightconv",
                episodes=6,
                k_shot=2,
                q_query=2,
                use_pretrained=False,
                seed=42,
            )

            cal_no_unk = calibrate_open_set_threshold(
                checkpoint_path=ckpt,
                manifest_path=Path(m_no["manifest_path"]),
                save_calibration=True,
                calibration_method="known_tpr_95",
            )
            cal_with_unk = calibrate_open_set_threshold(
                checkpoint_path=ckpt,
                manifest_path=Path(m_with["manifest_path"]),
                save_calibration=False,
                calibration_method="known_tpr_95",
            )
            self.assertEqual(cal_no_unk["threshold"], cal_with_unk["threshold"])
            self.assertEqual(cal_no_unk["calibration_method"], "known_tpr_95")
            self.assertFalse(cal_no_unk["uses_unknown_samples"])
            self.assertEqual(cal_no_unk["val_unknown_count"], 0)
            self.assertGreaterEqual(cal_no_unk["val_known_tpr"], 0.95)

            # Unsupported calibration_method raises explicitly without silent fallback
            with self.assertRaisesRegex(ValueError, "Unsupported calibration_method"):
                calibrate_open_set_threshold(
                    checkpoint_path=ckpt,
                    manifest_path=Path(m_no["manifest_path"]),
                    calibration_method="invalid_mode",
                )

            # Check checkpoint metadata & frozen evaluation reuse
            saved = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(saved["calibrated_threshold"], cal_no_unk["threshold"])
            self.assertEqual(saved["calibration_info"]["calibration_method"], "known_tpr_95")
            self.assertFalse(saved["calibration_info"]["uses_unknown_samples"])

            eval_res = evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=Path(m_no["manifest_path"]),
                threshold=None,
            )
            self.assertEqual(eval_res["threshold"], cal_no_unk["threshold"])
            self.assertEqual(eval_res["calibration_method"], "known_tpr_95")
            self.assertIsNotNone(eval_res["auroc"])
            self.assertIsNotNone(eval_res["oscr"])
            self.assertIsNotNone(eval_res["fpr_at_95_tpr"])
            self.assertGreaterEqual(eval_res["fpr_at_95_tpr"], 0.0)
            self.assertLessEqual(eval_res["fpr_at_95_tpr"], 1.0)

            # Corrupt test unknowns on disk and confirm recalibration produces the exact same threshold
            for test_img in (ds_no_val_unk / "test" / "images").glob("test_c2_*.jpg"):
                Image.new("RGB", (96, 96), (0, 255, 255)).save(test_img)
            cal_after_test_edit = calibrate_open_set_threshold(
                checkpoint_path=ckpt,
                manifest_path=Path(m_no["manifest_path"]),
                save_calibration=False,
                calibration_method="known_tpr_95",
            )
            self.assertEqual(cal_after_test_edit["threshold"], cal_no_unk["threshold"])

            # Legacy Youden's J still functions explicitly when val includes unknown samples
            youden_res = calibrate_and_evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=Path(m_with["manifest_path"]),
                save_calibration=False,
                calibration_method="youden_j",
            )
            self.assertEqual(youden_res["calibration_method"], "youden_j")
            self.assertTrue(youden_res["uses_unknown_samples"])
            self.assertGreater(youden_res["val_unknown_count"], 0)
            self.assertIsNotNone(youden_res["fpr_at_95_tpr"])


class PretrainedResNet18PrototypeBaselineTests(unittest.TestCase):
    """Tests for Phase 3 projector bypass, strict ImageNet loading, and pretrained prototype baseline."""

    @staticmethod
    def _mock_resnet18_factory(call_log: list[object]):
        import torchvision.models as tv_models

        real_resnet18 = tv_models.resnet18

        def _fake_resnet18(*, weights=None, **kwargs):
            call_log.append(weights)
            torch.manual_seed(1234)
            return real_resnet18(weights=None)

        return _fake_resnet18

    def test_encoder_projector_bypass_512d_normalized_and_strict_pretrained_failure(self):
        import torchvision.models as tv_models

        calls: list[object] = []
        with patch("app.services.meta_xray.models.resnet18", side_effect=self._mock_resnet18_factory(calls)):
            pre_enc = MetaXRayEncoder(
                backbone_name="resnet18",
                use_pretrained=True,
                use_projector=False,
                strict_pretrained=True,
            )
            proto_enc = MetaXRayEncoder(
                backbone_name="resnet18",
                use_pretrained=True,
                use_projector=True,
                strict_pretrained=True,
            )

        self.assertEqual(calls, [tv_models.ResNet18_Weights.DEFAULT, tv_models.ResNet18_Weights.DEFAULT])
        self.assertEqual(pre_enc.embedding_dim, 512)
        self.assertFalse(pre_enc.use_projector)
        self.assertTrue(isinstance(pre_enc.projector, torch.nn.Identity))
        self.assertTrue(pre_enc.use_pretrained)
        self.assertIsNotNone(pre_enc.pretrained_weights)

        self.assertEqual(proto_enc.embedding_dim, 128)
        self.assertTrue(proto_enc.use_projector)

        pre_enc.eval()
        proto_enc.eval()
        x = torch.randn(3, 3, 128, 128)
        with torch.no_grad():
            emb_512 = pre_enc(x)
            emb_128 = proto_enc(x)
        self.assertEqual(emb_512.shape, (3, 512))
        self.assertEqual(emb_128.shape, (3, 128))
        self.assertTrue(torch.allclose(emb_512.norm(dim=-1), torch.ones(3), atol=1e-5))
        self.assertTrue(torch.allclose(emb_128.norm(dim=-1), torch.ones(3), atol=1e-5))

        def _failing_resnet18(*, weights=None, **kwargs):
            if weights is not None:
                raise RuntimeError("Simulated offline weight download failure")
            raise AssertionError("strict_pretrained=True must not fall back to weights=None")

        with patch("app.services.meta_xray.models.resnet18", side_effect=_failing_resnet18):
            with self.assertRaisesRegex(RuntimeError, "strict_pretrained=True"):
                MetaXRayEncoder(
                    backbone_name="resnet18",
                    use_pretrained=True,
                    use_projector=False,
                    strict_pretrained=True,
                )

    def test_pretrained_prototype_construction_1_5_10_shots_and_baseline_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            split_dir = root / "split"
            _make_synthetic_dataset(ds_dir, include_test=True, val_include_unknown=True)

            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=split_dir,
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            manifest_path = Path(manifest["manifest_path"])

            calls: list[object] = []
            with patch("app.services.meta_xray.models.resnet18", side_effect=self._mock_resnet18_factory(calls)):
                pre_ckpt = root / "pretrained_base.pt"
                built = build_pretrained_prototype_baseline(
                    manifest_path=manifest_path,
                    checkpoint_path=pre_ckpt,
                    backbone_name="resnet18",
                    use_pretrained=True,
                    strict_pretrained=True,
                    seed=42,
                )
                self.assertEqual(built["method"], "pretrained_resnet18_prototype")
                self.assertEqual(built["embedding_dim"], 512)
                self.assertTrue(built["use_pretrained"])
                self.assertFalse(built["use_projector"])
                self.assertEqual(len(calls), 1)

            saved = torch.load(pre_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(saved["model_kind"], "pretrained_resnet18_prototype")
            self.assertEqual(set(saved["prototypes"].keys()), {"0", "1", "3"})
            for vec in saved["prototypes"].values():
                self.assertEqual(tuple(vec.shape), (512,))
                self.assertAlmostEqual(float(vec.norm().item()), 1.0, places=5)

            # Novel-class prototype insertion across 1/5/10 shots without modifying encoder weights
            for shots in (1, 5, 10):
                adapted_ckpt = root / f"pre_{shots}shot.pt"
                fs_res = adapt_few_shot_model(
                    base_checkpoint=pre_ckpt,
                    manifest_path=manifest_path,
                    novel_class="4",
                    shots=shots,
                    adapted_checkpoint_path=adapted_ckpt,
                    method="pretrained_resnet18_prototype",
                    seed=42,
                )
                self.assertEqual(fs_res["method"], "pretrained_resnet18_prototype")
                self.assertEqual(fs_res["support_count"], min(shots, len(manifest["support_pools"][str(shots)]["4"])))
                self.assertIsNotNone(fs_res["metrics"]["f1"])

                model_loaded, adapted_payload, _ = load_meta_checkpoint(adapted_ckpt)
                self.assertFalse(model_loaded.use_projector)
                self.assertEqual(set(adapted_payload["prototypes"].keys()), {"0", "1", "3", "4"})
                self.assertEqual(tuple(adapted_payload["prototypes"]["4"].shape), (512,))
                for k, v in saved["state_dict"].items():
                    self.assertTrue(torch.equal(v, adapted_payload["state_dict"][k]))

            # Full Baseline comparison experiment including pretrained_resnet18_prototype
            meta_ckpt = root / "meta.pt"
            train_episodic_meta_model(
                manifest_path=manifest_path,
                checkpoint_path=meta_ckpt,
                backbone_name="lightconv",
                episodes=6,
                k_shot=2,
                q_query=2,
                use_pretrained=False,
                seed=42,
            )

            comp_calls: list[object] = []
            repo_root = Path(__file__).resolve().parents[2]
            phase3_split_name = f"phase3_comp_{root.name}"
            try:
                with patch("app.services.meta_xray.models.resnet18", side_effect=self._mock_resnet18_factory(comp_calls)):
                    comp_res = run_research_experiment(
                        experiment_id=99,
                        experiment_type="Baseline comparison",
                        dataset_path=ds_dir,
                        model_name=None,
                        configuration={
                            "split_name": phase3_split_name,
                            "backbone": "lightconv",
                            "episodes": 6,
                            "conv_epochs": 2,
                            "shots": 5,
                            "use_pretrained": False,
                            "include_pretrained_baseline": True,
                            "strict_pretrained": True,
                            "meta_checkpoint": str(meta_ckpt),
                        },
                    )
            finally:
                import shutil
                shutil.rmtree(repo_root / "runs" / "splits" / phase3_split_name, ignore_errors=True)
                shutil.rmtree(repo_root / "runs" / "meta_xray" / phase3_split_name, ignore_errors=True)

            self.assertEqual(len(comp_res["baselines"]), 5)
            methods = [b.get("method") for b in comp_res["baselines"]]
            self.assertIn("pretrained_resnet18_prototype", methods)
            pre_entry = next(b for b in comp_res["baselines"] if b.get("method") == "pretrained_resnet18_prototype")
            self.assertEqual(pre_entry["calibration_method"], "known_tpr_95")
            self.assertIsNotNone(pre_entry["auroc"])
            self.assertIsNotNone(pre_entry["fpr_at_95_tpr"])
            self.assertIsNotNone(pre_entry["oscr"])
            self.assertTrue(comp_res["comparison_protocol"]["pretrained_baseline_included"])
            self.assertEqual(comp_res["comparison_protocol"]["pretrained_method"], "pretrained_resnet18_prototype")
            for row in comp_res["shot_comparison"]:
                self.assertIn("pretrained_resnet18_f1", row)
                self.assertIn("pretrained_resnet18_novel_acc", row)


if __name__ == "__main__":
    unittest.main()
