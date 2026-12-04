import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torchvision.models as tv_models
from PIL import Image, ImageDraw

from app.services.experiments import (
    _aggregate_multi_seed_results,
    run_multi_seed_evaluation,
    run_research_experiment,
)
from app.services.meta_xray import (
    adapt_few_shot_model,
    compute_base_accuracy_on_records,
)
from app.services.splits import (
    build_fixed_query_set,
    build_research_split,
    generate_class_role_assignments,
    sample_few_shot_support_draw,
)


def _make_five_class_synthetic_dataset(root: Path) -> None:
    colors = [
        (220, 60, 60),    # class 0
        (60, 180, 90),    # class 1
        (70, 110, 230),   # class 2
        (220, 175, 45),   # class 3
        (170, 70, 210),   # class 4
    ]
    for sp_idx, (sp, n_per_cls) in enumerate((("train", 12), ("val", 3), ("test", 3))):
        (root / sp / "images").mkdir(parents=True, exist_ok=True)
        (root / sp / "labels").mkdir(parents=True, exist_ok=True)
        for cid, color in enumerate(colors):
            for idx in range(n_per_cls):
                bg = (230 + (sp_idx * 4) + (idx % 3), 232 - (idx % 5), 228)
                img = Image.new("RGB", (96, 96), bg)
                draw = ImageDraw.Draw(img)
                dx = (idx % 4) - 1
                dy = sp_idx
                if cid % 2 == 0:
                    draw.rectangle([22 + dx, 22 + dy, 70 + dx, 70 + dy], fill=color)
                else:
                    draw.ellipse([22 + dx, 22 + dy, 70 + dx, 70 + dy], fill=color)
                stem = f"{sp}_c{cid}_{idx:02d}"
                img.save(root / sp / "images" / f"{stem}.jpg", format="JPEG", quality=92)
                (root / sp / "labels" / f"{stem}.txt").write_text(
                    f"{cid} 0.5 0.5 0.5 0.5\n", encoding="utf-8"
                )
    (root / "data.yaml").write_text(
        "train: train/images\nval: val/images\ntest: test/images\nnc: 5\nnames: ['0', '1', '2', '3', '4']\n",
        encoding="utf-8",
    )


_REAL_RESNET18 = tv_models.resnet18


def _mock_resnet18_no_download(*, weights=None, **kwargs):
    torch.manual_seed(2026)
    return _REAL_RESNET18(weights=None)


class MultiSeedEvaluationTests(unittest.TestCase):
    """Phase 4 unit tests: 20 role assignments, multi-draw sampling, fairness, calibration, and aggregation."""

    def test_generate_exactly_20_disjoint_role_assignments(self):
        classes = ["0", "1", "2", "3", "4"]
        assignments = generate_class_role_assignments(classes)
        self.assertEqual(len(assignments), 20)

        ids = [a["assignment_id"] for a in assignments]
        self.assertEqual(len(set(ids)), 20)
        # Reproducible across calls
        self.assertEqual(assignments, generate_class_role_assignments(classes))

        seen_pairs = set()
        for a in assignments:
            b, n, u = set(a["base_classes"]), set(a["novel_classes"]), set(a["unknown_classes"])
            self.assertEqual(len(a["base_classes"]), 3)
            self.assertEqual(len(a["novel_classes"]), 1)
            self.assertEqual(len(a["unknown_classes"]), 1)
            self.assertEqual(b & n, set())
            self.assertEqual(b & u, set())
            self.assertEqual(n & u, set())
            self.assertEqual(b | n | u, set(classes))
            seen_pairs.add((a["novel_class"], a["unknown_class"]))
        self.assertEqual(len(seen_pairs), 20)

        with self.assertRaises(ValueError):
            generate_class_role_assignments(["0", "1"])

    def test_support_draw_reproducibility_and_query_source_overlap_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            _make_five_class_synthetic_dataset(ds_dir)
            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=root / "split",
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            query_bundle = build_fixed_query_set(manifest, max_per_class=10)
            draw_a1 = sample_few_shot_support_draw(
                manifest=manifest,
                shots=5,
                support_seed=42,
                excluded_source_paths=query_bundle["excluded_source_paths"],
                excluded_source_hashes=query_bundle["excluded_source_hashes"],
                require_exact_shots=True,
            )
            draw_a2 = sample_few_shot_support_draw(
                manifest=manifest,
                shots=5,
                support_seed=42,
                excluded_source_paths=query_bundle["excluded_source_paths"],
                excluded_source_hashes=query_bundle["excluded_source_hashes"],
                require_exact_shots=True,
            )
            draw_b = sample_few_shot_support_draw(
                manifest=manifest,
                shots=5,
                support_seed=43,
                excluded_source_paths=query_bundle["excluded_source_paths"],
                excluded_source_hashes=query_bundle["excluded_source_hashes"],
                require_exact_shots=True,
            )
            self.assertEqual(draw_a1["support_image_ids"], draw_a2["support_image_ids"])
            self.assertNotEqual(
                [x["filename"] for x in draw_a1["support_image_ids"]],
                [x["filename"] for x in draw_b["support_image_ids"]],
            )

            # Force a support record sharing a query image path -> adapt_few_shot_model must reject
            pre_ckpt = root / "pre.pt"
            with patch("app.services.meta_xray.models.resnet18", side_effect=_mock_resnet18_no_download):
                from app.services.meta_xray import build_pretrained_prototype_baseline

                build_pretrained_prototype_baseline(
                    manifest_path=Path(manifest["manifest_path"]),
                    checkpoint_path=pre_ckpt,
                    backbone_name="resnet18",
                    use_pretrained=True,
                    strict_pretrained=True,
                )
                leaked_support = {
                    **draw_a1["support_by_class"],
                    "4": [query_bundle["known_records"][-1]],
                }
                with self.assertRaisesRegex(ValueError, "overlap"):
                    adapt_few_shot_model(
                        base_checkpoint=pre_ckpt,
                        manifest_path=Path(manifest["manifest_path"]),
                        novel_class="4",
                        shots=1,
                        adapted_checkpoint_path=root / "bad_adapt.pt",
                        method="pretrained_resnet18_prototype",
                        explicit_support_by_class=leaked_support,
                        explicit_query_records=query_bundle["known_records"],
                    )

    def test_multi_seed_protocol_five_draws_shared_sets_checkpoints_retention_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            runs_dir = root / "runs"
            _make_five_class_synthetic_dataset(ds_dir)

            # Reject < 5 support draws
            with self.assertRaisesRegex(ValueError, "at least 5 support-set draws"):
                run_multi_seed_evaluation(
                    dataset_path=ds_dir,
                    configuration={
                        "assignment_ids": ["r01_n0_u1"],
                        "shots_list": [1],
                        "support_seeds": [42, 43, 44, 45],
                        "runs_root": str(runs_dir),
                    },
                )

            with patch("app.services.meta_xray.models.resnet18", side_effect=_mock_resnet18_no_download):
                result = run_research_experiment(
                    experiment_id=201,
                    experiment_type="Multi-seed evaluation",
                    dataset_path=ds_dir,
                    model_name=None,
                    configuration={
                        "split_name": "p4_test",
                        "runs_root": str(runs_dir),
                        "assignment_ids": ["r01_n0_u1", "r02_n0_u2"],
                        "shots_list": [1, 5, 10],
                        "support_seeds": [42, 43, 44, 45, 46],
                        "backbone": "lightconv",
                        "use_pretrained": False,
                        "episodes": 4,
                        "conv_epochs": 1,
                        "max_per_class": 12,
                        "max_query_per_class": 3,
                        "require_exact_shots": True,
                    },
                )

            # 2 assignments * 3 shots * 5 draws * 3 methods = 90 runs
            self.assertEqual(result["total_possible_role_assignments"], 20)
            self.assertEqual(result["evaluated_role_assignments"], 2)
            self.assertEqual(result["total_runs"], 90)
            self.assertEqual(result["metric_scale"], "proportion_0_to_1")

            indiv = result["individual_results"]
            self.assertEqual(len(indiv), 90)

            # Check shared query set per assignment, shared support set per (assignment, shots, seed),
            # independent draw checkpoints, retention math, and known-only calibration
            seen_checkpoints = set()
            by_draw_key: dict[tuple[str, int, int], list[dict]] = {}
            by_role_query_ids: dict[str, set[str]] = {}
            for row in indiv:
                self.assertEqual(row["calibration_method"], "known_tpr_95")
                self.assertEqual(row["calibration_split"], "val")
                self.assertFalse(row["calibration_metadata"]["uses_unknown_samples"])
                self.assertEqual(row["calibration_metadata"]["val_unknown_count"], 0)
                self.assertIn("training_configuration", row)

                m = row["metrics"]
                self.assertIsNotNone(m["pre_adaptation_base_accuracy"])
                self.assertIsNotNone(m["post_adaptation_base_accuracy"])
                self.assertIsNotNone(m["retention_drop"])
                self.assertAlmostEqual(
                    m["retention_drop"],
                    round(m["pre_adaptation_base_accuracy"] - m["post_adaptation_base_accuracy"], 4),
                    places=4,
                )
                for req_k in (
                    "novel_accuracy",
                    "novel_f1",
                    "auroc",
                    "fpr_at_95_tpr",
                    "oscr",
                    "unknown_detection_rate",
                    "unknown_false_accept_rate",
                ):
                    self.assertIsNotNone(m[req_k])

                ckpt_path = row["adapted_checkpoint"]
                self.assertTrue(Path(ckpt_path).is_file())
                self.assertNotIn(ckpt_path, seen_checkpoints)
                seen_checkpoints.add(ckpt_path)

                by_role_query_ids.setdefault(row["role_assignment_id"], set()).add(row["query_set_id"])
                by_draw_key.setdefault(
                    (row["role_assignment_id"], row["shots"], row["support_seed"]),
                    [],
                ).append(row)

            # Identical query set across all methods and all 5 draws within a role assignment
            for rid, qids in by_role_query_ids.items():
                self.assertEqual(len(qids), 1, f"Expected single fixed query_set_id for {rid}")

            # Identical support set across all 3 methods for every (assignment, shot, support_seed)
            for key, group in by_draw_key.items():
                self.assertEqual(len(group), 3)
                sup0 = group[0]["support_image_ids"]
                self.assertEqual(group[1]["support_image_ids"], sup0)
                self.assertEqual(group[2]["support_image_ids"], sup0)

            # Aggregations present for all 4 requested groupings
            agg = result["aggregations"]
            self.assertEqual(set(agg["by_method"].keys()), {
                "pretrained_resnet18_prototype",
                "meta_prototype",
                "conventional_finetune",
            })
            self.assertEqual(set(agg["by_shot"].keys()), {"1", "5", "10"})
            self.assertEqual(set(agg["by_role_assignment"].keys()), {"r01_n0_u1", "r02_n0_u2"})
            self.assertEqual(len(agg["by_method_and_shot"]), 9)
            self.assertEqual(len(agg["by_role_assignment_method_shot"]), 18)

    def test_aggregation_computes_within_assignment_draw_std_not_naive_pooled_std(self):
        # Construct 2 assignments x 5 draws with zero within-assignment variance (std=0)
        # but different assignment means (0.40 vs 0.80).
        # If mis-aggregated as 10 independent runs, std would be ~0.2108;
        # proper within-assignment draw_std MUST be 0.0!
        synthetic_runs = []
        for role_id, val in (("r01_n0_u1", 0.40), ("r02_n0_u2", 0.80)):
            for seed in (42, 43, 44, 45, 46):
                synthetic_runs.append({
                    "role_assignment_id": role_id,
                    "base_classes": ["2", "3", "4"],
                    "novel_class": "0",
                    "unknown_class": role_id[-1],
                    "method": "meta_prototype",
                    "shots": 5,
                    "support_seed": seed,
                    "threshold": 0.5,
                    "metrics": {
                        "pre_adaptation_base_accuracy": 0.9,
                        "post_adaptation_base_accuracy": 0.85,
                        "retention_drop": 0.05,
                        "novel_accuracy": val,
                        "novel_f1": val,
                        "auroc": 0.8,
                        "fpr_at_95_tpr": 0.1,
                        "oscr": 0.7,
                        "unknown_detection_rate": 0.9,
                        "unknown_false_accept_rate": 0.1,
                        "closed_set_accuracy": val,
                        "accuracy": val,
                        "precision": val,
                        "recall": val,
                        "f1": val,
                        "false_positive_rate": 0.05,
                    },
                })
        # Also verify non-zero within-assignment std calculation matches sample std (ddof=1)
        for idx, offset in enumerate((-0.02, -0.01, 0.0, 0.01, 0.02)):
            synthetic_runs[idx]["metrics"]["auroc"] = 0.8 + offset

        agg = _aggregate_multi_seed_results(synthetic_runs)
        ms = agg["by_method_and_shot"]["meta_prototype__5shot"]["metrics"]
        self.assertEqual(ms["novel_accuracy"]["mean"], 0.6)
        self.assertEqual(ms["novel_accuracy"]["draw_std"], 0.0)
        self.assertEqual(ms["novel_accuracy"]["min_assignment_mean"], 0.4)
        self.assertEqual(ms["novel_accuracy"]["max_assignment_mean"], 0.8)

        expected_cell0_auroc_std = math.sqrt((2 * (0.02 ** 2) + 2 * (0.01 ** 2)) / 4)
        cell0 = next(c for c in agg["by_role_assignment_method_shot"] if c["role_assignment_id"] == "r01_n0_u1")
        self.assertAlmostEqual(cell0["metrics"]["auroc"]["std"], round(expected_cell0_auroc_std, 4), places=4)
        # Across 2 assignments (cell0 draw_std=0.0158, cell1 draw_std=0.0) -> mean draw_std = 0.0079
        self.assertAlmostEqual(ms["auroc"]["draw_std"], round(expected_cell0_auroc_std / 2.0, 4), places=4)


if __name__ == "__main__":
    unittest.main()
