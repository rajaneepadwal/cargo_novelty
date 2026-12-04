import json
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
    _extract_numeric_metric,
    _safe_mean_or_none,
    run_multi_seed_evaluation,
)
from app.services.meta_xray import (
    _atomic_torch_save,
    adapt_few_shot_model,
    build_pretrained_prototype_baseline,
    get_execution_environment_info,
    load_meta_checkpoint,
    resolve_training_device,
    train_conventional_classifier,
    train_episodic_meta_model,
)
from app.services.splits import build_research_split, generate_class_role_assignments

_REAL_RESNET18 = tv_models.resnet18


def _mock_resnet18_offline(*, weights=None, **kwargs):
    torch.manual_seed(777)
    return _REAL_RESNET18(weights=None)


def _make_five_class_yolo(root: Path) -> None:
    colors = [
        (215, 55, 55),
        (55, 185, 85),
        (65, 105, 225),
        (215, 175, 45),
        (170, 65, 205),
    ]
    for sp_idx, (sp, n_per_cls) in enumerate((("train", 10), ("val", 2), ("test", 2))):
        (root / sp / "images").mkdir(parents=True, exist_ok=True)
        (root / sp / "labels").mkdir(parents=True, exist_ok=True)
        for cid, color in enumerate(colors):
            for idx in range(n_per_cls):
                bg = (232 + (sp_idx * 3) + (idx % 3), 230, 226)
                img = Image.new("RGB", (64, 64), bg)
                draw = ImageDraw.Draw(img)
                dx = idx % 3
                if cid % 2 == 0:
                    draw.rectangle([16 + dx, 16, 48 + dx, 48], fill=color)
                else:
                    draw.ellipse([16 + dx, 16, 48 + dx, 48], fill=color)
                stem = f"{sp}_c{cid}_{idx:02d}"
                img.save(root / sp / "images" / f"{stem}.jpg", format="JPEG", quality=90)
                (root / sp / "labels" / f"{stem}.txt").write_text(
                    f"{cid} 0.5 0.5 0.5 0.5\n", encoding="utf-8"
                )
    (root / "data.yaml").write_text(
        "train: train/images\nval: val/images\ntest: test/images\nnc: 5\nnames: ['0', '1', '2', '3', '4']\n",
        encoding="utf-8",
    )


class Phase5IntegrationTests(unittest.TestCase):
    """Phase 5 validation: checkpoint integrity, atomic recovery, JSON consistency, and Colab readiness."""

    def test_checkpoint_roundtrip_all_three_models_and_atomic_save_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            _make_five_class_yolo(ds_dir)
            manifest = build_research_split(
                dataset_root=ds_dir,
                output_dir=root / "split",
                base_classes=["0", "1", "3"],
                novel_classes=["4"],
                unknown_classes=["2"],
                seed=42,
            )
            m_path = Path(manifest["manifest_path"])

            # 1. Pretrained ResNet18 Prototype (512-D, no projector)
            pre_ckpt = root / "pre_base.pt"
            with patch("app.services.meta_xray.models.resnet18", side_effect=_mock_resnet18_offline):
                build_pretrained_prototype_baseline(
                    manifest_path=m_path,
                    checkpoint_path=pre_ckpt,
                    backbone_name="resnet18",
                    use_pretrained=True,
                    strict_pretrained=True,
                )
            m_pre, p_pre, _ = load_meta_checkpoint(pre_ckpt)
            self.assertFalse(m_pre.use_projector)
            self.assertEqual(m_pre.embedding_dim, 512)
            self.assertTrue(m_pre.use_pretrained)
            self.assertEqual(p_pre["model_kind"], "pretrained_resnet18_prototype")

            # 2. Episodic ProtoNet (128-D, projector)
            meta_ckpt = root / "meta_base.pt"
            train_episodic_meta_model(
                manifest_path=m_path,
                checkpoint_path=meta_ckpt,
                backbone_name="lightconv",
                episodes=3,
                k_shot=2,
                q_query=2,
                use_pretrained=False,
                seed=42,
            )
            m_meta, p_meta, _ = load_meta_checkpoint(meta_ckpt)
            self.assertTrue(m_meta.use_projector)
            self.assertEqual(m_meta.embedding_dim, 128)
            self.assertEqual(p_meta["model_kind"], "meta_xray_episodic")

            # 3. Conventional Fine-Tuning (128-D, projector + linear head)
            conv_ckpt = root / "conv_base.pt"
            train_conventional_classifier(
                manifest_path=m_path,
                checkpoint_path=conv_ckpt,
                backbone_name="lightconv",
                epochs=1,
                use_pretrained=False,
                seed=42,
            )
            conv_adapted = root / "conv_adapted.pt"
            adapt_few_shot_model(
                base_checkpoint=conv_ckpt,
                manifest_path=m_path,
                novel_class="4",
                shots=5,
                adapted_checkpoint_path=conv_adapted,
                method="conventional_finetune",
                seed=42,
            )
            m_conv, p_conv, _ = load_meta_checkpoint(conv_adapted)
            self.assertTrue(m_conv.use_projector)
            self.assertEqual(m_conv.embedding_dim, 128)
            self.assertEqual(p_conv["model_kind"], "conventional_finetuned")
            self.assertIn("head_state_dict", p_conv)
            self.assertEqual(p_conv["head_classes"], ["0", "1", "3", "4"])

            # Atomic save protection: failed write must NOT overwrite existing valid checkpoint
            before_bytes = pre_ckpt.read_bytes()
            with patch("app.services.meta_xray.torch.save", side_effect=RuntimeError("Simulated disk error")):
                with self.assertRaisesRegex(RuntimeError, "Simulated disk error"):
                    _atomic_torch_save({"corrupt": True}, pre_ckpt)
            self.assertEqual(pre_ckpt.read_bytes(), before_bytes)
            m_still_ok, _, _ = load_meta_checkpoint(pre_ckpt)
            self.assertEqual(m_still_ok.embedding_dim, 512)

            # Corrupt checkpoint rejected cleanly on load
            bad_ckpt = root / "bad.pt"
            bad_ckpt.write_bytes(b"not a valid torch file")
            with self.assertRaises(ValueError):
                load_meta_checkpoint(bad_ckpt)

    def test_interrupted_experiment_recovery_dedup_partial_guard_json_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            runs_dir_a = root / "runs_a"
            results_dir_a = root / "out_a"
            _make_five_class_yolo(ds_dir)

            base_cfg = {
                "split_name": "p5_recov",
                "runs_root": str(runs_dir_a),
                "results_dir": str(results_dir_a),
                "assignment_ids": ["r01_n0_u1", "r02_n0_u2"],
                "shots_list": [1, 5],
                "support_seeds": [42, 43, 44, 45, 46],
                "methods": ["pretrained_resnet18_prototype", "meta_prototype", "conventional_finetune"],
                "backbone": "lightconv",
                "use_pretrained": False,
                "episodes": 3,
                "conv_epochs": 1,
                "max_per_class": 10,
                "max_query_per_class": 2,
                "device": "cpu",
                "seed": 42,
            }

            # Simulate interruption after some runs are persisted to multi_seed_checkpoint.json
            import app.services.experiments as exp_mod

            orig_eval_os = exp_mod.evaluate_open_set
            call_counter = {"n": 0}

            def _interrupt_after_eight(*args, **kwargs):
                call_counter["n"] += 1
                if call_counter["n"] > 8:
                    raise RuntimeError("Simulated Colab disconnect")
                return orig_eval_os(*args, **kwargs)

            with (
                patch("app.services.meta_xray.models.resnet18", side_effect=_mock_resnet18_offline),
                patch("app.services.experiments.evaluate_open_set", side_effect=_interrupt_after_eight),
            ):
                with self.assertRaisesRegex(RuntimeError, "Simulated Colab disconnect"):
                    run_multi_seed_evaluation(ds_dir, base_cfg)

            ckpt_file = results_dir_a / "multi_seed_checkpoint.json"
            self.assertTrue(ckpt_file.is_file())
            partial_state = json.loads(ckpt_file.read_text(encoding="utf-8"))
            self.assertGreater(partial_state["total_completed_runs"], 0)
            self.assertLess(partial_state["total_completed_runs"], 60)

            # Inject BOTH a partial/invalid entry AND a duplicate valid entry to ensure
            # partial entries are never trusted and retries do not duplicate results
            valid_first = dict(partial_state["individual_results"][0])
            corrupt_entry = {
                "completed": False,
                "role_assignment_id": "r02_n0_u2",
                "method": "meta_prototype",
                "shots": 1,
                "support_seed": 42,
                "query_set_id": "partial",
                "calibration_method": "known_tpr_95",
                "threshold": None,
                "metrics": {"novel_accuracy": float("nan")},
                "adapted_checkpoint": str(results_dir_a / "missing.pt"),
            }
            partial_state["individual_results"].append(valid_first)
            partial_state["individual_results"].append(corrupt_entry)
            ckpt_file.write_text(json.dumps(partial_state), encoding="utf-8")

            # Resume interrupted run
            with patch("app.services.meta_xray.models.resnet18", side_effect=_mock_resnet18_offline):
                resumed = run_multi_seed_evaluation(ds_dir, base_cfg)

            # 2 assignments * 2 shots * 5 seeds * 3 methods = 60 exact unique runs
            self.assertEqual(resumed["total_runs"], 60)
            self.assertGreater(resumed["recovered_runs_count"], 0)
            self.assertEqual(
                resumed["recovered_runs_count"] + resumed["newly_executed_runs_count"],
                60,
            )
            self.assertEqual(resumed["completed_role_assignments"], ["r01_n0_u1", "r02_n0_u2"])

            keys = [
                (r["role_assignment_id"], r["method"], r["shots"], r["support_seed"])
                for r in resumed["individual_results"]
            ]
            self.assertEqual(len(set(keys)), 60)

            # Atomic summary JSON roundtrip & aggregation reconstruction consistency
            summary_file = Path(resumed["summary_file"])
            self.assertTrue(summary_file.is_file())
            loaded_summary = json.loads(summary_file.read_text(encoding="utf-8"))
            self.assertEqual(
                _aggregate_multi_seed_results(loaded_summary["individual_results"]),
                loaded_summary["aggregations"],
            )

            # Verify no .tmp files remain
            leftover_tmps = [p for p in results_dir_a.rglob("*.tmp.*")]
            self.assertEqual(leftover_tmps, [])

            # Reproducibility check in a separate fresh directory
            runs_dir_b = root / "runs_b"
            results_dir_b = root / "out_b"
            fresh_cfg = {**base_cfg, "runs_root": str(runs_dir_b), "results_dir": str(results_dir_b)}
            with patch("app.services.meta_xray.models.resnet18", side_effect=_mock_resnet18_offline):
                fresh = run_multi_seed_evaluation(ds_dir, fresh_cfg)

            self.assertEqual(fresh["role_query_sets"], resumed["role_query_sets"])
            for r1, r2 in zip(resumed["individual_results"], fresh["individual_results"]):
                self.assertEqual(r1["role_assignment_id"], r2["role_assignment_id"])
                self.assertEqual(r1["method"], r2["method"])
                self.assertEqual(r1["shots"], r2["shots"])
                self.assertEqual(r1["support_seed"], r2["support_seed"])
                self.assertEqual(r1["threshold"], r2["threshold"])
                self.assertEqual(r1["metrics"], r2["metrics"])

    def test_missing_metrics_non_finite_guards_and_colab_compatibility(self):
        # Missing metrics must stay None rather than silently converting to 0.0
        self.assertIsNone(_safe_mean_or_none([None, None]))
        self.assertEqual(_safe_mean_or_none([None, 0.5, None, 0.7]), 0.6)

        with self.assertRaisesRegex(ValueError, "Non-finite metric"):
            _extract_numeric_metric({"metrics": {"auroc": float("nan")}}, "auroc")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            _safe_mean_or_none([0.5, float("inf")])

        # Colab environment inspection & CPU fallback / explicit CUDA error
        env = get_execution_environment_info("cpu")
        self.assertEqual(env["device"], "cpu")
        self.assertIn("torch_version", env)
        if not torch.cuda.is_available():
            self.assertEqual(str(resolve_training_device(None)), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                resolve_training_device("cuda")

        # Missing dataset directory raises clear FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            run_multi_seed_evaluation(Path("nonexistent_colab_dataset_path"))

        # Verify 20-assignment coverage helper and requirements.txt Colab PyTorch compatibility
        assignments = generate_class_role_assignments(["0", "1", "2", "3", "4"])
        self.assertEqual(len(assignments), 20)
        req_text = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("torch>=2.1", req_text)
        self.assertIn("torchvision>=0.16", req_text)


if __name__ == "__main__":
    unittest.main()
