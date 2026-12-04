from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from .meta_xray import (
    adapt_few_shot_model,
    build_pretrained_prototype_baseline,
    calibrate_open_set_threshold,
    evaluate_open_set,
    evaluate_prototype_classifier,
    load_meta_checkpoint,
    train_conventional_classifier,
    train_episodic_meta_model,
)
from .splits import (
    DEFAULT_DOMAIN_VARIANTS,
    build_research_split,
    recommend_class_roles,
    resolve_exclusion_manifest_path,
)
from .training import training_data_yaml


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_split(
    dataset_root: Path,
    split_name: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    split_dir = _project_root() / "runs" / "splits" / split_name
    manifest_path = split_dir / "manifest.json"
    _, info = training_data_yaml(dataset_root)
    rec = recommend_class_roles(info["classes"])
    base_classes = config.get("base_classes") or rec["base_classes"]
    novel_classes = config.get("novel_classes") or rec["novel_classes"]
    unknown_classes = config.get("unknown_classes") or rec["unknown_classes"]
    seed = int(config.get("seed", 42))
    exclude_manifest_path = (
        Path(config["exclude_manifest_path"]) if config.get("exclude_manifest_path") else None
    )
    exclude_train_filenames = config.get("exclude_train_filenames")
    expected_excl = resolve_exclusion_manifest_path(dataset_root, exclude_manifest_path)
    expected_excl_str = str(expected_excl) if expected_excl else None

    if manifest_path.is_file() and not config.get("rebuild_split"):
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            Path(existing["dataset_root"]).resolve() == dataset_root.resolve()
            and existing["base_classes"] == base_classes
            and existing["novel_classes"] == novel_classes
            and existing["unknown_classes"] == unknown_classes
            and existing.get("exclusion_manifest") == expected_excl_str
            and not exclude_train_filenames
        ):
            existing["manifest_path"] = str(manifest_path.resolve())
            return existing

    return build_research_split(
        dataset_root=dataset_root,
        output_dir=split_dir,
        base_classes=base_classes,
        novel_classes=novel_classes,
        unknown_classes=unknown_classes,
        seed=seed,
        exclude_manifest_path=exclude_manifest_path,
        exclude_train_filenames=exclude_train_filenames,
    )


def _ensure_meta_checkpoint(
    manifest_path: Path,
    split_name: str,
    config: dict[str, Any],
) -> Path:
    explicit = config.get("meta_checkpoint")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    ckpt_dir = _project_root() / "runs" / "meta_xray" / split_name
    ckpt_path = ckpt_dir / "meta_episodic.pt"
    if ckpt_path.is_file() and not config.get("retrain"):
        return ckpt_path
    train_episodic_meta_model(
        manifest_path=manifest_path,
        checkpoint_path=ckpt_path,
        backbone_name=str(config.get("backbone", "resnet18")),
        episodes=int(config.get("episodes", 80)),
        k_shot=int(config.get("episode_k_shot", 5)),
        q_query=int(config.get("episode_q_query", 4)),
        learning_rate=float(config.get("learning_rate", 5e-4)),
        use_pretrained=bool(config.get("use_pretrained", True)),
        strict_pretrained=bool(config.get("strict_pretrained", True)),
        seed=int(config.get("seed", 42)),
        max_per_class=int(config.get("max_per_class", 250)),
    )
    return ckpt_path


def _ensure_conventional_checkpoint(
    manifest_path: Path,
    split_name: str,
    config: dict[str, Any],
) -> Path:
    ckpt_dir = _project_root() / "runs" / "meta_xray" / split_name
    ckpt_path = ckpt_dir / "conventional_base.pt"
    if ckpt_path.is_file() and not config.get("retrain"):
        return ckpt_path
    train_conventional_classifier(
        manifest_path=manifest_path,
        checkpoint_path=ckpt_path,
        backbone_name=str(config.get("backbone", "resnet18")),
        epochs=int(config.get("conv_epochs", 6)),
        learning_rate=float(config.get("learning_rate", 5e-4)),
        use_pretrained=bool(config.get("use_pretrained", True)),
        strict_pretrained=bool(config.get("strict_pretrained", True)),
        seed=int(config.get("seed", 42)),
        max_per_class=int(config.get("max_per_class", 250)),
    )
    return ckpt_path


def _ensure_pretrained_prototype_checkpoint(
    manifest_path: Path,
    split_name: str,
    config: dict[str, Any],
) -> Path:
    explicit = config.get("pretrained_prototype_checkpoint")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    ckpt_dir = _project_root() / "runs" / "meta_xray" / split_name
    ckpt_path = ckpt_dir / "pretrained_resnet18_prototype.pt"
    if ckpt_path.is_file() and not config.get("retrain"):
        return ckpt_path
    build_pretrained_prototype_baseline(
        manifest_path=manifest_path,
        checkpoint_path=ckpt_path,
        backbone_name="resnet18",
        use_pretrained=bool(config.get("pretrained_use_imagenet", True)),
        strict_pretrained=bool(config.get("strict_pretrained", True)),
        seed=int(config.get("seed", 42)),
        max_per_class=int(config.get("max_per_class", 250)),
    )
    return ckpt_path


def _evaluate_yolo_detection(
    base_yolo_yaml: Path,
    yolo_checkpoint: str | None,
    epochs: int = 2,
    imgsz: int = 416,
    batch: int = 16,
) -> dict[str, Any]:
    """
    Evaluate standard supervised YOLO detection on base_classes.
    Note: YOLO is trained via standard detection supervision (not episodic meta-learning).
    """
    device = "0" if torch.cuda.is_available() else "cpu"
    if yolo_checkpoint and Path(yolo_checkpoint).is_file():
        model = YOLO(yolo_checkpoint)
        val_res = model.val(data=str(base_yolo_yaml), imgsz=imgsz, device=device, verbose=False)
        metrics_dict = getattr(val_res, "results_dict", {}) or {}
        checkpoint_used = yolo_checkpoint
    else:
        output_root = _project_root() / "runs" / "detect"
        model = YOLO("yolov8n.pt")
        train_res = model.train(
            data=str(base_yolo_yaml),
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            project=str(output_root),
            name="meta_xray_base_yolo",
            exist_ok=True,
            device=device,
            workers=0,
            plots=False,
            save=True,
            verbose=False,
        )
        metrics_dict = getattr(train_res, "results_dict", {}) or getattr(model.trainer, "metrics", {}) or {}
        best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
        checkpoint_used = str(best_pt) if best_pt.is_file() else "yolov8n.pt"

    precision = float(metrics_dict.get("metrics/precision(B)", 0.0))
    recall = float(metrics_dict.get("metrics/recall(B)", 0.0))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "checkpoint": checkpoint_used,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(float(metrics_dict.get("metrics/mAP50(B)", 0.0)), 4),
        "map50_95": round(float(metrics_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
    }


def run_research_experiment(
    experiment_id: int,
    experiment_type: str,
    dataset_path: Path,
    model_name: str | None,
    configuration: dict[str, Any],
    external_dataset_path: Path | None = None,
) -> dict[str, Any]:
    """
    Execute one of the Meta-XRay research experiments:
    - Standard object detection (YOLO base detection + base RoI classification)
    - Few-shot adaptation (1/5/10-shot RoI adaptation using training support pools only)
    - Open-set recognition (validation-calibrated threshold frozen before test evaluation)
    - Cross-dataset generalization (frozen source threshold evaluated across shifts/external sets)
    - Baseline comparison (linear-head conventional baselines vs episodic Meta-XRay on identical splits)
    """
    started = time.perf_counter()
    split_name = str(configuration.get("split_name") or f"dataset_{configuration.get('dataset_id', 'default')}")
    manifest = _ensure_split(dataset_path, split_name, configuration)
    manifest_path = Path(manifest["manifest_path"])
    novel_class = manifest["novel_classes"][0]
    max_query = int(configuration.get("max_query_per_class", 100))

    meta_ckpt = _ensure_meta_checkpoint(manifest_path, split_name, configuration)
    ckpt_dir = _project_root() / "runs" / "meta_xray" / split_name

    if experiment_type == "Standard object detection":
        yolo_metrics: dict[str, Any] = {}
        if configuration.get("run_yolo", False) or (model_name and Path(model_name).is_file()):
            yolo_metrics = _evaluate_yolo_detection(
                Path(manifest["base_yolo_yaml"]),
                model_name,
                epochs=int(configuration.get("yolo_epochs", 2)),
                imgsz=int(configuration.get("imgsz", 416)),
            )
        model, payload, device = load_meta_checkpoint(meta_ckpt)
        protos = {k: v.to(device) for k, v in payload["prototypes"].items()}
        base_rois = [r for r in manifest["rois"]["test"] if r["role"] == "base"][: max_query * len(manifest["base_classes"])]
        cls_metrics = evaluate_prototype_classifier(model, protos, base_rois, device)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return {
            "experiment_type": experiment_type,
            "split_name": split_name,
            "base_classes": manifest["base_classes"],
            "precision": yolo_metrics.get("precision", cls_metrics["precision"]),
            "recall": yolo_metrics.get("recall", cls_metrics["recall"]),
            "f1": yolo_metrics.get("f1", cls_metrics["f1"]),
            "accuracy": cls_metrics["accuracy"],
            "map50": yolo_metrics.get("map50"),
            "map50_95": yolo_metrics.get("map50_95"),
            "yolo_detection": yolo_metrics or None,
            "roi_classification": cls_metrics,
            "meta_checkpoint": str(meta_ckpt),
            "architecture_note": "YOLO is a standard supervised base-class detector (not meta-learned); RoI encoder is episodic.",
            "inference_ms": round(elapsed_ms / max(1, len(base_rois)), 2),
        }

    if experiment_type in {"1-shot adaptation", "5-shot adaptation", "10-shot adaptation", "Few-shot adaptation"}:
        shot_map = {
            "1-shot adaptation": [1],
            "5-shot adaptation": [5],
            "10-shot adaptation": [10],
            "Few-shot adaptation": [1, 5, 10],
        }
        shots_to_run = configuration.get("shots_list") or shot_map[experiment_type]
        method = str(configuration.get("adaptation_method", "meta_prototype"))
        base_ckpt = (
            _ensure_pretrained_prototype_checkpoint(manifest_path, split_name, configuration)
            if method == "pretrained_resnet18_prototype"
            else meta_ckpt
        )
        progression: list[dict[str, Any]] = []
        last_res: dict[str, Any] = {}
        for k in shots_to_run:
            adapted_path = ckpt_dir / f"adapted_{novel_class}_{k}shot_{method}.pt"
            res = adapt_few_shot_model(
                base_checkpoint=base_ckpt,
                manifest_path=manifest_path,
                novel_class=novel_class,
                shots=int(k),
                adapted_checkpoint_path=adapted_path,
                method=method,
                seed=int(configuration.get("seed", 42)),
                max_query_per_class=max_query,
            )
            last_res = res
            m = res["metrics"]
            progression.append({
                "shots": int(k),
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "base_accuracy": m["base_accuracy"],
                "novel_accuracy": m["novel_accuracy"],
                "novel_f1": m["novel_f1"],
                "adapted_checkpoint": res["adapted_checkpoint"],
            })

        final_m = last_res["metrics"]
        return {
            "experiment_type": experiment_type,
            "split_name": split_name,
            "novel_class": novel_class,
            "method": method,
            "precision": final_m["precision"],
            "recall": final_m["recall"],
            "f1": final_m["f1"],
            "accuracy": final_m["accuracy"],
            "novel_accuracy": final_m["novel_accuracy"],
            "novel_f1": final_m["novel_f1"],
            "base_accuracy": final_m["base_accuracy"],
            "adapted_checkpoint": last_res["adapted_checkpoint"],
            "shot_progression": progression,
        }

    if experiment_type == "Open-set recognition":
        shots = int(configuration.get("shots", 5))
        adapted_path = ckpt_dir / f"adapted_{novel_class}_{shots}shot_meta_prototype.pt"
        if not adapted_path.is_file() or configuration.get("retrain"):
            adapt_few_shot_model(
                base_checkpoint=meta_ckpt,
                manifest_path=manifest_path,
                novel_class=novel_class,
                shots=shots,
                adapted_checkpoint_path=adapted_path,
                method="meta_prototype",
                seed=int(configuration.get("seed", 42)),
                max_query_per_class=max_query,
            )
        threshold = configuration.get("threshold")
        cal_method = str(configuration.get("calibration_method", "known_tpr_95"))
        cal = calibrate_open_set_threshold(
            checkpoint_path=adapted_path,
            manifest_path=manifest_path,
            threshold=float(threshold) if threshold is not None else None,
            max_per_class=max_query,
            save_calibration=True,
            calibration_method=cal_method,
        )
        os_res = evaluate_open_set(
            checkpoint_path=adapted_path,
            manifest_path=manifest_path,
            threshold=cal["threshold"],
            max_per_class=max_query,
        )
        os_res["calibration_mode"] = cal["calibration_mode"]
        os_res["calibration_method"] = cal["calibration_method"]
        os_res["calibration_split"] = "val"
        os_res["uses_unknown_samples"] = cal["uses_unknown_samples"]
        os_res["target_known_tpr"] = cal["target_known_tpr"]
        os_res["val_known_tpr"] = cal["val_known_tpr"]
        os_res["val_known_count"] = cal["val_known_count"]
        os_res["val_unknown_count"] = cal["val_unknown_count"]
        os_res["experiment_type"] = experiment_type
        os_res["split_name"] = split_name
        os_res["novel_class"] = novel_class
        os_res["unknown_classes"] = manifest["unknown_classes"]
        os_res["adapted_checkpoint"] = str(adapted_path)
        return os_res

    if experiment_type == "Cross-dataset generalization":
        shots = int(configuration.get("shots", 5))
        adapted_path = ckpt_dir / f"adapted_{novel_class}_{shots}shot_meta_prototype.pt"
        if not adapted_path.is_file() or configuration.get("retrain"):
            adapt_few_shot_model(
                base_checkpoint=meta_ckpt,
                manifest_path=manifest_path,
                novel_class=novel_class,
                shots=shots,
                adapted_checkpoint_path=adapted_path,
                method="meta_prototype",
                seed=int(configuration.get("seed", 42)),
                max_query_per_class=max_query,
            )

        # Calibrate and freeze the threshold strictly once on source validation data
        cal_method = str(configuration.get("calibration_method", "known_tpr_95"))
        cal = calibrate_open_set_threshold(
            checkpoint_path=adapted_path,
            manifest_path=manifest_path,
            threshold=None,
            max_per_class=max_query,
            save_calibration=True,
            calibration_method=cal_method,
        )
        frozen_threshold = cal["threshold"]

        domain_results: list[dict[str, Any]] = []
        for dom in DEFAULT_DOMAIN_VARIANTS:
            res = evaluate_open_set(
                checkpoint_path=adapted_path,
                manifest_path=manifest_path,
                threshold=frozen_threshold,
                domain_name=dom,
                max_per_class=min(80, max_query),
            )
            domain_results.append({
                "domain": dom,
                "domain_kind": "source" if dom == "source_clean" else "simulated_scanner_shift",
                "threshold": frozen_threshold,
                "accuracy": res["accuracy"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "auroc": res["auroc"],
                "fpr_at_95_tpr": res["fpr_at_95_tpr"],
                "oscr": res["oscr"],
                "unknown_detection_rate": res["unknown_detection_rate"],
                "false_positive_rate": res["false_positive_rate"],
            })

        # Evaluate real external YOLO dataset using the exact same frozen source threshold
        if external_dataset_path is not None and external_dataset_path.is_dir():
            ext_split = build_research_split(
                dataset_root=external_dataset_path,
                output_dir=_project_root() / "runs" / "splits" / f"{split_name}_external",
                base_classes=manifest["base_classes"],
                novel_classes=manifest["novel_classes"],
                unknown_classes=manifest["unknown_classes"],
                seed=int(configuration.get("seed", 42)),
            )
            ext_res = evaluate_open_set(
                checkpoint_path=adapted_path,
                manifest_path=Path(ext_split["manifest_path"]),
                threshold=frozen_threshold,
                max_per_class=max_query,
            )
            domain_results.append({
                "domain": f"external:{external_dataset_path.name}",
                "domain_kind": "external_dataset",
                "threshold": frozen_threshold,
                "accuracy": ext_res["accuracy"],
                "precision": ext_res["precision"],
                "recall": ext_res["recall"],
                "f1": ext_res["f1"],
                "auroc": ext_res["auroc"],
                "fpr_at_95_tpr": ext_res["fpr_at_95_tpr"],
                "oscr": ext_res["oscr"],
                "unknown_detection_rate": ext_res["unknown_detection_rate"],
                "false_positive_rate": ext_res["false_positive_rate"],
            })

        avg_f1 = round(sum(d["f1"] or 0.0 for d in domain_results) / len(domain_results), 4)
        avg_auroc = round(sum(d["auroc"] or 0.0 for d in domain_results) / len(domain_results), 4)
        avg_fpr95 = round(sum(d["fpr_at_95_tpr"] or 0.0 for d in domain_results) / len(domain_results), 4)
        avg_oscr = round(sum(d["oscr"] or 0.0 for d in domain_results) / len(domain_results), 4)
        return {
            "experiment_type": experiment_type,
            "split_name": split_name,
            "frozen_threshold": frozen_threshold,
            "calibration_split": "val",
            "calibration_method": cal["calibration_method"],
            "uses_unknown_samples": cal["uses_unknown_samples"],
            "val_known_tpr": cal["val_known_tpr"],
            "precision": domain_results[0]["precision"],
            "recall": domain_results[0]["recall"],
            "f1": avg_f1,
            "auroc": avg_auroc,
            "fpr_at_95_tpr": avg_fpr95,
            "oscr": avg_oscr,
            "unknown_detection_rate": domain_results[0]["unknown_detection_rate"],
            "false_positive_rate": domain_results[0]["false_positive_rate"],
            "domain_results": domain_results,
            "note": (
                "Threshold calibrated once on source 'val' and frozen across held-out test, "
                "simulated scanner domain shifts, and any supplied external dataset."
            ),
        }

    if experiment_type == "Baseline comparison":
        conv_ckpt = _ensure_conventional_checkpoint(manifest_path, split_name, configuration)
        shots = int(configuration.get("shots", 5))
        seed = int(configuration.get("seed", 42))

        # 1. Conventional base linear classifier (closed-set, threshold=0.0)
        conv_base_eval = evaluate_open_set(
            checkpoint_path=conv_ckpt,
            manifest_path=manifest_path,
            threshold=0.0,
            max_per_class=max_query,
        )

        # 2. Conventional fine-tuning on K-shot (preserves trained base linear head, closed-set)
        conv_ft_path = ckpt_dir / f"conv_finetune_{novel_class}_{shots}shot.pt"
        conv_ft = adapt_few_shot_model(
            base_checkpoint=conv_ckpt,
            manifest_path=manifest_path,
            novel_class=novel_class,
            shots=shots,
            adapted_checkpoint_path=conv_ft_path,
            method="conventional_finetune",
            seed=seed,
            max_query_per_class=max_query,
        )
        conv_ft_os = evaluate_open_set(
            checkpoint_path=conv_ft_path,
            manifest_path=manifest_path,
            threshold=0.0,
            max_per_class=max_query,
        )

        # 3. Meta-learning adaptation (closed-set, threshold=0.0)
        meta_ft_path = ckpt_dir / f"adapted_{novel_class}_{shots}shot_meta_prototype.pt"
        meta_ft = adapt_few_shot_model(
            base_checkpoint=meta_ckpt,
            manifest_path=manifest_path,
            novel_class=novel_class,
            shots=shots,
            adapted_checkpoint_path=meta_ft_path,
            method="meta_prototype",
            seed=seed,
            max_query_per_class=max_query,
        )
        meta_closed_os = evaluate_open_set(
            checkpoint_path=meta_ft_path,
            manifest_path=manifest_path,
            threshold=0.0,
            max_per_class=max_query,
        )

        # 4. Proposed Meta-XRay (calibrate threshold once on 'val', freeze, evaluate on 'test')
        cal_method = str(configuration.get("calibration_method", "known_tpr_95"))
        cal = calibrate_open_set_threshold(
            checkpoint_path=meta_ft_path,
            manifest_path=manifest_path,
            threshold=None,
            max_per_class=max_query,
            save_calibration=True,
            calibration_method=cal_method,
        )
        meta_open_os = evaluate_open_set(
            checkpoint_path=meta_ft_path,
            manifest_path=manifest_path,
            threshold=cal["threshold"],
            max_per_class=max_query,
        )

        # 5. Frozen ImageNet-pretrained ResNet18 prototype baseline (same support pools & open-set protocol)
        include_pretrained_cfg = configuration.get("include_pretrained_baseline")
        run_pretrained = (
            bool(include_pretrained_cfg)
            if include_pretrained_cfg is not None
            else bool(
                configuration.get("use_pretrained", True)
                or configuration.get("pretrained_prototype_checkpoint")
            )
        )
        pre_ckpt: Path | None = None
        pre_ft: dict[str, Any] | None = None
        pre_os: dict[str, Any] | None = None
        pre_cal: dict[str, Any] | None = None
        if run_pretrained:
            pre_ckpt = _ensure_pretrained_prototype_checkpoint(manifest_path, split_name, configuration)
            pre_ft_path = ckpt_dir / f"pretrained_{novel_class}_{shots}shot_prototype.pt"
            pre_ft = adapt_few_shot_model(
                base_checkpoint=pre_ckpt,
                manifest_path=manifest_path,
                novel_class=novel_class,
                shots=shots,
                adapted_checkpoint_path=pre_ft_path,
                method="pretrained_resnet18_prototype",
                seed=seed,
                max_query_per_class=max_query,
            )
            pre_cal = calibrate_open_set_threshold(
                checkpoint_path=pre_ft_path,
                manifest_path=manifest_path,
                threshold=None,
                max_per_class=max_query,
                save_calibration=True,
                calibration_method=cal_method,
            )
            pre_os = evaluate_open_set(
                checkpoint_path=pre_ft_path,
                manifest_path=manifest_path,
                threshold=pre_cal["threshold"],
                max_per_class=max_query,
            )

        # 1/5/10-shot progression using identical support_pools[k] and test queries for all methods
        shot_comparison: list[dict[str, Any]] = []
        for k in (1, 5, 10):
            c_res = adapt_few_shot_model(
                base_checkpoint=conv_ckpt,
                manifest_path=manifest_path,
                novel_class=novel_class,
                shots=k,
                adapted_checkpoint_path=ckpt_dir / f"conv_finetune_{novel_class}_{k}shot.pt",
                method="conventional_finetune",
                seed=seed,
                max_query_per_class=max_query,
            )
            m_res = adapt_few_shot_model(
                base_checkpoint=meta_ckpt,
                manifest_path=manifest_path,
                novel_class=novel_class,
                shots=k,
                adapted_checkpoint_path=ckpt_dir / f"adapted_{novel_class}_{k}shot_meta_prototype.pt",
                method="meta_prototype",
                seed=seed,
                max_query_per_class=max_query,
            )
            shot_row = {
                "shots": k,
                "conventional_f1": c_res["metrics"]["f1"],
                "conventional_novel_acc": c_res["metrics"]["novel_accuracy"],
                "meta_xray_f1": m_res["metrics"]["f1"],
                "meta_xray_novel_acc": m_res["metrics"]["novel_accuracy"],
            }
            if run_pretrained and pre_ckpt is not None:
                p_res = adapt_few_shot_model(
                    base_checkpoint=pre_ckpt,
                    manifest_path=manifest_path,
                    novel_class=novel_class,
                    shots=k,
                    adapted_checkpoint_path=ckpt_dir / f"pretrained_{novel_class}_{k}shot_prototype.pt",
                    method="pretrained_resnet18_prototype",
                    seed=seed,
                    max_query_per_class=max_query,
                )
                shot_row["pretrained_resnet18_f1"] = p_res["metrics"]["f1"]
                shot_row["pretrained_resnet18_novel_acc"] = p_res["metrics"]["novel_accuracy"]
            shot_comparison.append(shot_row)

        baselines = [
            {
                "name": "Conventional Base Classifier (Closed-Set)",
                "method": "conventional_base",
                "precision": conv_base_eval["precision"],
                "recall": conv_base_eval["recall"],
                "f1": conv_base_eval["f1"],
                "novel_accuracy": 0.0,
                "auroc": conv_base_eval["auroc"],
                "fpr_at_95_tpr": conv_base_eval["fpr_at_95_tpr"],
                "oscr": conv_base_eval["oscr"],
                "unknown_detection_rate": conv_base_eval["unknown_detection_rate"],
                "false_positive_rate": conv_base_eval["false_positive_rate"],
            },
            {
                "name": f"Conventional Fine-Tuning ({shots}-shot, Closed-Set)",
                "method": "conventional_finetune",
                "precision": conv_ft_os["precision"],
                "recall": conv_ft_os["recall"],
                "f1": conv_ft_os["f1"],
                "novel_accuracy": conv_ft["metrics"]["novel_accuracy"],
                "auroc": conv_ft_os["auroc"],
                "fpr_at_95_tpr": conv_ft_os["fpr_at_95_tpr"],
                "oscr": conv_ft_os["oscr"],
                "unknown_detection_rate": conv_ft_os["unknown_detection_rate"],
                "false_positive_rate": conv_ft_os["false_positive_rate"],
            },
            {
                "name": f"Meta-Learning Adaptation ({shots}-shot, Closed-Set)",
                "method": "meta_prototype_closed_set",
                "precision": meta_closed_os["precision"],
                "recall": meta_closed_os["recall"],
                "f1": meta_closed_os["f1"],
                "novel_accuracy": meta_ft["metrics"]["novel_accuracy"],
                "auroc": meta_closed_os["auroc"],
                "fpr_at_95_tpr": meta_closed_os["fpr_at_95_tpr"],
                "oscr": meta_closed_os["oscr"],
                "unknown_detection_rate": meta_closed_os["unknown_detection_rate"],
                "false_positive_rate": meta_closed_os["false_positive_rate"],
            },
            {
                "name": f"Meta-XRay Proposed ({shots}-shot + Open-Set)",
                "method": "meta_prototype_open_set",
                "threshold": cal["threshold"],
                "precision": meta_open_os["precision"],
                "recall": meta_open_os["recall"],
                "f1": meta_open_os["f1"],
                "novel_accuracy": meta_ft["metrics"]["novel_accuracy"],
                "auroc": meta_open_os["auroc"],
                "fpr_at_95_tpr": meta_open_os["fpr_at_95_tpr"],
                "oscr": meta_open_os["oscr"],
                "unknown_detection_rate": meta_open_os["unknown_detection_rate"],
                "false_positive_rate": meta_open_os["false_positive_rate"],
            },
        ]
        if run_pretrained and pre_ft is not None and pre_os is not None and pre_cal is not None:
            baselines.append({
                "name": f"Pretrained ResNet18 Prototype ({shots}-shot + Open-Set)",
                "method": "pretrained_resnet18_prototype",
                "threshold": pre_cal["threshold"],
                "calibration_method": pre_cal["calibration_method"],
                "precision": pre_os["precision"],
                "recall": pre_os["recall"],
                "f1": pre_os["f1"],
                "novel_accuracy": pre_ft["metrics"]["novel_accuracy"],
                "auroc": pre_os["auroc"],
                "fpr_at_95_tpr": pre_os["fpr_at_95_tpr"],
                "oscr": pre_os["oscr"],
                "unknown_detection_rate": pre_os["unknown_detection_rate"],
                "false_positive_rate": pre_os["false_positive_rate"],
            })

        return {
            "experiment_type": experiment_type,
            "split_name": split_name,
            "novel_class": novel_class,
            "shots": shots,
            "frozen_threshold": cal["threshold"],
            "calibration_split": "val",
            "calibration_method": cal["calibration_method"],
            "uses_unknown_samples": cal["uses_unknown_samples"],
            "val_known_tpr": cal["val_known_tpr"],
            "comparison_protocol": {
                "conventional_scoring": "linear_head_logits_softmax_msp",
                "meta_learning_scoring": "l2_prototype_cosine_similarity",
                "pretrained_baseline_included": bool(run_pretrained),
                "pretrained_method": "pretrained_resnet18_prototype" if run_pretrained else None,
                "support_pool_shared": True,
                "query_split": "test",
                "calibration_split": "val",
                "calibration_method": cal["calibration_method"],
            },
            "precision": meta_open_os["precision"],
            "recall": meta_open_os["recall"],
            "f1": meta_open_os["f1"],
            "auroc": meta_open_os["auroc"],
            "oscr": meta_open_os["oscr"],
            "unknown_detection_rate": meta_open_os["unknown_detection_rate"],
            "false_positive_rate": meta_open_os["false_positive_rate"],
            "confusion_matrix": meta_open_os["confusion_matrix"],
            "oscr_curve": meta_open_os["oscr_curve"],
            "baselines": baselines,
            "shot_comparison": shot_comparison,
            "adapted_checkpoint": str(meta_ft_path),
        }

    raise ValueError(f"Unsupported experiment type: {experiment_type}")
