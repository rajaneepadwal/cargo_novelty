from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from .meta_xray import (
    adapt_few_shot_model,
    build_pretrained_prototype_baseline,
    calibrate_open_set_threshold,
    compute_base_accuracy_on_records,
    describe_method_training_config,
    evaluate_open_set,
    evaluate_prototype_classifier,
    get_execution_environment_info,
    load_meta_checkpoint,
    resolve_training_device,
    train_conventional_classifier,
    train_episodic_meta_model,
)
from .splits import (
    DEFAULT_DOMAIN_VARIANTS,
    atomic_write_text,
    build_fixed_query_set,
    build_research_split,
    generate_class_role_assignments,
    recommend_class_roles,
    resolve_exclusion_manifest_path,
    sample_few_shot_support_draw,
)
from .training import training_data_yaml

DEFAULT_MULTI_SEED_SHOTS = (1, 5, 10)
DEFAULT_SUPPORT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_COMPARISON_METHODS = (
    "pretrained_resnet18_prototype",
    "meta_prototype",
    "conventional_finetune",
)

MULTI_SEED_METRIC_KEYS = (
    "pre_adaptation_base_accuracy",
    "post_adaptation_base_accuracy",
    "retention_drop",
    "novel_accuracy",
    "novel_f1",
    "auroc",
    "fpr_at_95_tpr",
    "oscr",
    "unknown_detection_rate",
    "unknown_false_accept_rate",
    "closed_set_accuracy",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
    "threshold",
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _is_valid_base_checkpoint(ckpt_path: Path, expected_base_classes: list[str] | None = None) -> bool:
    if not ckpt_path.is_file():
        return False
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    if not isinstance(payload, dict) or "state_dict" not in payload or "prototypes" not in payload:
        return False
    if expected_base_classes is not None and list(payload.get("base_classes", [])) != list(expected_base_classes):
        return False
    return True


def _ensure_split(
    dataset_root: Path,
    split_name: str,
    config: dict[str, Any],
    runs_root: Path | None = None,
) -> dict[str, Any]:
    base_runs = Path(runs_root) if runs_root is not None else (_project_root() / "runs")
    split_dir = base_runs / "splits" / split_name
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
        try:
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
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass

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
    runs_root: Path | None = None,
) -> Path:
    explicit = config.get("meta_checkpoint")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    base_runs = Path(runs_root) if runs_root is not None else (_project_root() / "runs")
    ckpt_dir = base_runs / "meta_xray" / split_name
    ckpt_path = ckpt_dir / "meta_episodic.pt"
    expected_base = config.get("base_classes")
    if not config.get("retrain") and _is_valid_base_checkpoint(ckpt_path, expected_base):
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
    runs_root: Path | None = None,
) -> Path:
    base_runs = Path(runs_root) if runs_root is not None else (_project_root() / "runs")
    ckpt_dir = base_runs / "meta_xray" / split_name
    ckpt_path = ckpt_dir / "conventional_base.pt"
    expected_base = config.get("base_classes")
    if not config.get("retrain") and _is_valid_base_checkpoint(ckpt_path, expected_base):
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
    runs_root: Path | None = None,
) -> Path:
    explicit = config.get("pretrained_prototype_checkpoint")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    base_runs = Path(runs_root) if runs_root is not None else (_project_root() / "runs")
    ckpt_dir = base_runs / "meta_xray" / split_name
    ckpt_path = ckpt_dir / "pretrained_resnet18_prototype.pt"
    expected_base = config.get("base_classes")
    if not config.get("retrain") and _is_valid_base_checkpoint(ckpt_path, expected_base):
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


def _extract_numeric_metric(entry: dict[str, Any], key: str) -> float | None:
    if key == "threshold":
        val = entry.get("threshold")
    else:
        val = entry.get("metrics", {}).get(key)
    if val is None:
        return None
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite metric value for '{key}': {val!r}.")
    return fval


def _safe_mean_or_none(values: list[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    for v in present:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value encountered during mean aggregation: {v!r}.")
    return round(sum(present) / len(present), 4)


def _run_key(role_assignment_id: str, method: str, shots: int, support_seed: int) -> tuple[str, str, int, int]:
    return (str(role_assignment_id), str(method), int(shots), int(support_seed))


def _is_valid_completed_result(
    entry: Any,
    expected_query_set_id: str | None = None,
) -> bool:
    if not isinstance(entry, dict):
        return False
    if entry.get("completed", True) is not True:
        return False
    required_top = (
        "role_assignment_id",
        "method",
        "shots",
        "support_seed",
        "query_set_id",
        "calibration_method",
        "threshold",
        "metrics",
        "adapted_checkpoint",
    )
    if any(k not in entry or entry[k] is None for k in required_top):
        return False
    if expected_query_set_id is not None and entry["query_set_id"] != expected_query_set_id:
        return False
    try:
        thr = float(entry["threshold"])
        int(entry["shots"])
        int(entry["support_seed"])
    except (TypeError, ValueError):
        return False
    if not math.isfinite(thr):
        return False
    if not Path(str(entry["adapted_checkpoint"])).is_file():
        return False
    metrics = entry.get("metrics")
    if not isinstance(metrics, dict):
        return False
    required_metric_keys = (
        "pre_adaptation_base_accuracy",
        "post_adaptation_base_accuracy",
        "retention_drop",
        "novel_accuracy",
        "auroc",
        "fpr_at_95_tpr",
        "oscr",
        "unknown_detection_rate",
        "unknown_false_accept_rate",
    )
    for m_k in required_metric_keys:
        if m_k not in metrics:
            return False
    for m_v in metrics.values():
        if isinstance(m_v, (int, float)) and not isinstance(m_v, bool):
            if not math.isfinite(float(m_v)):
                return False
    return True


def _load_checkpoint_runs(checkpoint_state_path: Path) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    """
    Load previously completed runs from an atomic checkpoint file, ignoring any
    partially written or invalid entries and deduplicating by (assignment, method, shots, seed).
    """
    if not checkpoint_state_path.is_file():
        return {}
    try:
        payload = json.loads(checkpoint_state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    raw_runs = payload.get("individual_results", [])
    if not isinstance(raw_runs, list):
        return {}
    recovered: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for entry in raw_runs:
        if not _is_valid_completed_result(entry):
            continue
        key = _run_key(
            entry["role_assignment_id"],
            entry["method"],
            entry["shots"],
            entry["support_seed"],
        )
        recovered[key] = entry
    return recovered


def _save_multi_seed_checkpoint(
    checkpoint_state_path: Path,
    meta_info: dict[str, Any],
    ordered_results: list[dict[str, Any]],
    completed_role_assignments: list[str],
) -> None:
    payload = {
        **meta_info,
        "completed_role_assignments": completed_role_assignments,
        "total_completed_runs": len(ordered_results),
        "individual_results": ordered_results,
    }
    atomic_write_text(json.dumps(payload, indent=2, allow_nan=False), checkpoint_state_path)


def _mean_and_sample_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    n = len(values)
    mean_val = sum(values) / n
    if n < 2:
        return round(mean_val, 4), 0.0
    var = sum((v - mean_val) ** 2 for v in values) / (n - 1)
    return round(mean_val, 4), round(math.sqrt(var), 4)


def _summarize_cell_group(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate pre-computed (role_assignment, method, shots) draw summaries.
    Mean is computed over assignment-level means; draw_std is the mean across
    assignments of within-assignment support-draw standard deviations (role assignments
    share the same underlying 5-class dataset and are not treated as independent datasets).
    """
    metric_stats: dict[str, dict[str, float | int | None]] = {}
    for key in MULTI_SEED_METRIC_KEYS:
        means: list[float] = []
        draw_stds: list[float] = []
        for cell in cells:
            m_info = cell["metrics"].get(key)
            if m_info and m_info["mean"] is not None:
                means.append(float(m_info["mean"]))
                if m_info["std"] is not None:
                    draw_stds.append(float(m_info["std"]))
        if not means:
            metric_stats[key] = {
                "mean": None,
                "draw_std": None,
                "min_assignment_mean": None,
                "max_assignment_mean": None,
            }
        else:
            metric_stats[key] = {
                "mean": round(sum(means) / len(means), 4),
                "draw_std": round(sum(draw_stds) / len(draw_stds), 4) if draw_stds else 0.0,
                "min_assignment_mean": round(min(means), 4),
                "max_assignment_mean": round(max(means), 4),
            }
    return {
        "n_role_assignments": len({c["role_assignment_id"] for c in cells}),
        "n_cells": len(cells),
        "n_runs": sum(c["n_draws"] for c in cells),
        "metrics": metric_stats,
    }


def _aggregate_multi_seed_results(individual_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multi-seed individual run results by assignment, method, and shot count."""
    cell_buckets: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for item in individual_results:
        key = (item["role_assignment_id"], item["method"], int(item["shots"]))
        cell_buckets.setdefault(key, []).append(item)

    cells: list[dict[str, Any]] = []
    for (role_id, method, shots), entries in sorted(cell_buckets.items()):
        m_summary: dict[str, dict[str, float | int | None]] = {}
        for m_key in MULTI_SEED_METRIC_KEYS:
            vals = [v for e in entries if (v := _extract_numeric_metric(e, m_key)) is not None]
            mean_v, std_v = _mean_and_sample_std(vals)
            m_summary[m_key] = {"mean": mean_v, "std": std_v, "n": len(vals)}
        cells.append({
            "role_assignment_id": role_id,
            "base_classes": entries[0]["base_classes"],
            "novel_class": entries[0]["novel_class"],
            "unknown_class": entries[0]["unknown_class"],
            "method": method,
            "shots": shots,
            "n_draws": len(entries),
            "support_seeds": [e["support_seed"] for e in entries],
            "metrics": m_summary,
        })

    methods = sorted({c["method"] for c in cells})
    shots_vals = sorted({c["shots"] for c in cells})
    role_ids = sorted({c["role_assignment_id"] for c in cells})

    by_method = {
        m: {"method": m, **_summarize_cell_group([c for c in cells if c["method"] == m])}
        for m in methods
    }
    by_shot = {
        str(k): {"shots": k, **_summarize_cell_group([c for c in cells if c["shots"] == k])}
        for k in shots_vals
    }
    by_role_assignment = {
        rid: {
            "role_assignment_id": rid,
            **_summarize_cell_group([c for c in cells if c["role_assignment_id"] == rid]),
            "per_method_and_shot": [c for c in cells if c["role_assignment_id"] == rid],
        }
        for rid in role_ids
    }
    by_method_and_shot = {
        f"{m}__{k}shot": {
            "method": m,
            "shots": k,
            **_summarize_cell_group([c for c in cells if c["method"] == m and c["shots"] == k]),
        }
        for m in methods
        for k in shots_vals
    }

    return {
        "statistical_note": (
            "Per-(role_assignment, method, shots) standard deviation (std) is sample std (ddof=1) "
            "across support draws. Grouped summaries report mean across assignments and mean "
            "within-assignment support-draw std (draw_std); the 20 role assignments evaluate the "
            "same 5 classes under permuted roles and are NOT treated as 20 independent datasets."
        ),
        "by_method": by_method,
        "by_shot": by_shot,
        "by_role_assignment": by_role_assignment,
        "by_method_and_shot": by_method_and_shot,
        "by_role_assignment_method_shot": cells,
    }


def run_multi_seed_evaluation(
    dataset_path: Path,
    configuration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run reproducible multi-role, multi-draw few-shot adaptation and open-set evaluation
    across ordered (base, novel, unknown) assignments, shot counts (1/5/10), support seeds (>= 5),
    and the three comparison methods using frozen known-only calibration.
    """
    cfg = dict(configuration or {})
    dataset_root = Path(dataset_path)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")
    env_info = get_execution_environment_info(cfg.get("device"))
    resolve_training_device(cfg.get("device"))

    _, info = training_data_yaml(dataset_root)
    classes: list[str] = list(info["classes"])

    all_assignments = generate_class_role_assignments(classes)
    selected_ids = cfg.get("assignment_ids")
    if selected_ids:
        wanted = set(selected_ids)
        assignments = [a for a in all_assignments if a["assignment_id"] in wanted]
        if len(assignments) != len(wanted):
            raise ValueError(f"Unknown assignment_ids requested: {sorted(wanted - {a['assignment_id'] for a in assignments})}")
    else:
        max_assignments = cfg.get("max_assignments")
        assignments = all_assignments[: int(max_assignments)] if max_assignments else all_assignments

    shots_list = tuple(int(s) for s in cfg.get("shots_list", DEFAULT_MULTI_SEED_SHOTS))
    support_seeds = tuple(int(s) for s in cfg.get("support_seeds", DEFAULT_SUPPORT_SEEDS))
    if len(support_seeds) < 5:
        raise ValueError(
            f"Multi-draw evaluation requires at least 5 support-set draws per shot count; got {len(support_seeds)}."
        )
    if len(set(support_seeds)) != len(support_seeds):
        raise ValueError(f"support_seeds must be distinct; got {support_seeds}.")

    methods = tuple(str(m) for m in cfg.get("methods", DEFAULT_COMPARISON_METHODS))
    for m in methods:
        if m not in DEFAULT_COMPARISON_METHODS:
            raise ValueError(f"Unsupported method '{m}'. Expected subset of {DEFAULT_COMPARISON_METHODS}.")

    calibration_method = str(cfg.get("calibration_method", "known_tpr_95"))
    if calibration_method != "known_tpr_95":
        raise ValueError(
            f"Phase 4 protocol requires known-only calibration ('known_tpr_95'); got '{calibration_method}'."
        )

    model_seed = int(cfg.get("seed", 42))
    max_query = int(cfg.get("max_query_per_class", 100))
    require_exact_shots = bool(cfg.get("require_exact_shots", False))
    split_prefix = str(cfg.get("split_name") or f"multiseed_{dataset_root.name}")
    runs_root = Path(cfg["runs_root"]) if cfg.get("runs_root") else (_project_root() / "runs")
    results_dir = Path(cfg["results_dir"]) if cfg.get("results_dir") else (runs_root / "experiments" / split_prefix)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_state_path = results_dir / "multi_seed_checkpoint.json"
    summary_path = results_dir / "multi_seed_summary.json"

    resume = bool(cfg.get("resume", True)) and not bool(cfg.get("overwrite_results", False)) and not bool(cfg.get("retrain", False))
    prior_runs = _load_checkpoint_runs(checkpoint_state_path) if resume else {}
    run_store: dict[tuple[str, str, int, int], dict[str, Any]] = {}

    checkpoint_meta = {
        "version": 1,
        "experiment_type": "Multi-seed evaluation",
        "dataset": dataset_root.name,
        "dataset_root": str(dataset_root.resolve()),
        "split_prefix": split_prefix,
        "model_seed": model_seed,
        "shots_list": list(shots_list),
        "support_seeds": list(support_seeds),
        "methods": list(methods),
        "calibration_method": "known_tpr_95",
        "metric_scale": "proportion_0_to_1",
    }

    training_configs = {m: describe_method_training_config(m, cfg) for m in methods}
    role_query_sets: dict[str, str] = {}
    completed_role_assignments: list[str] = []
    recovered_runs_count = 0
    newly_executed_runs_count = 0

    def _ordered_store_values() -> list[dict[str, Any]]:
        assignment_rank = {a["assignment_id"]: idx for idx, a in enumerate(assignments)}
        method_rank = {m: idx for idx, m in enumerate(methods)}
        return [
            run_store[k]
            for k in sorted(
                run_store.keys(),
                key=lambda k: (
                    assignment_rank.get(k[0], 999),
                    k[2],
                    support_seeds.index(k[3]) if k[3] in support_seeds else k[3],
                    method_rank.get(k[1], 999),
                ),
            )
        ]

    for assignment in assignments:
        role_id = assignment["assignment_id"]
        base_classes = assignment["base_classes"]
        novel_class = assignment["novel_class"]
        unknown_class = assignment["unknown_class"]
        role_split_name = f"{split_prefix}__{role_id}"

        role_cfg = {
            **cfg,
            "base_classes": base_classes,
            "novel_classes": [novel_class],
            "unknown_classes": [unknown_class],
            "seed": model_seed,
        }
        role_cfg.pop("meta_checkpoint", None)
        role_cfg.pop("pretrained_prototype_checkpoint", None)
        manifest = _ensure_split(dataset_root, role_split_name, role_cfg, runs_root=runs_root)
        manifest_path = Path(manifest["manifest_path"])

        # Fixed test query set reused identically across all methods and support draws
        query_bundle = build_fixed_query_set(manifest, max_per_class=max_query)
        query_set_id = query_bundle["query_set_id"]
        role_query_sets[role_id] = query_set_id
        known_query = query_bundle["known_records"]
        base_query = query_bundle["base_records"]
        unknown_query = query_bundle["unknown_records"]
        if not known_query or not base_query or not unknown_query:
            raise ValueError(
                f"Role assignment '{role_id}' lacks test query RoIs (base={len(base_query)}, "
                f"known={len(known_query)}, unknown={len(unknown_query)})."
            )

        # Determine which (shots, support_seed, method) tuples still need execution
        pending_keys: set[tuple[str, str, int, int]] = set()
        for shots in shots_list:
            for support_seed in support_seeds:
                for method in methods:
                    k = _run_key(role_id, method, shots, support_seed)
                    prev = prior_runs.get(k)
                    if prev is not None and _is_valid_completed_result(prev, expected_query_set_id=query_set_id):
                        run_store[k] = prev
                        recovered_runs_count += 1
                    else:
                        pending_keys.add(k)

        if pending_keys:
            # Build / train each required base model ONCE per (role_assignment, model_seed)
            needed_methods = {k[1] for k in pending_keys}
            base_checkpoints: dict[str, Path] = {}
            pre_base_acc: dict[str, float | None] = {}
            for method in methods:
                if method not in needed_methods:
                    continue
                if method == "pretrained_resnet18_prototype":
                    base_ckpt = _ensure_pretrained_prototype_checkpoint(
                        manifest_path, role_split_name, role_cfg, runs_root=runs_root
                    )
                elif method == "meta_prototype":
                    base_ckpt = _ensure_meta_checkpoint(
                        manifest_path, role_split_name, role_cfg, runs_root=runs_root
                    )
                else:
                    base_ckpt = _ensure_conventional_checkpoint(
                        manifest_path, role_split_name, role_cfg, runs_root=runs_root
                    )
                base_checkpoints[method] = base_ckpt
                pre_base_acc[method] = compute_base_accuracy_on_records(base_ckpt, base_query)

            draws_dir = runs_root / "meta_xray" / role_split_name / "draws"
            draws_dir.mkdir(parents=True, exist_ok=True)

            for shots in shots_list:
                for support_seed in support_seeds:
                    draw_methods = [m for m in methods if _run_key(role_id, m, shots, support_seed) in pending_keys]
                    if not draw_methods:
                        continue
                    draw = sample_few_shot_support_draw(
                        manifest=manifest,
                        shots=shots,
                        support_seed=support_seed,
                        excluded_source_paths=query_bundle["excluded_source_paths"],
                        excluded_source_hashes=query_bundle["excluded_source_hashes"],
                        require_exact_shots=require_exact_shots,
                    )

                    for method in draw_methods:
                        k = _run_key(role_id, method, shots, support_seed)
                        base_ckpt = base_checkpoints[method]
                        adapted_ckpt = draws_dir / f"{method}_{shots}shot_seed{support_seed}.pt"

                        fs_res = adapt_few_shot_model(
                            base_checkpoint=base_ckpt,
                            manifest_path=manifest_path,
                            novel_class=novel_class,
                            shots=shots,
                            adapted_checkpoint_path=adapted_ckpt,
                            method=method,
                            seed=support_seed,
                            max_query_per_class=max_query,
                            explicit_support_by_class=draw["support_by_class"],
                            explicit_query_records=known_query,
                            manifest_data=manifest,
                        )
                        cal = calibrate_open_set_threshold(
                            checkpoint_path=adapted_ckpt,
                            manifest_path=manifest_path,
                            threshold=None,
                            max_per_class=max_query,
                            save_calibration=True,
                            calibration_method="known_tpr_95",
                            target_tpr=0.95,
                            manifest_data=manifest,
                        )
                        os_res = evaluate_open_set(
                            checkpoint_path=adapted_ckpt,
                            manifest_path=manifest_path,
                            threshold=cal["threshold"],
                            max_per_class=max_query,
                            explicit_known_records=known_query,
                            explicit_unknown_records=unknown_query,
                            manifest_data=manifest,
                        )

                        pre_acc = pre_base_acc[method]
                        post_acc = fs_res["metrics"]["base_accuracy"]
                        retention_drop = (
                            round(float(pre_acc) - float(post_acc), 4)
                            if pre_acc is not None and post_acc is not None
                            else None
                        )

                        entry = {
                            "completed": True,
                            "dataset": dataset_root.name,
                            "dataset_root": str(dataset_root.resolve()),
                            "role_assignment_id": role_id,
                            "base_classes": list(base_classes),
                            "novel_class": novel_class,
                            "unknown_class": unknown_class,
                            "method": method,
                            "shots": shots,
                            "support_seed": support_seed,
                            "support_image_ids": draw["support_image_ids"],
                            "query_set_id": query_set_id,
                            "calibration_method": cal["calibration_method"],
                            "calibration_split": "val",
                            "threshold": cal["threshold"],
                            "calibration_metadata": {
                                "uses_unknown_samples": cal["uses_unknown_samples"],
                                "target_known_tpr": cal["target_known_tpr"],
                                "val_known_tpr": cal["val_known_tpr"],
                                "val_known_count": cal["val_known_count"],
                                "val_unknown_count": cal["val_unknown_count"],
                            },
                            "metric_scale": "proportion_0_to_1",
                            "metrics": {
                                "pre_adaptation_base_accuracy": pre_acc,
                                "post_adaptation_base_accuracy": post_acc,
                                "retention_drop": retention_drop,
                                "novel_accuracy": fs_res["metrics"]["novel_accuracy"],
                                "novel_f1": fs_res["metrics"]["novel_f1"],
                                "auroc": os_res["auroc"],
                                "fpr_at_95_tpr": os_res["fpr_at_95_tpr"],
                                "oscr": os_res["oscr"],
                                "unknown_detection_rate": os_res["unknown_detection_rate"],
                                "unknown_false_accept_rate": os_res["unknown_false_accept_rate"],
                                "closed_set_accuracy": os_res["closed_set_accuracy"],
                                "accuracy": os_res["accuracy"],
                                "precision": os_res["precision"],
                                "recall": os_res["recall"],
                                "f1": os_res["f1"],
                                "false_positive_rate": os_res["false_positive_rate"],
                            },
                            "training_configuration": training_configs[method],
                            "adapted_checkpoint": str(adapted_ckpt.resolve()),
                        }
                        if not _is_valid_completed_result(entry, expected_query_set_id=query_set_id):
                            raise ValueError(f"Generated invalid result payload for run key {k}.")
                        run_store[k] = entry
                        newly_executed_runs_count += 1

                    # Flush atomically after each support draw (3 methods)
                    _save_multi_seed_checkpoint(
                        checkpoint_state_path,
                        checkpoint_meta,
                        _ordered_store_values(),
                        completed_role_assignments,
                    )

        expected_for_role = {
            _run_key(role_id, m, s, sd)
            for s in shots_list
            for sd in support_seeds
            for m in methods
        }
        if expected_for_role.issubset(run_store.keys()):
            completed_role_assignments.append(role_id)

        _save_multi_seed_checkpoint(
            checkpoint_state_path,
            checkpoint_meta,
            _ordered_store_values(),
            completed_role_assignments,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    individual_results = _ordered_store_values()
    aggregations = _aggregate_multi_seed_results(individual_results)
    final_summary = {
        "experiment_type": "Multi-seed evaluation",
        "dataset": dataset_root.name,
        "dataset_root": str(dataset_root.resolve()),
        "split_prefix": split_prefix,
        "runs_root": str(runs_root.resolve()),
        "results_dir": str(results_dir.resolve()),
        "checkpoint_file": str(checkpoint_state_path.resolve()),
        "summary_file": str(summary_path.resolve()),
        "environment": env_info,
        "model_seed": model_seed,
        "shots_list": list(shots_list),
        "support_seeds": list(support_seeds),
        "methods": list(methods),
        "calibration_method": "known_tpr_95",
        "metric_scale": "proportion_0_to_1",
        "total_possible_role_assignments": len(all_assignments),
        "evaluated_role_assignments": len(assignments),
        "completed_role_assignments": completed_role_assignments,
        "recovered_runs_count": recovered_runs_count,
        "newly_executed_runs_count": newly_executed_runs_count,
        "role_assignments": assignments,
        "role_query_sets": role_query_sets,
        "training_configurations": training_configs,
        "total_runs": len(individual_results),
        "aggregations": aggregations,
        "individual_results": individual_results,
    }
    atomic_write_text(json.dumps(final_summary, indent=2, allow_nan=False), summary_path)
    return final_summary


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
    if experiment_type == "Multi-seed evaluation":
        return run_multi_seed_evaluation(
            dataset_path=dataset_path,
            configuration=configuration,
        )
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

        avg_f1 = _safe_mean_or_none([d["f1"] for d in domain_results])
        avg_auroc = _safe_mean_or_none([d["auroc"] for d in domain_results])
        avg_fpr95 = _safe_mean_or_none([d["fpr_at_95_tpr"] for d in domain_results])
        avg_oscr = _safe_mean_or_none([d["oscr"] for d in domain_results])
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
