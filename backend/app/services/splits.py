from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageEnhance, ImageFilter

from .training import IMAGE_SUFFIXES, _label_directory, training_data_yaml

DEFAULT_DOMAIN_VARIANTS = (
    "source_clean",
    "dual_energy_shift",
    "low_dose_noise",
    "high_clutter_contrast",
)

DEFAULT_EXCLUSION_MANIFESTS = {
    "xray-baggage": Path(__file__).resolve().with_name("xray_baggage_exclusions.json"),
    "xray_baggage": Path(__file__).resolve().with_name("xray_baggage_exclusions.json"),
}


def resolve_exclusion_manifest_path(
    dataset_root: Path,
    exclude_manifest_path: Path | None = None,
) -> Path | None:
    """Resolve an explicit or dataset-default split exclusion manifest path."""
    if exclude_manifest_path is not None:
        resolved = Path(exclude_manifest_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Exclusion manifest not found: {resolved}")
        return resolved.resolve()
    default_path = DEFAULT_EXCLUSION_MANIFESTS.get(dataset_root.resolve().name.lower())
    if default_path is not None and default_path.is_file():
        return default_path.resolve()
    return None


def _load_split_exclusions(
    dataset_root: Path,
    exclude_manifest_path: Path | None = None,
    exclude_train_filenames: dict[str, str] | list[str] | set[str] | None = None,
) -> tuple[Path | None, dict[tuple[str, str], dict[str, Any]]]:
    """Load exact per-split filename exclusions from a manifest and/or explicit overrides."""
    manifest_source = resolve_exclusion_manifest_path(dataset_root, exclude_manifest_path)
    exclusion_map: dict[tuple[str, str], dict[str, Any]] = {}

    if manifest_source is not None:
        payload = json.loads(manifest_source.read_text(encoding="utf-8"))
        for entry in payload.get("exclusions", []):
            split_name = str(entry.get("split", "train")).strip()
            if split_name != "train":
                raise ValueError(
                    f"Only 'train' split exclusions are supported to retain evaluation data; got '{split_name}'."
                )
            filename = str(entry["filename"]).strip()
            exclusion_map[(split_name, filename)] = {
                "filename": filename,
                "split": split_name,
                "reason": str(entry.get("reason", "Excluded by split exclusion manifest")),
                "counterpart_split": entry.get("counterpart_split"),
                "counterpart_filename": entry.get("counterpart_filename"),
                "class_id": entry.get("class_id"),
                "evidence": entry.get("evidence"),
            }

    if exclude_train_filenames:
        if isinstance(exclude_train_filenames, dict):
            items_iter = exclude_train_filenames.items()
        else:
            items_iter = ((name, "Explicitly excluded from train split") for name in sorted(exclude_train_filenames))
        for filename, reason in items_iter:
            fname = str(filename).strip()
            exclusion_map[("train", fname)] = {
                "filename": fname,
                "split": "train",
                "reason": str(reason),
            }

    return manifest_source, exclusion_map


def _apply_split_exclusions(
    items: list[tuple[Path, Path]],
    split_name: str,
    exclusion_map: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[tuple[Path, Path]], list[dict[str, Any]]]:
    """Deterministically filter configured filenames out of a split and record audit entries."""
    if not exclusion_map:
        return items, []
    kept: list[tuple[Path, Path]] = []
    excluded: list[dict[str, Any]] = []
    for img_path, lbl_path in items:
        entry = exclusion_map.get((split_name, img_path.name))
        if entry is not None:
            record = dict(entry)
            record["image_path"] = str(img_path)
            excluded.append(record)
        else:
            kept.append((img_path, lbl_path))
    return kept, excluded


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for an image or binary file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def compute_bytes_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest for raw bytes."""
    return hashlib.sha256(content).hexdigest()


def atomic_write_text(content: str, path: Path, encoding: str = "utf-8") -> None:
    """Write text atomically via a temporary file in the same directory and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(content, encoding=encoding)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _parse_yolo_label_file(label_path: Path, num_classes: int) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.lstrip("\ufeff").split()
        if not fields:
            continue
        if len(fields) < 5:
            raise ValueError(f"Invalid YOLO annotation in {label_path} line {line_number}.")
        class_id = int(fields[0])
        if not 0 <= class_id < num_classes:
            raise ValueError(f"Class ID {class_id} out of range in {label_path} line {line_number}.")
        cx, cy, w, h = (float(v) for v in fields[1:5])
        boxes.append((class_id, cx, cy, w, h))
    return boxes


def recommend_class_roles(classes: list[str]) -> dict[str, list[str]]:
    """Suggest a balanced base/novel/unknown split for a dataset's class list."""
    if len(classes) < 3:
        raise ValueError(
            "At least 3 classes are required to assign disjoint base, novel, and unknown roles."
        )
    if len(classes) == 5 and classes == ["0", "1", "2", "3", "4"]:
        return {
            "base_classes": ["0", "1", "3"],
            "novel_classes": ["4"],
            "unknown_classes": ["2"],
        }
    return {
        "base_classes": classes[:-2],
        "novel_classes": [classes[-2]],
        "unknown_classes": [classes[-1]],
    }


def generate_class_role_assignments(classes: list[str]) -> list[dict[str, Any]]:
    """
    Generate all ordered disjoint (base, novel, unknown) role assignments where one
    class is designated novel, one class is designated unknown, and the remaining classes
    form the base set (5 * 4 = 20 deterministic assignments for 5 classes).
    """
    if len(classes) < 3:
        raise ValueError("At least 3 classes are required to generate base/novel/unknown role assignments.")
    if len(set(classes)) != len(classes):
        raise ValueError(f"Class list contains duplicate names: {classes}")

    assignments: list[dict[str, Any]] = []
    idx = 0
    for novel_cls in classes:
        for unknown_cls in classes:
            if unknown_cls == novel_cls:
                continue
            idx += 1
            base_classes = [c for c in classes if c not in {novel_cls, unknown_cls}]
            assignments.append({
                "assignment_id": f"r{idx:02d}_n{novel_cls}_u{unknown_cls}",
                "index": idx,
                "base_classes": base_classes,
                "novel_classes": [novel_cls],
                "unknown_classes": [unknown_cls],
                "novel_class": novel_cls,
                "unknown_class": unknown_cls,
            })
    return assignments


def build_fixed_query_set(
    manifest: dict[str, Any],
    max_per_class: int = 120,
) -> dict[str, Any]:
    """
    Build a deterministic, fixed test query set (known base+novel RoIs and unknown RoIs)
    reused identically across all comparison methods and support-set draws.
    """
    known_classes = list(manifest.get("base_classes", [])) + list(manifest.get("novel_classes", []))
    unknown_classes = set(manifest.get("unknown_classes", []))

    k_by_cls: dict[str, list[dict[str, Any]]] = {}
    u_recs: list[dict[str, Any]] = []
    for rec in manifest.get("rois", {}).get("test", []):
        if rec["class_name"] in known_classes:
            k_by_cls.setdefault(rec["class_name"], []).append(rec)
        elif rec["class_name"] in unknown_classes or rec["role"] == "unknown":
            u_recs.append(rec)

    known_records = [r for _, recs in sorted(k_by_cls.items()) for r in recs[:max_per_class]]
    base_records = [r for r in known_records if r.get("role") == "base"]
    unknown_records = u_recs[: max_per_class * max(1, len(unknown_classes))]

    fingerprint_payload = [
        {
            "split": r.get("split"),
            "role": r.get("role"),
            "class_name": r.get("class_name"),
            "image_sha256": r.get("image_sha256"),
            "box_index": r.get("box_index"),
            "bbox_xywhn": r.get("bbox_xywhn"),
        }
        for r in known_records + unknown_records
    ]
    q_hash = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]

    all_eval_records = known_records + unknown_records + list(manifest.get("rois", {}).get("val", []))
    excluded_paths = sorted({str(Path(r["image_path"]).resolve()) for r in all_eval_records})
    excluded_hashes = sorted(
        {r["image_sha256"] for r in all_eval_records if r.get("image_sha256")}
        | set(manifest.get("eval_image_hashes", []))
    )

    return {
        "query_set_id": f"q_{q_hash}",
        "known_records": known_records,
        "base_records": base_records,
        "unknown_records": unknown_records,
        "excluded_source_paths": excluded_paths,
        "excluded_source_hashes": excluded_hashes,
    }


def sample_few_shot_support_draw(
    manifest: dict[str, Any],
    shots: int,
    support_seed: int,
    excluded_source_paths: set[str] | list[str] | None = None,
    excluded_source_hashes: set[str] | list[str] | None = None,
    require_exact_shots: bool = False,
) -> dict[str, Any]:
    """
    Deterministically sample a K-shot support draw strictly from training RoIs while
    preventing any source image path or SHA-256 overlap with query/validation images.
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1; got {shots}.")

    base_classes = list(manifest.get("base_classes", []))
    novel_classes = list(manifest.get("novel_classes", []))
    unknown_classes = set(manifest.get("unknown_classes", []))
    target_classes = base_classes + novel_classes

    blocked_paths = {str(Path(p).resolve()) for p in (excluded_source_paths or [])}
    blocked_hashes = set(excluded_source_hashes or []) | set(manifest.get("eval_image_hashes", []))
    for eval_split in ("val", "test"):
        for r in manifest.get("rois", {}).get(eval_split, []):
            blocked_paths.add(str(Path(r["image_path"]).resolve()))
            if r.get("image_sha256"):
                blocked_hashes.add(r["image_sha256"])

    train_rois = manifest.get("rois", {}).get("train", [])
    eligible_by_class: dict[str, list[tuple[int, dict[str, Any]]]] = {c: [] for c in target_classes}
    for idx, rec in enumerate(train_rois):
        cname = rec.get("class_name")
        if cname not in eligible_by_class:
            continue
        if rec.get("split") != "train" or rec.get("role") not in {"base", "novel"} or cname in unknown_classes:
            continue
        res_path = str(Path(rec["image_path"]).resolve())
        sha = rec.get("image_sha256")
        if res_path in blocked_paths or (sha and sha in blocked_hashes):
            continue
        eligible_by_class[cname].append((idx, rec))

    rng = random.Random(support_seed)
    support_by_class: dict[str, list[dict[str, Any]]] = {}
    support_indices_by_class: dict[str, list[int]] = {}
    support_image_ids: list[dict[str, Any]] = []

    for cname in target_classes:
        candidates = list(eligible_by_class[cname])
        if not candidates:
            raise ValueError(f"No eligible non-query training RoIs available for class '{cname}'.")
        rng.shuffle(candidates)

        # Prefer distinct source images before reusing multiple RoIs from the same image
        chosen: list[tuple[int, dict[str, Any]]] = []
        overflow: list[tuple[int, dict[str, Any]]] = []
        seen_hashes: set[str] = set()
        seen_paths: set[str] = set()
        for idx, rec in candidates:
            res_path = str(Path(rec["image_path"]).resolve())
            sha = rec.get("image_sha256") or ""
            if res_path not in seen_paths and (not sha or sha not in seen_hashes):
                chosen.append((idx, rec))
                seen_paths.add(res_path)
                if sha:
                    seen_hashes.add(sha)
            else:
                overflow.append((idx, rec))
            if len(chosen) == shots:
                break
        if len(chosen) < shots:
            for item in overflow:
                chosen.append(item)
                if len(chosen) == shots:
                    break

        if require_exact_shots and len(chosen) < shots:
            raise ValueError(
                f"Class '{cname}' only has {len(chosen)} eligible training support RoIs for {shots}-shot draw."
            )

        support_indices_by_class[cname] = [idx for idx, _ in chosen]
        support_by_class[cname] = [rec for _, rec in chosen]
        for _, rec in chosen:
            support_image_ids.append({
                "class_name": cname,
                "role": rec.get("role"),
                "filename": Path(rec["image_path"]).name,
                "image_path": rec["image_path"],
                "image_sha256": rec.get("image_sha256"),
                "box_index": rec.get("box_index"),
            })

    return {
        "shots": shots,
        "support_seed": support_seed,
        "support_by_class": support_by_class,
        "support_indices_by_class": support_indices_by_class,
        "support_image_ids": support_image_ids,
    }


def _validate_roles(
    classes: list[str],
    base_classes: list[str],
    novel_classes: list[str],
    unknown_classes: list[str],
) -> None:
    if not base_classes or not novel_classes or not unknown_classes:
        raise ValueError("base_classes, novel_classes, and unknown_classes must all be non-empty.")
    class_set = set(classes)
    for group_name, group in (
        ("base_classes", base_classes),
        ("novel_classes", novel_classes),
        ("unknown_classes", unknown_classes),
    ):
        unknown_names = [name for name in group if name not in class_set]
        if unknown_names:
            raise ValueError(f"{group_name} contains classes not in dataset: {unknown_names}")
        if len(set(group)) != len(group):
            raise ValueError(f"{group_name} contains duplicate class names.")
    b_set, n_set, u_set = set(base_classes), set(novel_classes), set(unknown_classes)
    if b_set & n_set or b_set & u_set or n_set & u_set:
        raise ValueError("base_classes, novel_classes, and unknown_classes must be disjoint.")


def _iter_split_items(info: dict[str, Any], split_name: str) -> list[tuple[Path, Path]]:
    split_value = info.get(split_name)
    if not split_value:
        return []
    split_paths = split_value if isinstance(split_value, list) else [split_value]
    dataset_root = Path(info["path"])
    items: list[tuple[Path, Path]] = []
    for split_path_str in split_paths:
        split_dir = Path(split_path_str)
        labels_root = _label_directory(split_dir, dataset_root)
        for img_path in sorted(split_dir.rglob("*")):
            if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_SUFFIXES):
                continue
            rel = img_path.relative_to(split_dir).with_suffix(".txt")
            lbl_path = labels_root / rel
            if lbl_path.is_file():
                items.append((img_path.resolve(), lbl_path.resolve()))
    return items


def _partition_val_stratified(
    val_items: list[tuple[Path, Path]],
    classes: list[str],
    seed: int,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """
    Deterministically partition validation items into mutually exclusive, stratified
    validation and test sets when the source dataset provides no explicit test split.
    """
    annotated: list[tuple[Path, Path, list[int]]] = []
    class_freq: Counter[int] = Counter()
    for img_path, lbl_path in val_items:
        boxes = _parse_yolo_label_file(lbl_path, len(classes))
        if not boxes:
            continue
        cids = [cid for cid, *_ in boxes]
        for cid in set(cids):
            class_freq[cid] += 1
        annotated.append((img_path, lbl_path, cids))

    if len(annotated) < 2:
        raise ValueError(
            "Dataset has no 'test' split and validation split has fewer than 2 annotated images."
        )

    # Assign each image to its rarest class so minority/novel/unknown classes stay stratified
    buckets: dict[int, list[tuple[Path, Path]]] = {}
    for img_path, lbl_path, cids in annotated:
        rarest_cid = min(cids, key=lambda cid: (class_freq[cid], cid))
        buckets.setdefault(rarest_cid, []).append((img_path, lbl_path))

    rng = random.Random(seed)
    val_out: list[tuple[Path, Path]] = []
    test_out: list[tuple[Path, Path]] = []
    for cid in sorted(buckets):
        bucket = list(buckets[cid])
        if len(bucket) < 2:
            raise ValueError(
                f"Dataset has no 'test' split and validation class '{classes[cid]}' has only "
                f"{len(bucket)} image(s); at least 2 images per class are required for "
                "mutually exclusive val/test partitioning."
            )
        rng.shuffle(bucket)
        mid = max(1, len(bucket) // 2)
        val_out.extend(bucket[:mid])
        test_out.extend(bucket[mid:])

    return val_out, test_out


def _verify_split_isolation(
    split_items: dict[str, list[tuple[Path, Path]]],
) -> dict[str, dict[str, str]]:
    """
    Ensure train, val, and test splits are mutually exclusive by resolved file path
    and SHA-256 image content hash. Returns per-split {path_str: sha256}.
    """
    path_to_split: dict[str, str] = {}
    hash_to_split: dict[str, tuple[str, str]] = {}
    split_hashes: dict[str, dict[str, str]] = {}

    for split_name in ("train", "val", "test"):
        split_hashes[split_name] = {}
        for img_path, _ in split_items.get(split_name, []):
            resolved = str(img_path.resolve())
            if resolved in path_to_split and path_to_split[resolved] != split_name:
                raise ValueError(
                    f"Cross-split image path leakage detected between "
                    f"'{path_to_split[resolved]}' and '{split_name}': {resolved}"
                )
            path_to_split[resolved] = split_name

            digest = compute_file_sha256(img_path)
            if digest in hash_to_split and hash_to_split[digest][0] != split_name:
                prev_split, prev_path = hash_to_split[digest]
                raise ValueError(
                    f"Cross-split duplicate image hash leakage detected between "
                    f"'{prev_split}' ({prev_path}) and '{split_name}' ({resolved})."
                )
            hash_to_split[digest] = (split_name, resolved)
            split_hashes[split_name][resolved] = digest

    return split_hashes


def build_research_split(
    dataset_root: Path,
    output_dir: Path,
    base_classes: list[str] | None = None,
    novel_classes: list[str] | None = None,
    unknown_classes: list[str] | None = None,
    seed: int = 42,
    shots_list: tuple[int, ...] = (1, 5, 10),
    exclude_manifest_path: Path | None = None,
    exclude_train_filenames: dict[str, str] | list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """
    Partition a YOLO dataset into leakage-free base, novel (few-shot), and unknown (open-set)
    splits and generate YOLO configs + RoI crop manifests.
    """
    _, info = training_data_yaml(dataset_root)
    classes: list[str] = info["classes"]

    if base_classes is None or novel_classes is None or unknown_classes is None:
        rec = recommend_class_roles(classes)
        base_classes = base_classes or rec["base_classes"]
        novel_classes = novel_classes or rec["novel_classes"]
        unknown_classes = unknown_classes or rec["unknown_classes"]

    _validate_roles(classes, base_classes, novel_classes, unknown_classes)

    base_set = set(base_classes)
    novel_set = set(novel_classes)
    unknown_set = set(unknown_classes)
    base_id_map = {name: idx for idx, name in enumerate(base_classes)}

    manifest_source, exclusion_map = _load_split_exclusions(
        dataset_root=dataset_root,
        exclude_manifest_path=exclude_manifest_path,
        exclude_train_filenames=exclude_train_filenames,
    )
    raw_train_items = _iter_split_items(info, "train")
    train_items, excluded_records = _apply_split_exclusions(raw_train_items, "train", exclusion_map)
    raw_val_items = _iter_split_items(info, "val")

    if "test" in info:
        eval_source = "test"
        val_items = raw_val_items
        test_items = _iter_split_items(info, "test")
    else:
        eval_source = "val_partitioned"
        val_items, test_items = _partition_val_stratified(raw_val_items, classes, seed=seed)

    split_items = {"train": train_items, "val": val_items, "test": test_items}
    split_hashes = _verify_split_isolation(split_items)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_yolo_dir = output_dir / "base_yolo"
    proposal_yolo_dir = output_dir / "proposal_yolo"

    roi_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_summary: dict[str, dict[str, int]] = {}

    for target_split in ("train", "val", "test"):
        items = split_items[target_split]
        base_img_count = 0
        novel_img_count = 0
        unknown_img_count = 0

        for img_path, lbl_path in items:
            boxes = _parse_yolo_label_file(lbl_path, len(classes))
            if not boxes:
                continue
            box_classes = [classes[cid] for cid, *_ in boxes]
            box_class_set = set(box_classes)

            # Leakage guard: base YOLO datasets only include images with exclusively base objects
            is_pure_base = box_class_set.issubset(base_set)
            if is_pure_base and target_split in {"train", "val"}:
                base_img_count += 1
                _link_or_copy(img_path, base_yolo_dir / "images" / target_split / img_path.name)
                _link_or_copy(img_path, proposal_yolo_dir / "images" / target_split / img_path.name)

                base_lines = [
                    f"{base_id_map[classes[cid]]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                    for cid, cx, cy, w, h in boxes
                ]
                prop_lines = [
                    f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                    for _, cx, cy, w, h in boxes
                ]
                base_lbl = base_yolo_dir / "labels" / target_split / f"{img_path.stem}.txt"
                prop_lbl = proposal_yolo_dir / "labels" / target_split / f"{img_path.stem}.txt"
                base_lbl.parent.mkdir(parents=True, exist_ok=True)
                prop_lbl.parent.mkdir(parents=True, exist_ok=True)
                base_lbl.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
                prop_lbl.write_text("\n".join(prop_lines) + "\n", encoding="utf-8")
            else:
                if box_class_set & novel_set:
                    novel_img_count += 1
                if box_class_set & unknown_set:
                    unknown_img_count += 1

            img_str = str(img_path)
            img_sha = split_hashes[target_split][img_str]
            for box_idx, (cid, cx, cy, w, h) in enumerate(boxes):
                cname = classes[cid]
                if cname in base_set:
                    role = "base"
                elif cname in novel_set:
                    role = "novel"
                elif cname in unknown_set:
                    role = "unknown"
                else:
                    continue
                roi_records[target_split].append({
                    "image_path": img_str,
                    "image_sha256": img_sha,
                    "label_path": str(lbl_path),
                    "box_index": box_idx,
                    "class_name": cname,
                    "role": role,
                    "split": target_split,
                    "bbox_xywhn": [cx, cy, w, h],
                })

        split_summary[target_split] = {
            "total_images": len(items),
            "base_only_images": base_img_count,
            "novel_images": novel_img_count,
            "unknown_images": unknown_img_count,
            "total_rois": len(roi_records[target_split]),
        }

    for yolo_dir, nc_val, names_val in (
        (base_yolo_dir, len(base_classes), base_classes),
        (proposal_yolo_dir, 1, ["threat"]),
    ):
        cfg = {
            "path": str(yolo_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": nc_val,
            "names": names_val,
        }
        (yolo_dir / "data.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    # Deterministic few-shot support indices sampled strictly from train split (base + novel only)
    rng = random.Random(seed)
    support_pools: dict[str, dict[str, list[int]]] = {}
    train_by_class: dict[str, list[int]] = {}
    for idx, rec in enumerate(roi_records["train"]):
        if rec["role"] in {"base", "novel"}:
            train_by_class.setdefault(rec["class_name"], []).append(idx)

    for k in shots_list:
        k_key = str(k)
        support_pools[k_key] = {}
        for cname in base_classes + novel_classes:
            pool = list(train_by_class.get(cname, []))
            rng.shuffle(pool)
            support_pools[k_key][cname] = pool[:k]

    manifest = {
        "dataset_root": str(dataset_root.resolve()),
        "seed": seed,
        "base_classes": base_classes,
        "novel_classes": novel_classes,
        "unknown_classes": unknown_classes,
        "eval_source": eval_source,
        "base_yolo_yaml": str((base_yolo_dir / "data.yaml").resolve()),
        "proposal_yolo_yaml": str((proposal_yolo_dir / "data.yaml").resolve()),
        "split_summary": split_summary,
        "eval_image_hashes": sorted(
            set(split_hashes["val"].values()) | set(split_hashes["test"].values())
        ),
        "exclusion_manifest": str(manifest_source) if manifest_source else None,
        "excluded_images": excluded_records,
        "support_pools": support_pools,
        "rois": roi_records,
    }
    manifest_path = output_dir / "manifest.json"
    atomic_write_text(json.dumps(manifest, indent=2), manifest_path)
    manifest["manifest_path"] = str(manifest_path.resolve())
    return manifest


def apply_xray_domain_shift(image: Image.Image, domain_name: str, seed: int = 42) -> Image.Image:
    """Apply realistic deterministic X-ray scanner distribution shifts to an image."""
    if domain_name == "source_clean":
        return image
    img = image.convert("RGB")
    if domain_name == "dual_energy_shift":
        # Shift dual-energy pseudo-color balance & gamma (simulates different scanner LUT)
        r, g, b = img.split()
        r = r.point(lambda p: min(255, int((p / 255.0) ** 0.85 * 255)))
        g = g.point(lambda p: min(255, int(p * 0.92)))
        b = b.point(lambda p: min(255, int((p / 255.0) ** 1.18 * 255)))
        shifted = Image.merge("RGB", (r, g, b))
        return ImageEnhance.Color(shifted).enhance(1.15)
    if domain_name == "low_dose_noise":
        # Slight conveyor motion blur + reduced sharpness & brightness
        blurred = img.filter(ImageFilter.GaussianBlur(radius=0.85))
        dimmed = ImageEnhance.Brightness(blurred).enhance(0.92)
        return ImageEnhance.Contrast(dimmed).enhance(0.88)
    if domain_name == "high_clutter_contrast":
        # Higher attenuation contrast + darker midtones (denser cargo simulation)
        contrasted = ImageEnhance.Contrast(img).enhance(1.32)
        return ImageEnhance.Brightness(contrasted).enhance(0.86)
    raise ValueError(f"Unsupported domain shift: {domain_name}")
