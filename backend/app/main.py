import csv
import io
import json
import os
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from .database import Base, SessionLocal, engine, get_db
from .models import (
    Dataset,
    Experiment,
    FewShotAdaptation,
    MetaModelRun,
    Scan,
    SystemConfiguration,
    TrainingRun,
)
from .services.experiments import run_research_experiment
from .services.meta_xray import (
    ROI_CROP_MARGIN,
    adapt_few_shot_model,
    calibrate_open_set_threshold,
    crop_box_xyxy,
    evaluate_open_set,
    predict_crop_open_set,
    train_episodic_meta_model,
)
from .services.splits import (
    build_research_split,
    compute_bytes_sha256,
    compute_file_sha256,
    recommend_class_roles,
)
from .services.training import (
    IMAGE_SUFFIXES,
    find_yolo_dataset_yaml,
    training_data_yaml,
    write_training_data_yaml,
    yolo_class_distribution,
)

Base.metadata.create_all(bind=engine)


def _ensure_column(table: str, column: str, ddl: str) -> None:
    existing_cols = {col["name"] for col in inspect(engine).get_columns(table)}
    if column not in existing_cols:
        with engine.begin() as connection:
            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))


_ensure_column("training_runs", "metrics_json", "TEXT NOT NULL DEFAULT '{}'")
_ensure_column("scans", "known_count", "INTEGER NOT NULL DEFAULT 0")
_ensure_column("scans", "novel_count", "INTEGER NOT NULL DEFAULT 0")
_ensure_column("few_shot_adaptations", "method", "TEXT NOT NULL DEFAULT 'meta_prototype'")
_ensure_column("few_shot_adaptations", "adapted_checkpoint", "TEXT")

with SessionLocal() as migration_db:
    for legacy_run in migration_db.query(TrainingRun).filter(TrainingRun.status == "not_started").all():
        legacy_run.status = "blocked"
        legacy_run.logs = "Legacy placeholder record; no training was executed."
    migration_db.commit()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bundled_dataset_root() -> Path | None:
    project_root = _project_root()
    candidates = (
        project_root / "datasets" / "xray-baggage",
        project_root / "data" / "raw" / "xray-baggage-detection-v1",
    )
    return next((path.resolve() for path in candidates if path.is_dir()), None)


def _register_bundled_dataset() -> None:
    dataset_root = _bundled_dataset_root()
    if dataset_root is None:
        return

    with SessionLocal() as db:
        existing = db.query(Dataset).filter(
            Dataset.name == "X-ray Baggage Detection v1"
        ).first()
        if existing is None:
            existing = db.query(Dataset).filter(Dataset.path == str(dataset_root)).first()
        if (
            existing
            and Path(existing.path).resolve() == dataset_root
            and existing.status == "valid"
        ):
            return

        try:
            _, info = training_data_yaml(dataset_root)
            image_count = sum(split["images"] for split in info["split_counts"].values())
            annotation_count = sum(split["annotations"] for split in info["split_counts"].values())
            status = "valid"
        except ValueError:
            image_count = sum(
                path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                for path in dataset_root.rglob("*")
            )
            annotation_count = sum(
                path.is_file() and "labels" in path.parts and path.suffix.lower() == ".txt"
                for path in dataset_root.rglob("*")
            )
            status = "invalid"

        if existing is None:
            existing = Dataset(
                name="X-ray Baggage Detection v1",
                path=str(dataset_root),
                format="YOLO",
            )
            db.add(existing)
        existing.path = str(dataset_root)
        existing.image_count = image_count
        existing.annotation_count = annotation_count
        existing.status = status
        db.commit()


_register_bundled_dataset()

app = FastAPI(title="Meta-XRay API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_loaded_model = None
_loaded_model_path: str | None = None
_loaded_meta_checkpoint: str | None = None
_manual_open_set_threshold: float | None = None

_training_lock = threading.Lock()
_training_cancel = threading.Event()
_active_training_id: int | None = None
_meta_training_lock = threading.Lock()
_active_meta_training_id: int | None = None


def _resolve_active_meta_checkpoint() -> Path | None:
    global _loaded_meta_checkpoint
    if _loaded_meta_checkpoint and Path(_loaded_meta_checkpoint).is_file():
        return Path(_loaded_meta_checkpoint)
    meta_root = _project_root() / "runs" / "meta_xray"
    if meta_root.is_dir():
        adapted = sorted(meta_root.rglob("adapted_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if adapted:
            _loaded_meta_checkpoint = str(adapted[0])
            return adapted[0]
        base = sorted(meta_root.rglob("meta_episodic.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if base:
            _loaded_meta_checkpoint = str(base[0])
            return base[0]
    return None


@app.get("/api/health")
def health():
    return {"status": "operational", "timestamp": datetime.utcnow().isoformat()}


@app.get("/api/system/status")
def system_status():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cuda_available = torch.cuda.is_available()
    except Exception:
        device = "cpu"
        cuda_available = False

    meta_ckpt = _resolve_active_meta_checkpoint()
    meta_info: dict[str, Any] = {"loaded": False, "checkpoint": None}
    if meta_ckpt is not None:
        try:
            import torch
            payload = torch.load(meta_ckpt, map_location="cpu", weights_only=False)
            meta_info = {
                "loaded": True,
                "checkpoint": str(meta_ckpt),
                "base_classes": payload.get("base_classes", []),
                "novel_classes": payload.get("novel_classes", []),
                "threshold": _manual_open_set_threshold
                if _manual_open_set_threshold is not None
                else payload.get("calibrated_threshold", 0.55),
                "calibrated": bool(payload.get("calibration_info", {}).get("calibrated", False)),
            }
        except Exception:
            pass

    return {
        "api": "connected",
        "database": "connected",
        "model": _loaded_model_path if _loaded_model is not None else "NOT LOADED",
        "meta_model": meta_info,
        "device": device,
        "cuda_available": cuda_available,
    }


@app.get("/api/datasets")
def datasets(db: Session = Depends(get_db)):
    _register_bundled_dataset()
    rows = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    response = []
    for r in rows:
        training_ready = False
        training_message = "YOLO data.yaml is required for training."
        classes: list[str] = []
        class_count = 0
        split_counts: dict[str, Any] = {}
        recommended_roles: dict[str, list[str]] | None = None
        try:
            _, info = training_data_yaml(Path(r.path))
            training_ready = True
            training_message = "YOLO dataset configuration validated."
            classes = info["classes"]
            class_count = info["nc"]
            split_counts = info["split_counts"]
            if len(classes) >= 3:
                recommended_roles = recommend_class_roles(classes)
        except ValueError as exc:
            training_message = str(exc)
        response.append({
            "id": r.id, "name": r.name, "path": r.path, "format": r.format,
            "image_count": r.image_count, "annotation_count": r.annotation_count,
            "status": r.status, "created_at": r.created_at.isoformat(),
            "training_ready": training_ready, "training_message": training_message,
            "classes": classes, "nc": class_count, "split_counts": split_counts,
            "recommended_roles": recommended_roles,
        })
    return response


@app.get("/api/datasets/catalog")
def dataset_catalog():
    return [
        {"name": "PIDray", "kind": "Primary research", "format": "PIDray / COCO",
         "official_url": "https://github.com/lzw-lzw/PIDray",
         "uses": ["Base training", "Few-shot experiments", "Open-set experiments", "Object detection"]},
        {"name": "SIXray", "kind": "External generalization", "format": "Dataset-specific",
         "official_url": "https://github.com/MeioJane/SIXray",
         "uses": ["External evaluation", "Domain variation", "Cross-dataset testing"]},
        {"name": "OPIXray", "kind": "Additional external evaluation", "format": "Dataset-specific",
         "official_url": "https://github.com/OPIXray-author/OPIXray",
         "uses": ["External evaluation", "Domain variation", "Cross-dataset testing"]},
    ]


@app.post("/api/datasets/import")
def import_dataset(name: str, path: str, format: str = "unknown", db: Session = Depends(get_db)):
    root = Path(path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise HTTPException(400, "Dataset directory does not exist")
    if format.lower() in {"yolo", "yolov8"}:
        try:
            _, info = training_data_yaml(root)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        image_count = sum(split["images"] for split in info["split_counts"].values())
        annotation_count = sum(split["annotations"] for split in info["split_counts"].values())
        status = "valid"
    else:
        image_count = sum(
            p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in root.rglob("*")
        )
        annotation_count = sum(
            p.is_file() and p.suffix.lower() in {".txt", ".json", ".xml"}
            for p in root.rglob("*")
        )
        status = "valid" if image_count else "missing_images"

    row = db.query(Dataset).filter(Dataset.path == str(root)).first()
    if row is None:
        row = Dataset(name=name, path=str(root), format=format)
        db.add(row)
    row.name = name
    row.format = format
    row.image_count = image_count
    row.annotation_count = annotation_count
    row.status = status
    db.commit()
    db.refresh(row)
    return {"id": row.id, "name": name, "image_count": image_count,
            "annotation_count": annotation_count, "status": status}


@app.post("/api/datasets/validate")
def validate_dataset(path: str):
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise HTTPException(400, "Path does not exist")
    try:
        find_yolo_dataset_yaml(root)
    except ValueError:
        images = sum(
            item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
            for item in root.rglob("*")
        )
        return {
            "valid": bool(images),
            "image_count": images,
            "missing": [] if images else ["No supported images found"],
        }
    try:
        _, info = training_data_yaml(root)
    except ValueError as exc:
        return {"valid": False, "image_count": 0, "missing": [str(exc)]}
    return {
        "valid": True,
        "image_count": sum(split["images"] for split in info["split_counts"].values()),
        "annotation_count": sum(split["annotations"] for split in info["split_counts"].values()),
        "nc": info["nc"],
        "classes": info["classes"],
        "split_counts": info["split_counts"],
        "missing": [],
    }


@app.get("/api/datasets/{dataset_id}/statistics")
def dataset_statistics(dataset_id: int, db: Session = Depends(get_db)):
    row = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not row:
        raise HTTPException(404, "Dataset not found")
    if row.format.lower() not in {"yolo", "yolov8"}:
        return {
            "id": row.id, "name": row.name, "format": row.format,
            "image_count": row.image_count, "annotation_count": row.annotation_count,
            "status": row.status, "class_distribution": {},
        }
    try:
        _, info = training_data_yaml(Path(row.path))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "id": row.id, "name": row.name, "format": row.format,
        "image_count": row.image_count, "annotation_count": row.annotation_count,
        "status": row.status, "nc": info["nc"], "classes": info["classes"],
        "split_counts": info["split_counts"],
        "class_distribution": yolo_class_distribution(info),
    }


class SplitCreateRequest(BaseModel):
    dataset_id: int
    split_name: str | None = None
    base_classes: list[str] | None = None
    novel_classes: list[str] | None = None
    unknown_classes: list[str] | None = None
    seed: int = 42


@app.get("/api/splits")
def list_splits():
    splits_root = _project_root() / "runs" / "splits"
    if not splits_root.is_dir():
        return []
    out = []
    for manifest_file in sorted(splits_root.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            out.append({
                "split_name": manifest_file.parent.name,
                "manifest_path": str(manifest_file.resolve()),
                "dataset_root": data.get("dataset_root"),
                "base_classes": data.get("base_classes", []),
                "novel_classes": data.get("novel_classes", []),
                "unknown_classes": data.get("unknown_classes", []),
                "split_summary": data.get("split_summary", {}),
                "seed": data.get("seed", 42),
            })
        except Exception:
            continue
    return out


@app.post("/api/splits/create")
def create_split(req: SplitCreateRequest, db: Session = Depends(get_db)):
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not dataset:
        raise HTTPException(404, "Dataset not found")
    split_name = req.split_name or f"dataset_{dataset.id}"
    output_dir = _project_root() / "runs" / "splits" / split_name
    try:
        manifest = build_research_split(
            dataset_root=Path(dataset.path),
            output_dir=output_dir,
            base_classes=req.base_classes,
            novel_classes=req.novel_classes,
            unknown_classes=req.unknown_classes,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "split_name": split_name,
        "manifest_path": manifest["manifest_path"],
        "base_classes": manifest["base_classes"],
        "novel_classes": manifest["novel_classes"],
        "unknown_classes": manifest["unknown_classes"],
        "split_summary": manifest["split_summary"],
    }


@app.post("/api/scanner/predict")
async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
        raise HTTPException(415, "Only PNG, JPG, and JPEG files are supported")
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 20 MB")
    started = time.perf_counter()
    detections: list[dict[str, Any]] = []
    known_count = 0
    novel_count = 0
    unknown_count = 0
    meta_ckpt = _resolve_active_meta_checkpoint()

    inference_mode = "none"
    status = "MODEL NOT LOADED"
    message = "Load a trained YOLO or Meta-XRay checkpoint before running inference."

    if _loaded_model is not None or meta_ckpt is not None:
        try:
            suffix = Path(file.filename or "upload.jpg").suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png"}:
                suffix = ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            with Image.open(tmp_path) as pil_img:
                rgb_img = pil_img.convert("RGB")
                img_w, img_h = rgb_img.size

                if _loaded_model is not None:
                    results = _loaded_model.predict(tmp_path, conf=0.25, verbose=False)
                    for result in results:
                        names = result.names
                        for box in result.boxes:
                            cls_id = int(box.cls[0].item())
                            yolo_label = names.get(cls_id, str(cls_id))
                            yolo_conf = float(box.conf[0].item())
                            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                            det_entry: dict[str, Any] = {
                                "label": yolo_label,
                                "confidence": round(yolo_conf, 4),
                                "category": "KNOWN",
                                "unknown_flag": False,
                                "box": [x1, y1, x2, y2],
                                "image_size": [img_w, img_h],
                            }
                            if meta_ckpt is not None:
                                crop = crop_box_xyxy(
                                    rgb_img,
                                    [x1, y1, x2, y2],
                                    margin=ROI_CROP_MARGIN,
                                )
                                os_res = predict_crop_open_set(
                                    meta_ckpt,
                                    crop,
                                    threshold_override=_manual_open_set_threshold,
                                )
                                det_entry.update({
                                    "label": os_res["decision"],
                                    "top_candidate": os_res["top_candidate"],
                                    "category": os_res["category"],
                                    "unknown_flag": os_res["unknown_flag"],
                                    "similarity": os_res["similarity"],
                                    "knownness": os_res["knownness"],
                                    "novelty": os_res["novelty"],
                                    "threshold": os_res["threshold"],
                                })
                            if det_entry["category"] == "UNKNOWN":
                                unknown_count += 1
                            elif det_entry["category"] == "NOVEL":
                                novel_count += 1
                            else:
                                known_count += 1
                            detections.append(det_entry)
                    status = "INFERENCE COMPLETE"
                    if meta_ckpt is not None:
                        inference_mode = "two_stage_detection_and_open_set"
                        message = (
                            "Two-stage inference complete (YOLO supervised bounding-box proposals "
                            "+ Meta-XRay RoI open-set classification; YOLO itself is not meta-learned)."
                        )
                    else:
                        inference_mode = "yolo_detection_only"
                        message = "Detections returned by the loaded YOLO checkpoint."
                else:
                    # Meta-XRay crop classifier only: explicitly report whole-image classification
                    # without fabricating object-detection bounding boxes.
                    assert meta_ckpt is not None
                    os_res = predict_crop_open_set(
                        meta_ckpt,
                        rgb_img,
                        threshold_override=_manual_open_set_threshold,
                    )
                    if os_res["category"] == "UNKNOWN":
                        unknown_count += 1
                    elif os_res["category"] == "NOVEL":
                        novel_count += 1
                    else:
                        known_count += 1
                    detections.append({
                        "label": os_res["decision"],
                        "top_candidate": os_res["top_candidate"],
                        "confidence": os_res["knownness"],
                        "category": os_res["category"],
                        "unknown_flag": os_res["unknown_flag"],
                        "similarity": os_res["similarity"],
                        "knownness": os_res["knownness"],
                        "novelty": os_res["novelty"],
                        "threshold": os_res["threshold"],
                        "box": None,
                        "image_size": [img_w, img_h],
                        "classification_only": True,
                    })
                    inference_mode = "whole_image_open_set_classification_only"
                    status = "CLASSIFICATION ONLY (NO DETECTOR)"
                    message = (
                        "Whole-image Meta-XRay classification only (no YOLO object detector loaded; "
                        "bounding boxes are omitted)."
                    )

            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        except Exception as exc:
            status = "INFERENCE FAILED"
            message = f"Checkpoint inference failed: {exc}"

    model_label = _loaded_model_path or (str(meta_ckpt) if meta_ckpt else None)
    row = Scan(
        filename=file.filename or "upload.jpg",
        status=status,
        detection_count=len(detections),
        known_count=known_count,
        novel_count=novel_count,
        unknown_count=unknown_count,
        model_name=model_label,
        inference_ms=(time.perf_counter() - started) * 1000,
        detections_json=json.dumps(detections),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "scan_id": row.id,
        "status": status,
        "inference_mode": inference_mode,
        "detections": detections,
        "known_count": known_count,
        "novel_count": novel_count,
        "unknown_count": unknown_count,
        "inference_ms": row.inference_ms,
        "message": message,
    }


@app.get("/api/scanner/history")
def scan_history(db: Session = Depends(get_db)):
    rows = db.query(Scan).order_by(Scan.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "filename": r.filename,
            "status": r.status,
            "detection_count": r.detection_count,
            "known_count": r.known_count,
            "novel_count": r.novel_count,
            "unknown_count": r.unknown_count,
            "inference_ms": r.inference_ms,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@app.get("/api/scanner/{scan_id}")
def scan_detail(scan_id: int, db: Session = Depends(get_db)):
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(404, "Scan not found")
    return {
        "id": row.id,
        "filename": row.filename,
        "status": row.status,
        "detections": json.loads(row.detections_json),
        "known_count": row.known_count,
        "novel_count": row.novel_count,
        "unknown_count": row.unknown_count,
        "inference_ms": row.inference_ms,
        "created_at": row.created_at.isoformat(),
    }


@app.get("/api/analytics/overview")
def analytics_overview(db: Session = Depends(get_db)):
    scans = db.query(Scan).all()
    datasets_rows = db.query(Dataset).all()
    completed_exps = db.query(Experiment).filter(Experiment.status == "completed").all()
    adapted_rows = db.query(FewShotAdaptation).filter(FewShotAdaptation.status == "completed").all()

    latest_acc = None
    for exp in reversed(completed_exps):
        m = json.loads(exp.metrics_json or "{}")
        if m.get("f1") is not None:
            latest_acc = m["f1"]
            break

    meta_ckpt = _resolve_active_meta_checkpoint()
    if _loaded_model is not None and meta_ckpt is not None:
        m_status = "YOLO + META-XRAY"
    elif _loaded_model is not None:
        m_status = "YOLO LOADED"
    elif meta_ckpt is not None:
        m_status = "META-XRAY LOADED"
    else:
        m_status = "NOT LOADED"

    return {
        "images_processed": len(scans),
        "detected_objects": sum(s.detection_count for s in scans),
        "known_detections": sum(s.known_count for s in scans),
        "novel_classes": len({a.novel_class for a in adapted_rows}),
        "novel_detections": sum(s.novel_count for s in scans),
        "unknown_detections": sum(s.unknown_count for s in scans),
        "model_accuracy": latest_acc,
        "model_status": m_status,
        "dataset_count": len(datasets_rows),
        "recent_scans": [
            {
                "id": s.id,
                "filename": s.filename,
                "status": s.status,
                "detection_count": s.detection_count,
                "unknown_count": s.unknown_count,
                "created_at": s.created_at.isoformat(),
            }
            for s in sorted(scans, key=lambda x: x.created_at, reverse=True)[:5]
        ],
    }


class TrainingRequest(BaseModel):
    dataset_id: int
    architecture: str = "YOLOv8n"
    epochs: int = Field(default=100, ge=1, le=1000)
    batch_size: int = Field(default=16, ge=1, le=256)
    image_size: int = Field(default=640, ge=32, le=2048)
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    pretrained_checkpoint: str | None = None


class MetaTrainingRequest(BaseModel):
    dataset_id: int
    split_name: str | None = None
    backbone: str = "resnet18"
    episodes: int = Field(default=80, ge=5, le=2000)
    k_shot: int = Field(default=5, ge=1, le=20)
    q_query: int = Field(default=4, ge=1, le=20)
    learning_rate: float = Field(default=0.0005, gt=0, le=0.1)
    use_pretrained: bool = True
    seed: int = 42
    max_per_class: int = Field(default=250, ge=10, le=2000)
    base_classes: list[str] | None = None
    novel_classes: list[str] | None = None
    unknown_classes: list[str] | None = None


class FewShotRequest(BaseModel):
    base_model: str = ""
    novel_class: str
    shots: int = 5
    support_count: int = 0
    method: str = "meta_prototype"
    split_name: str | None = None
    seed: int = 42


class ExperimentRequest(BaseModel):
    name: str
    experiment_type: str
    dataset_id: int | None = None
    model_name: str | None = None
    configuration: dict = {}


class ConfigRequest(BaseModel):
    key: str
    value: str


class ModelLoadRequest(BaseModel):
    checkpoint: str


@app.post("/api/models/load")
def load_model(req: ModelLoadRequest):
    global _loaded_model, _loaded_model_path
    checkpoint = Path(req.checkpoint)
    if not checkpoint.is_file():
        raise HTTPException(404, "Checkpoint file does not exist")
    if checkpoint.suffix.lower() != ".pt":
        raise HTTPException(422, "Checkpoint must be a .pt YOLO file")
    try:
        from ultralytics import YOLO
        _loaded_model = YOLO(str(checkpoint))
        _loaded_model_path = str(checkpoint)
    except Exception as exc:
        _loaded_model = None
        _loaded_model_path = None
        raise HTTPException(500, f"Failed to load checkpoint: {exc}")
    return {"status": "loaded", "checkpoint": str(checkpoint)}


@app.get("/api/models")
def models(db: Session = Depends(get_db)):
    runs = db.query(TrainingRun).filter(TrainingRun.status != "blocked").order_by(TrainingRun.created_at.desc()).all()
    response = []
    for run in runs:
        best_checkpoint, last_checkpoint = _training_checkpoint_paths(run)
        response.append({
            "id": run.id,
            "name": run.architecture,
            "status": run.status,
            "checkpoint": best_checkpoint or last_checkpoint,
            "best_checkpoint": best_checkpoint,
            "last_checkpoint": last_checkpoint,
            "created_at": run.created_at.isoformat(),
        })
    return response


def _training_checkpoint_paths(run: TrainingRun) -> tuple[str | None, str | None]:
    if run.checkpoint:
        weights_dir = Path(run.checkpoint).parent
    else:
        output_root = _project_root() / "runs" / "detect"
        weights_dir = output_root / f"train_{run.id}" / "weights"
    best_checkpoint = weights_dir / "best.pt"
    last_checkpoint = weights_dir / "last.pt"
    return (
        str(best_checkpoint) if best_checkpoint.is_file() else None,
        str(last_checkpoint) if last_checkpoint.is_file() else None,
    )


def _update_training(run_id: int, **values):
    with SessionLocal() as db:
        run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        if run:
            for key, value in values.items():
                setattr(run, key, value)
            db.commit()


def _run_yolo_training(
    run_id: int,
    dataset_yaml: str,
    architecture: str,
    epochs: int,
    batch_size: int,
    image_size: int,
    learning_rate: float,
    pretrained_checkpoint: str | None,
):
    global _active_training_id
    try:
        from ultralytics import YOLO
        import torch

        weights = pretrained_checkpoint or {
            "YOLOv8n": "yolov8n.pt",
            "YOLOv8s": "yolov8s.pt",
            "YOLOv11n": "yolo11n.pt",
        }[architecture]
        model = YOLO(weights)
        with SessionLocal() as db:
            run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if not run:
                return
            output_root = _project_root() / "runs" / "detect"
            run_name = f"train_{run_id}"
            normalized_dataset_yaml = write_training_data_yaml(
                Path(dataset_yaml),
                output_root / "configs" / f"dataset_{run_id}.yaml",
            )
            run.status = "running"
            run.logs = f"Starting {architecture} training on {dataset_yaml}\n"
            db.commit()
        if _training_cancel.is_set():
            _update_training(run_id, status="stopped", logs="Training stopped before the first epoch.\n")
            return

        def epoch_complete(trainer):
            epoch = int(trainer.epoch) + 1
            total = int(trainer.epochs)
            metrics = getattr(trainer, "metrics", {}) or {}
            epoch_metrics = {}
            if getattr(trainer, "tloss", None) is not None:
                epoch_metrics.update(trainer.label_loss_items(trainer.tloss, prefix="train"))
            for key, value in metrics.items():
                try:
                    epoch_metrics[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
            summary = ", ".join(
                f"{key}={value:.4f}" for key, value in epoch_metrics.items()
            )
            with SessionLocal() as db:
                run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
                if not run:
                    trainer.stop = True
                    return
                if _training_cancel.is_set():
                    run.status = "stopping"
                    trainer.stop = True
                previous = run.logs
                run.progress = min(99.0, epoch / total * 100)
                run.logs = f"{previous}Epoch {epoch}/{total}" + (f" — {summary}" if summary else "") + "\n"
                run.metrics_json = json.dumps(epoch_metrics)
                db.commit()

        model.add_callback("on_fit_epoch_end", epoch_complete)
        result = model.train(
            data=str(normalized_dataset_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=image_size,
            lr0=learning_rate,
            project=str(output_root),
            name=run_name,
            exist_ok=True,
            device="0" if torch.cuda.is_available() else "cpu",
            workers=0 if os.name == "nt" else 4,
            plots=True,
            save=True,
        )
        save_dir = Path(model.trainer.save_dir)
        best_checkpoint = save_dir / "weights" / "best.pt"
        last_checkpoint = save_dir / "weights" / "last.pt"
        if not best_checkpoint.is_file() or not last_checkpoint.is_file():
            raise RuntimeError(
                "Training ended without both best.pt and last.pt checkpoints."
            )
        metric_values = {}
        if getattr(model.trainer, "tloss", None) is not None:
            metric_values.update(
                model.trainer.label_loss_items(model.trainer.tloss, prefix="train")
            )
        for metrics in (
            getattr(model.trainer, "metrics", {}) or {},
            getattr(result, "results_dict", {}) or {},
        ):
            for key, value in metrics.items():
                try:
                    metric_values[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
        with SessionLocal() as db:
            run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if run:
                was_stopped = _training_cancel.is_set()
                run.status = "stopped" if was_stopped else "completed"
                run.progress = 100 if not was_stopped else run.progress
                run.checkpoint = str(best_checkpoint)
                run.metrics_json = json.dumps(metric_values)
                run.logs += (
                    f"Training {'stopped' if was_stopped else 'completed'}.\n"
                    f"Output: {save_dir}\n"
                    + (f"Final metrics: {json.dumps(metric_values)}\n" if metric_values else "")
                    + f"Best checkpoint: {best_checkpoint}\n"
                    + f"Last checkpoint: {last_checkpoint}\n"
                )
                db.commit()
    except Exception as exc:
        with SessionLocal() as db:
            run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if run:
                run.status = "failed"
                run.logs = f"{run.logs}Training failed: {exc}\n"
                db.commit()
    finally:
        with _training_lock:
            if _active_training_id == run_id:
                _training_cancel.clear()
                _active_training_id = None


@app.post("/api/models/train")
def start_training(req: TrainingRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    global _active_training_id
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not dataset:
        raise HTTPException(404, "Dataset not found")
    try:
        dataset_yaml, _ = training_data_yaml(Path(dataset.path))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if req.architecture not in {"YOLOv8n", "YOLOv8s", "YOLOv11n"}:
        raise HTTPException(422, "Unsupported YOLO architecture")
    if req.pretrained_checkpoint and not Path(req.pretrained_checkpoint).is_file():
        raise HTTPException(404, "Pretrained checkpoint file does not exist")

    with _training_lock:
        if _active_training_id is not None:
            raise HTTPException(409, "A training run is already active")
        run = TrainingRun(
            dataset_id=req.dataset_id,
            architecture=req.architecture,
            epochs=req.epochs,
            batch_size=req.batch_size,
            image_size=req.image_size,
            learning_rate=req.learning_rate,
            status="queued",
            progress=0,
            logs="Training job queued.\n",
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        _active_training_id = run.id
        _training_cancel.clear()
        background_tasks.add_task(
            _run_yolo_training,
            run.id,
            str(dataset_yaml),
            req.architecture,
            req.epochs,
            req.batch_size,
            req.image_size,
            req.learning_rate,
            req.pretrained_checkpoint,
        )
    return {"id": run.id, "status": run.status, "message": "Training job queued."}


@app.get("/api/models/train/status")
def training_status(run_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(TrainingRun).filter(TrainingRun.status != "blocked").order_by(TrainingRun.created_at.desc())
    run = query.filter(TrainingRun.id == run_id).first() if run_id else query.first()
    if not run:
        return {"id": None, "status": "idle", "progress": 0, "logs": [], "metrics": {}}
    best_checkpoint, last_checkpoint = _training_checkpoint_paths(run)
    return {
        "id": run.id,
        "status": run.status,
        "progress": run.progress,
        "logs": run.logs.splitlines(),
        "metrics": json.loads(run.metrics_json or "{}"),
        "architecture": run.architecture,
        "checkpoint": run.checkpoint,
        "best_checkpoint": best_checkpoint,
        "last_checkpoint": last_checkpoint,
    }


@app.post("/api/models/train/stop")
def stop_training():
    with _training_lock:
        if _active_training_id is None:
            return {"status": "idle", "message": "No active training run."}
        _training_cancel.set()
        _update_training(_active_training_id, status="stopping")
        return {"status": "stopping", "id": _active_training_id}


def _run_meta_training_task(run_id: int, req_data: dict[str, Any], dataset_path: Path) -> None:
    global _active_meta_training_id, _loaded_meta_checkpoint
    try:
        split_name = req_data["split_name"]
        split_dir = _project_root() / "runs" / "splits" / split_name
        manifest_path = split_dir / "manifest.json"
        if not manifest_path.is_file():
            build_research_split(
                dataset_root=dataset_path,
                output_dir=split_dir,
                base_classes=req_data.get("base_classes"),
                novel_classes=req_data.get("novel_classes"),
                unknown_classes=req_data.get("unknown_classes"),
                seed=req_data["seed"],
            )

        ckpt_path = _project_root() / "runs" / "meta_xray" / split_name / f"meta_{req_data['backbone']}_run{run_id}.pt"
        with SessionLocal() as db:
            run = db.query(MetaModelRun).filter(MetaModelRun.id == run_id).first()
            if run:
                run.status = "running"
                run.logs = f"Starting episodic {req_data['backbone']} meta-training ({req_data['episodes']} episodes)...\n"
                db.commit()

        def on_step(ep: int, total: int, step_metrics: dict[str, float]) -> None:
            with SessionLocal() as db:
                run = db.query(MetaModelRun).filter(MetaModelRun.id == run_id).first()
                if run:
                    run.progress = min(99.0, ep / total * 100.0)
                    run.logs += f"Episode {ep}/{total} — loss={step_metrics['loss']:.4f}, acc={step_metrics['train_acc']:.4f}\n"
                    run.metrics_json = json.dumps(step_metrics)
                    db.commit()

        res = train_episodic_meta_model(
            manifest_path=manifest_path,
            checkpoint_path=ckpt_path,
            backbone_name=req_data["backbone"],
            episodes=req_data["episodes"],
            k_shot=req_data["k_shot"],
            q_query=req_data["q_query"],
            learning_rate=req_data["learning_rate"],
            use_pretrained=req_data["use_pretrained"],
            seed=req_data["seed"],
            max_per_class=req_data["max_per_class"],
            progress_cb=on_step,
        )
        _loaded_meta_checkpoint = str(ckpt_path.resolve())
        with SessionLocal() as db:
            run = db.query(MetaModelRun).filter(MetaModelRun.id == run_id).first()
            if run:
                run.status = "completed"
                run.progress = 100.0
                run.checkpoint = str(ckpt_path.resolve())
                run.metrics_json = json.dumps(res["val_metrics"])
                run.logs += f"Meta-training complete. Val accuracy={res['val_metrics'].get('accuracy')}\n"
                db.commit()
    except Exception as exc:
        with SessionLocal() as db:
            run = db.query(MetaModelRun).filter(MetaModelRun.id == run_id).first()
            if run:
                run.status = "failed"
                run.logs += f"Meta-training failed: {exc}\n"
                db.commit()
    finally:
        with _meta_training_lock:
            if _active_meta_training_id == run_id:
                _active_meta_training_id = None


@app.post("/api/meta-models/train")
def start_meta_training(req: MetaTrainingRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    global _active_meta_training_id
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not dataset:
        raise HTTPException(404, "Dataset not found")
    if req.backbone not in {"resnet18", "lightconv"}:
        raise HTTPException(422, "backbone must be 'resnet18' or 'lightconv'")

    split_name = req.split_name or f"dataset_{dataset.id}"
    with _meta_training_lock:
        if _active_meta_training_id is not None:
            raise HTTPException(409, "A meta-learning training run is already active")
        run = MetaModelRun(
            dataset_id=req.dataset_id,
            split_name=split_name,
            backbone=req.backbone,
            episodes=req.episodes,
            k_shot=req.k_shot,
            status="queued",
            progress=0.0,
            logs="Episodic meta-training queued.\n",
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        _active_meta_training_id = run.id
        background_tasks.add_task(
            _run_meta_training_task,
            run.id,
            {
                "split_name": split_name,
                "backbone": req.backbone,
                "episodes": req.episodes,
                "k_shot": req.k_shot,
                "q_query": req.q_query,
                "learning_rate": req.learning_rate,
                "use_pretrained": req.use_pretrained,
                "seed": req.seed,
                "max_per_class": req.max_per_class,
                "base_classes": req.base_classes,
                "novel_classes": req.novel_classes,
                "unknown_classes": req.unknown_classes,
            },
            Path(dataset.path),
        )
    return {"id": run.id, "status": run.status, "split_name": split_name}


@app.get("/api/meta-models/status")
def meta_training_status(run_id: int | None = None, db: Session = Depends(get_db)):
    q = db.query(MetaModelRun).order_by(MetaModelRun.created_at.desc())
    run = q.filter(MetaModelRun.id == run_id).first() if run_id else q.first()
    if not run:
        return {"id": None, "status": "idle", "progress": 0, "logs": [], "metrics": {}}
    return {
        "id": run.id,
        "status": run.status,
        "split_name": run.split_name,
        "backbone": run.backbone,
        "progress": run.progress,
        "checkpoint": run.checkpoint,
        "logs": run.logs.splitlines(),
        "metrics": json.loads(run.metrics_json or "{}"),
    }


@app.get("/api/meta-models")
def list_meta_models(db: Session = Depends(get_db)):
    rows = db.query(MetaModelRun).order_by(MetaModelRun.created_at.desc()).all()
    checkpoints: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows:
        if r.checkpoint and Path(r.checkpoint).is_file():
            seen.add(str(Path(r.checkpoint).resolve()))
            checkpoints.append({
                "id": r.id,
                "name": f"{r.backbone} ({r.split_name})",
                "split_name": r.split_name,
                "status": r.status,
                "checkpoint": r.checkpoint,
                "metrics": json.loads(r.metrics_json or "{}"),
                "created_at": r.created_at.isoformat(),
            })
    meta_root = _project_root() / "runs" / "meta_xray"
    if meta_root.is_dir():
        for pt in sorted(meta_root.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            resolved = str(pt.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            checkpoints.append({
                "id": None,
                "name": f"{pt.stem} ({pt.parent.name})",
                "split_name": pt.parent.name,
                "status": "completed",
                "checkpoint": resolved,
                "metrics": {},
                "created_at": datetime.fromtimestamp(pt.stat().st_mtime).isoformat(),
            })
    return checkpoints


@app.post("/api/meta-models/load")
def load_meta_model(req: ModelLoadRequest):
    global _loaded_meta_checkpoint
    ckpt = Path(req.checkpoint)
    if not ckpt.is_file() or ckpt.suffix.lower() != ".pt":
        raise HTTPException(404, "Meta-XRay checkpoint .pt file does not exist")
    import torch
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "prototypes" not in payload or "state_dict" not in payload:
        raise HTTPException(422, "Invalid Meta-XRay checkpoint format")
    _loaded_meta_checkpoint = str(ckpt.resolve())
    return {
        "status": "loaded",
        "checkpoint": _loaded_meta_checkpoint,
        "base_classes": payload.get("base_classes", []),
        "novel_classes": payload.get("novel_classes", []),
        "calibrated_threshold": payload.get("calibrated_threshold", 0.55),
    }


def _resolve_split_manifest(split_name: str | None) -> Path | None:
    splits_root = _project_root() / "runs" / "splits"
    if split_name:
        cand = splits_root / split_name / "manifest.json"
        if cand.is_file():
            return cand
    if splits_root.is_dir():
        manifests = sorted(splits_root.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if manifests:
            return manifests[0]
    return None


@app.post("/api/few-shot/adapt")
async def adapt_few_shot(req: FewShotRequest, db: Session = Depends(get_db)):
    global _loaded_meta_checkpoint
    if req.shots not in {1, 5, 10}:
        raise HTTPException(422, "shots must be 1, 5, or 10")
    if req.method not in {"meta_prototype", "meta_finetune", "conventional_finetune"}:
        raise HTTPException(422, "Invalid adaptation method")

    base_ckpt = Path(req.base_model) if req.base_model else _resolve_active_meta_checkpoint()
    manifest_path = _resolve_split_manifest(req.split_name)

    if base_ckpt is None or not base_ckpt.is_file():
        # Auto-bootstrap from bundled dataset split if one exists or can be built
        bundled = _bundled_dataset_root()
        if bundled is not None and manifest_path is None:
            split_dir = _project_root() / "runs" / "splits" / "default"
            manifest_info = build_research_split(bundled, split_dir, seed=req.seed)
            manifest_path = Path(manifest_info["manifest_path"])
        if manifest_path is not None:
            split_name = manifest_path.parent.name
            auto_ckpt = _project_root() / "runs" / "meta_xray" / split_name / "meta_episodic.pt"
            if not auto_ckpt.is_file():
                train_episodic_meta_model(manifest_path, auto_ckpt, episodes=60, seed=req.seed)
            base_ckpt = auto_ckpt

    if base_ckpt is None or not base_ckpt.is_file():
        raise HTTPException(400, "No Meta-XRay base checkpoint available. Train a meta-model first.")

    split_tag = manifest_path.parent.name if manifest_path else "custom"
    adapted_path = _project_root() / "runs" / "meta_xray" / split_tag / f"adapted_{req.novel_class}_{req.shots}shot_{req.method}.pt"

    try:
        res = adapt_few_shot_model(
            base_checkpoint=base_ckpt,
            manifest_path=manifest_path,
            novel_class=req.novel_class,
            shots=req.shots,
            adapted_checkpoint_path=adapted_path,
            method=req.method,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    _loaded_meta_checkpoint = res["adapted_checkpoint"]
    row = FewShotAdaptation(
        base_model=str(base_ckpt),
        novel_class=req.novel_class,
        shots=req.shots,
        support_count=res["support_count"],
        method=req.method,
        adapted_checkpoint=res["adapted_checkpoint"],
        status="completed",
        metrics_json=json.dumps(res["metrics"]),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "id": row.id,
        "status": row.status,
        "shots": row.shots,
        "support_count": row.support_count,
        "method": req.method,
        "adapted_checkpoint": res["adapted_checkpoint"],
        "metrics": res["metrics"],
        "message": f"Adapted '{req.novel_class}' with {res['support_count']} shots ({req.method}).",
    }


@app.post("/api/few-shot/adapt-upload")
async def adapt_few_shot_upload(
    novel_class: str = Form(...),
    shots: int = Form(5),
    base_model: str = Form(""),
    method: str = Form("meta_prototype"),
    split_name: str = Form(""),
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    global _loaded_meta_checkpoint
    if shots not in {1, 5, 10}:
        raise HTTPException(422, "shots must be 1, 5, or 10")
    if not files:
        raise HTTPException(400, "At least one support image is required")

    base_ckpt = Path(base_model) if base_model else _resolve_active_meta_checkpoint()
    manifest_path = _resolve_split_manifest(split_name or None)
    if base_ckpt is None or not base_ckpt.is_file():
        raise HTTPException(400, "No Meta-XRay base checkpoint loaded or selected.")

    eval_hashes: set[str] = set()
    if manifest_path is not None and manifest_path.is_file():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        eval_hashes.update(manifest_data.get("eval_image_hashes", []))
        if not eval_hashes:
            for sp_key in ("val", "test"):
                for rec in manifest_data.get("rois", {}).get(sp_key, []):
                    p = Path(rec["image_path"])
                    if p.is_file():
                        eval_hashes.add(compute_file_sha256(p))

    support_dir = _project_root() / "runs" / "support" / novel_class
    support_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for idx, f in enumerate(files[:shots]):
        content = await f.read()
        if eval_hashes and compute_bytes_sha256(content) in eval_hashes:
            raise HTTPException(
                400,
                f"Uploaded support image '{f.filename or idx}' duplicates a validation or test image "
                "and cannot be used for few-shot adaptation.",
            )
        suffix = Path(f.filename or f"shot_{idx}.jpg").suffix.lower() or ".jpg"
        dest = support_dir / f"shot_{int(time.time())}_{idx}{suffix}"
        dest.write_bytes(content)
        saved_paths.append(dest)

    split_tag = manifest_path.parent.name if manifest_path else "uploaded"
    adapted_path = _project_root() / "runs" / "meta_xray" / split_tag / f"adapted_{novel_class}_{shots}shot_upload.pt"
    res = adapt_few_shot_model(
        base_checkpoint=base_ckpt,
        manifest_path=manifest_path,
        novel_class=novel_class,
        shots=shots,
        adapted_checkpoint_path=adapted_path,
        method=method,
        support_image_paths=saved_paths,
    )
    _loaded_meta_checkpoint = res["adapted_checkpoint"]
    row = FewShotAdaptation(
        base_model=str(base_ckpt),
        novel_class=novel_class,
        shots=shots,
        support_count=len(saved_paths),
        method=method,
        adapted_checkpoint=res["adapted_checkpoint"],
        status="completed",
        metrics_json=json.dumps(res["metrics"]),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "id": row.id,
        "status": row.status,
        "shots": shots,
        "support_count": len(saved_paths),
        "adapted_checkpoint": res["adapted_checkpoint"],
        "metrics": res["metrics"],
        "message": f"Adapted '{novel_class}' from {len(saved_paths)} uploaded support image(s).",
    }


@app.get("/api/few-shot/results")
def few_shot_results(db: Session = Depends(get_db)):
    rows = db.query(FewShotAdaptation).order_by(FewShotAdaptation.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "base_model": r.base_model,
            "novel_class": r.novel_class,
            "shots": r.shots,
            "support_count": r.support_count,
            "method": r.method,
            "adapted_checkpoint": r.adapted_checkpoint,
            "status": r.status,
            "metrics": json.loads(r.metrics_json or "{}"),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@app.post("/api/open-set/predict")
async def open_set_predict(
    file: UploadFile = File(...),
    threshold: float | None = None,
):
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(415, "Only PNG, JPG, and JPEG files are supported")
    ckpt = _resolve_active_meta_checkpoint()
    if ckpt is None:
        return {
            "status": "not_calibrated",
            "decision": "UNKNOWN",
            "message": "No Meta-XRay checkpoint is loaded. Train or load a Meta-XRay model first.",
            "similarity": None,
            "novelty": None,
            "threshold": None,
        }
    content = await file.read()
    with Image.open(io.BytesIO(content)) as img:
        res = predict_crop_open_set(
            ckpt,
            img.convert("RGB"),
            threshold_override=threshold if threshold is not None else _manual_open_set_threshold,
        )
    res["status"] = "evaluated"
    res["checkpoint"] = str(ckpt)
    return res


@app.post("/api/open-set/calibrate")
def calibrate_open_set(
    threshold: float | None = None,
    auto: bool = False,
    checkpoint: str | None = None,
    split_name: str | None = None,
    calibration_method: str = "known_tpr_95",
):
    global _manual_open_set_threshold
    if threshold is not None and not 0 <= threshold <= 1:
        raise HTTPException(422, "threshold must be between 0 and 1")

    ckpt = Path(checkpoint) if checkpoint else _resolve_active_meta_checkpoint()
    manifest_path = _resolve_split_manifest(split_name)

    if auto and ckpt is not None and ckpt.is_file() and manifest_path is not None:
        try:
            cal = calibrate_open_set_threshold(
                checkpoint_path=ckpt,
                manifest_path=manifest_path,
                threshold=None,
                save_calibration=True,
                calibration_method=calibration_method,
            )
            eval_res = evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=manifest_path,
                threshold=cal["threshold"],
            )
            _manual_open_set_threshold = None
            return {
                "status": "calibrated",
                "threshold": cal["threshold"],
                "calibration_split": cal["calibration_split"],
                "calibration_method": cal["calibration_method"],
                "uses_unknown_samples": cal["uses_unknown_samples"],
                "metrics": eval_res,
                "message": (
                    f"Threshold calibrated on validation split to {cal['threshold']:.3f} via {cal['calibration_method']} "
                    f"(AUROC={eval_res['auroc']}, FPR@95TPR={eval_res['fpr_at_95_tpr']}, OSCR={eval_res['oscr']})."
                ),
            }
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    if threshold is None:
        threshold = 0.55
    _manual_open_set_threshold = threshold
    if ckpt is not None and ckpt.is_file() and manifest_path is not None:
        try:
            eval_res = evaluate_open_set(
                checkpoint_path=ckpt,
                manifest_path=manifest_path,
                threshold=threshold,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "status": "threshold_evaluated",
            "threshold": threshold,
            "metrics": eval_res,
            "warning": f"Manual threshold {threshold:.2f} evaluated on test split (AUROC={eval_res['auroc']}, UDR={eval_res['unknown_detection_rate']}); frozen checkpoint calibration was not overwritten.",
        }
    return {
        "status": "threshold_set_unvalidated",
        "threshold": threshold,
        "warning": "Threshold saved; run calibration with a Meta-XRay checkpoint and split for validation calibration.",
    }


@app.post("/api/open-set/evaluate")
def evaluate_open_set_endpoint(
    checkpoint: str | None = None,
    split_name: str | None = None,
    threshold: float | None = None,
    domain: str = "source_clean",
):
    ckpt = Path(checkpoint) if checkpoint else _resolve_active_meta_checkpoint()
    manifest_path = _resolve_split_manifest(split_name)
    if ckpt is None or not ckpt.is_file():
        raise HTTPException(400, "No Meta-XRay checkpoint available.")
    if manifest_path is None:
        raise HTTPException(400, "No research split manifest available.")
    try:
        return evaluate_open_set(
            checkpoint_path=ckpt,
            manifest_path=manifest_path,
            threshold=threshold,
            domain_name=domain,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/experiments")
def create_experiment(req: ExperimentRequest, db: Session = Depends(get_db)):
    row = Experiment(
        name=req.name,
        experiment_type=req.experiment_type,
        dataset_id=req.dataset_id,
        model_name=req.model_name,
        configuration_json=json.dumps(req.configuration),
        status="created",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "name": row.name, "status": row.status}


@app.get("/api/experiments")
def list_experiments(db: Session = Depends(get_db)):
    rows = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "name": r.name,
            "experiment_type": r.experiment_type,
            "status": r.status,
            "dataset_id": r.dataset_id,
            "model_name": r.model_name,
            "configuration": json.loads(r.configuration_json or "{}"),
            "metrics": json.loads(r.metrics_json or "{}"),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: int, db: Session = Depends(get_db)):
    row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not row:
        raise HTTPException(404, "Experiment not found")
    return {
        "id": row.id,
        "name": row.name,
        "experiment_type": row.experiment_type,
        "status": row.status,
        "dataset_id": row.dataset_id,
        "model_name": row.model_name,
        "configuration": json.loads(row.configuration_json or "{}"),
        "metrics": json.loads(row.metrics_json or "{}"),
    }


def _execute_experiment_job(experiment_id: int) -> None:
    global _loaded_meta_checkpoint
    with SessionLocal() as db:
        row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not row:
            return
        row.status = "running"
        db.commit()
        config = json.loads(row.configuration_json or "{}")
        if row.dataset_id:
            ds = db.query(Dataset).filter(Dataset.id == row.dataset_id).first()
        else:
            ds = db.query(Dataset).filter(Dataset.status == "valid").order_by(Dataset.id.asc()).first()
        if not ds:
            row.status = "failed"
            row.metrics_json = json.dumps({"error": "No valid dataset available"})
            db.commit()
            return
        config["dataset_id"] = ds.id
        ext_path: Path | None = None
        if config.get("external_dataset_id"):
            ext_ds = db.query(Dataset).filter(Dataset.id == int(config["external_dataset_id"])).first()
            if ext_ds:
                ext_path = Path(ext_ds.path)
        exp_type = row.experiment_type
        model_name = row.model_name
        ds_path = Path(ds.path)

    try:
        metrics = run_research_experiment(
            experiment_id=experiment_id,
            experiment_type=exp_type,
            dataset_path=ds_path,
            model_name=model_name,
            configuration=config,
            external_dataset_path=ext_path,
        )
        if metrics.get("adapted_checkpoint"):
            _loaded_meta_checkpoint = metrics["adapted_checkpoint"]
        elif metrics.get("meta_checkpoint"):
            _loaded_meta_checkpoint = metrics["meta_checkpoint"]
        with SessionLocal() as db:
            row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
            if row:
                row.status = "completed"
                row.metrics_json = json.dumps(metrics)
                db.commit()
    except Exception as exc:
        with SessionLocal() as db:
            row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
            if row:
                row.status = "failed"
                row.metrics_json = json.dumps({"error": str(exc)})
                db.commit()


@app.post("/api/experiments/{experiment_id}/run")
def run_experiment(
    experiment_id: int,
    background_tasks: BackgroundTasks,
    sync: bool = False,
    db: Session = Depends(get_db),
):
    row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not row:
        raise HTTPException(404, "Experiment not found")
    if sync:
        db.commit()
        db.close()
        _execute_experiment_job(experiment_id)
        with SessionLocal() as fresh_db:
            updated = fresh_db.query(Experiment).filter(Experiment.id == experiment_id).first()
            return {
                "id": updated.id,
                "status": updated.status,
                "metrics": json.loads(updated.metrics_json or "{}"),
            }
    row.status = "queued"
    db.commit()
    background_tasks.add_task(_execute_experiment_job, experiment_id)
    return {"id": row.id, "status": "queued", "metrics": json.loads(row.metrics_json or "{}")}


@app.get("/api/analytics/metrics")
def analytics_metrics(db: Session = Depends(get_db)):
    experiments = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    completed = [e for e in experiments if e.status == "completed"]
    training_runs = db.query(TrainingRun).filter(TrainingRun.status == "completed").order_by(TrainingRun.created_at.desc()).all()
    scans = db.query(Scan).filter(Scan.inference_ms.isnot(None)).all()
    few_shot_rows = db.query(FewShotAdaptation).filter(FewShotAdaptation.status == "completed").order_by(FewShotAdaptation.created_at.asc()).all()

    summary: dict[str, Any] = {
        "precision": None,
        "recall": None,
        "f1": None,
        "map50": None,
        "map50_95": None,
        "auroc": None,
        "oscr": None,
        "unknown_detection_rate": None,
        "false_positive_rate": None,
        "inference_ms": None,
        "experiments": len(experiments),
        "completed_experiments": len(completed),
        "baselines": [],
        "shot_progression": [],
        "domain_results": [],
        "oscr_curve": [],
    }

    for exp in completed:
        m = json.loads(exp.metrics_json or "{}")
        for key in ("precision", "recall", "f1", "map50", "map50_95", "auroc", "oscr", "unknown_detection_rate", "false_positive_rate"):
            if summary[key] is None and m.get(key) is not None:
                summary[key] = m[key]
        if not summary["baselines"] and m.get("baselines"):
            summary["baselines"] = m["baselines"]
        if not summary["shot_progression"] and (m.get("shot_progression") or m.get("shot_comparison")):
            summary["shot_progression"] = m.get("shot_progression") or m.get("shot_comparison")
        if not summary["domain_results"] and m.get("domain_results"):
            summary["domain_results"] = m["domain_results"]
        if not summary["oscr_curve"] and m.get("oscr_curve"):
            summary["oscr_curve"] = m["oscr_curve"]

    if summary["map50"] is None and training_runs:
        tm = json.loads(training_runs[0].metrics_json or "{}")
        if "metrics/mAP50(B)" in tm:
            summary["map50"] = round(float(tm["metrics/mAP50(B)"]), 4)
        if "metrics/mAP50-95(B)" in tm:
            summary["map50_95"] = round(float(tm["metrics/mAP50-95(B)"]), 4)

    if not summary["shot_progression"] and few_shot_rows:
        summary["shot_progression"] = [
            {
                "shots": r.shots,
                "novel_class": r.novel_class,
                "method": r.method,
                **json.loads(r.metrics_json or "{}"),
            }
            for r in few_shot_rows
        ]

    if scans:
        summary["inference_ms"] = round(sum(s.inference_ms for s in scans if s.inference_ms) / len(scans), 2)

    return summary


@app.get("/api/analytics/confusion-matrix")
def confusion_matrix(db: Session = Depends(get_db)):
    completed = db.query(Experiment).filter(Experiment.status == "completed").order_by(Experiment.created_at.desc()).all()
    for exp in completed:
        m = json.loads(exp.metrics_json or "{}")
        if m.get("confusion_matrix"):
            return {
                "available": True,
                "experiment_id": exp.id,
                "experiment_name": exp.name,
                "labels": m["confusion_matrix"]["labels"],
                "matrix": m["confusion_matrix"]["matrix"],
            }
    return {
        "available": False,
        "matrix": None,
        "labels": [],
        "message": "No evaluated open-set or baseline experiment data is available yet.",
    }


@app.get("/api/settings")
def get_settings(db: Session = Depends(get_db)):
    rows = db.query(SystemConfiguration).all()
    return {r.key: r.value for r in rows}


@app.post("/api/settings")
def save_setting(req: ConfigRequest, db: Session = Depends(get_db)):
    row = db.query(SystemConfiguration).filter(SystemConfiguration.key == req.key).first()
    if row:
        row.value = req.value
    else:
        row = SystemConfiguration(key=req.key, value=req.value)
        db.add(row)
    db.commit()
    return {"key": req.key, "value": req.value}


@app.delete("/api/scanner/{scan_id}")
def delete_scan(scan_id: int, db: Session = Depends(get_db)):
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(404, "Scan not found")
    db.delete(row)
    db.commit()
    return {"deleted": True, "id": scan_id}


@app.post("/api/reports/export")
def export_report(format: str = "csv", db: Session = Depends(get_db)):
    fmt = format.lower()
    if fmt not in {"csv", "markdown", "json"}:
        raise HTTPException(422, "format must be csv, markdown, or json")
    completed = db.query(Experiment).filter(Experiment.status == "completed").order_by(Experiment.created_at.desc()).all()
    if not completed:
        return {
            "available": False,
            "message": "Report export requires at least one completed experiment.",
            "format": fmt,
        }

    records = []
    for exp in completed:
        m = json.loads(exp.metrics_json or "{}")
        records.append({
            "id": exp.id,
            "name": exp.name,
            "experiment_type": exp.experiment_type,
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "map50": m.get("map50"),
            "auroc": m.get("auroc"),
            "oscr": m.get("oscr"),
            "unknown_detection_rate": m.get("unknown_detection_rate"),
            "false_positive_rate": m.get("false_positive_rate"),
            "created_at": exp.created_at.isoformat(),
        })

    if fmt == "json":
        return Response(
            content=json.dumps({"experiments": records}, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=meta_xray_report.json"},
        )

    if fmt == "markdown":
        lines = [
            "# Meta-XRay Experiment Report",
            "",
            "| ID | Name | Type | Precision | Recall | F1 | mAP@50 | AUROC | OSCR | UDR | FPR |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in records:
            lines.append(
                f"| {r['id']} | {r['name']} | {r['experiment_type']} | "
                f"{r['precision']} | {r['recall']} | {r['f1']} | {r['map50']} | "
                f"{r['auroc']} | {r['oscr']} | {r['unknown_detection_rate']} | {r['false_positive_rate']} |"
            )
        return Response(
            content="\n".join(lines),
            media_type="text/markdown",
            headers={"Content-Disposition": "attachment; filename=meta_xray_report.md"},
        )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=meta_xray_report.csv"},
    )
