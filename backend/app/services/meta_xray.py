from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from .splits import apply_xray_domain_shift

IMAGE_SIZE = 128
EMBEDDING_DIM = 128
ROI_CROP_MARGIN = 0.15

_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def crop_box_xyxy(
    image: Image.Image,
    box_xyxy: Sequence[float],
    margin: float = ROI_CROP_MARGIN,
) -> Image.Image:
    """Crop an RGB image around pixel box [x1, y1, x2, y2] with consistent context margin."""
    img = image.convert("RGB")
    w_img, h_img = img.size
    x1_raw, y1_raw, x2_raw, y2_raw = [float(v) for v in box_xyxy]
    bw = max(1.0, x2_raw - x1_raw)
    bh = max(1.0, y2_raw - y1_raw)
    pad_w = bw * margin
    pad_h = bh * margin
    x1 = max(0, int(x1_raw - pad_w))
    y1 = max(0, int(y1_raw - pad_h))
    x2 = min(w_img, int(x2_raw + pad_w))
    y2 = min(h_img, int(y2_raw + pad_h))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return img.copy()
    return img.crop((x1, y1, x2, y2))


def crop_roi_image(
    image_path: str | Path,
    bbox_xywhn: list[float] | tuple[float, float, float, float],
    margin: float = ROI_CROP_MARGIN,
    domain_name: str = "source_clean",
) -> Image.Image:
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
        if domain_name != "source_clean":
            img = apply_xray_domain_shift(img, domain_name)
        w_img, h_img = img.size
        cx, cy, bw, bh = bbox_xywhn
        box_xyxy = (
            (cx - bw / 2.0) * w_img,
            (cy - bh / 2.0) * h_img,
            (cx + bw / 2.0) * w_img,
            (cy + bh / 2.0) * h_img,
        )
        return crop_box_xyxy(img, box_xyxy, margin=margin)


def resolve_training_device(preferred: str | None = None) -> torch.device:
    """Select CUDA when available (or an explicitly requested device) with clean CPU fallback."""
    if preferred:
        req = preferred.strip().lower()
        if req.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device was explicitly requested, but torch.cuda.is_available() is False."
            )
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_execution_environment_info(preferred_device: str | None = None) -> dict[str, Any]:
    """Return runtime environment details for Colab and local reproducibility."""
    device = resolve_training_device(preferred_device)
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torchvision_version": sys.modules.get("torchvision").__version__ if "torchvision" in sys.modules else None,
        "cuda_available": cuda_ok,
        "device": str(device),
        "gpu_name": gpu_name,
    }


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Save a PyTorch checkpoint atomically so interrupted writes cannot corrupt completed checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _assert_finite_metrics(metrics: dict[str, Any], context: str) -> None:
    for key, val in metrics.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if not math.isfinite(float(val)):
                raise ValueError(f"Non-finite metric '{key}' ({val!r}) encountered in {context}.")


class LightConvBackbone(nn.Module):
    """Fast CPU-friendly convolutional backbone when pretrained ResNet18 is not requested."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_dim = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)


class MetaXRayEncoder(nn.Module):
    """Metric-learning crop encoder producing L2-normalized embeddings for prototypical & open-set scoring."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        embedding_dim: int = EMBEDDING_DIM,
        use_pretrained: bool = True,
        use_projector: bool = True,
        strict_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.use_projector = bool(use_projector)
        self.strict_pretrained = bool(strict_pretrained)
        self.use_pretrained = False
        self.pretrained_weights: str | None = None

        if backbone_name == "resnet18":
            if use_pretrained:
                try:
                    weights = models.ResNet18_Weights.DEFAULT
                    backbone = models.resnet18(weights=weights)
                    self.use_pretrained = True
                    self.pretrained_weights = getattr(weights, "name", None) or str(weights)
                except Exception as exc:
                    if strict_pretrained:
                        raise RuntimeError(
                            "Failed to load ImageNet-pretrained ResNet18 weights "
                            f"(strict_pretrained=True): {exc}"
                        ) from exc
                    backbone = models.resnet18(weights=None)
            else:
                backbone = models.resnet18(weights=None)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()
            self.backbone = backbone
            self.backbone_dim = in_features
        else:
            if use_pretrained and strict_pretrained:
                raise ValueError(
                    f"Backbone '{backbone_name}' has no ImageNet-pretrained weights "
                    "(use backbone_name='resnet18' or use_pretrained=False)."
                )
            self.backbone = LightConvBackbone()
            self.backbone_dim = self.backbone.out_dim

        if self.use_projector:
            self.projector: nn.Module = nn.Sequential(
                nn.Linear(self.backbone_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Linear(256, embedding_dim),
            )
            self.embedding_dim = embedding_dim
        else:
            self.projector = nn.Identity()
            self.embedding_dim = self.backbone_dim

        self.logit_scale = nn.Parameter(torch.tensor(16.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        out = self.projector(feats) if self.use_projector else feats
        return F.normalize(out, p=2, dim=-1)


def _tensor_from_pil(img: Image.Image, train: bool = False) -> torch.Tensor:
    tf = _TRAIN_TRANSFORM if train else _EVAL_TRANSFORM
    return tf(img.convert("RGB"))


def _tensor_batch_from_records(
    records: list[dict[str, Any]],
    train: bool = False,
    domain_name: str = "source_clean",
) -> torch.Tensor:
    tensors = [
        _tensor_from_pil(
            crop_roi_image(r["image_path"], r["bbox_xywhn"], domain_name=domain_name),
            train=train,
        )
        for r in records
    ]
    return torch.stack(tensors, dim=0)


def _compute_prototypes(
    model: MetaXRayEncoder,
    class_records: dict[str, list[dict[str, Any]]],
    device: torch.device,
    flip_aug: bool = True,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    model.eval()
    prototypes: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for cname, recs in class_records.items():
            if not recs:
                continue
            embs: list[torch.Tensor] = []
            for start in range(0, len(recs), batch_size):
                chunk = recs[start : start + batch_size]
                batch = _tensor_batch_from_records(chunk, train=False).to(device)
                emb = model(batch)
                if flip_aug:
                    emb_flip = model(torch.flip(batch, dims=[3]))
                    emb = F.normalize((emb + emb_flip) * 0.5, p=2, dim=-1)
                embs.append(emb)
            all_emb = torch.cat(embs, dim=0)
            proto = F.normalize(all_emb.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0).cpu()
            prototypes[cname] = proto
    return prototypes


def train_episodic_meta_model(
    manifest_path: Path,
    checkpoint_path: Path,
    backbone_name: str = "resnet18",
    episodes: int = 120,
    k_shot: int = 5,
    q_query: int = 4,
    learning_rate: float = 5e-4,
    use_pretrained: bool = True,
    strict_pretrained: bool = True,
    seed: int = 42,
    max_per_class: int = 400,
    progress_cb: Callable[[int, int, dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    """
    Train MetaXRayEncoder using episodic N-way K-shot prototypical meta-learning
    strictly on base_classes from the training split.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_classes: list[str] = manifest["base_classes"]
    if len(base_classes) < 2:
        raise ValueError("Episodic meta-training requires at least 2 base classes.")

    _set_reproducible_seed(seed)
    rng = random.Random(seed)

    train_by_cls: dict[str, list[dict[str, Any]]] = {c: [] for c in base_classes}
    for rec in manifest["rois"]["train"]:
        if rec["role"] == "base" and rec["class_name"] in train_by_cls:
            train_by_cls[rec["class_name"]].append(rec)

    val_by_cls: dict[str, list[dict[str, Any]]] = {c: [] for c in base_classes}
    for rec in manifest["rois"]["val"]:
        if rec["role"] == "base" and rec["class_name"] in val_by_cls:
            val_by_cls[rec["class_name"]].append(rec)

    for c in base_classes:
        if len(train_by_cls[c]) < 2:
            raise ValueError(f"Base class '{c}' needs at least 2 training RoIs for episodic training.")
        if len(train_by_cls[c]) > max_per_class:
            rng.shuffle(train_by_cls[c])
            train_by_cls[c] = train_by_cls[c][:max_per_class]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MetaXRayEncoder(
        backbone_name=backbone_name,
        embedding_dim=EMBEDDING_DIM,
        use_pretrained=use_pretrained,
        use_projector=True,
        strict_pretrained=strict_pretrained,
    ).to(device)

    if backbone_name == "resnet18":
        for name, param in model.backbone.named_parameters():
            if not (name.startswith("layer4") or name.startswith("layer3")):
                param.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )

    history: list[dict[str, float]] = []
    n_way = len(base_classes)
    running_loss = 0.0
    running_acc = 0.0
    log_interval = max(1, episodes // 10)
    steps_since_log = 0

    for ep in range(1, episodes + 1):
        model.train()
        support_tensors: list[torch.Tensor] = []
        support_labels: list[int] = []
        query_tensors: list[torch.Tensor] = []
        query_labels: list[int] = []

        for cls_idx, cname in enumerate(base_classes):
            pool = train_by_cls[cname]
            eff_k = min(k_shot, max(1, len(pool) // 2))
            eff_q = min(q_query, max(1, len(pool) - eff_k))
            sampled = rng.sample(pool, eff_k + eff_q)
            s_recs = sampled[:eff_k]
            q_recs = sampled[eff_k : eff_k + eff_q]
            support_tensors.append(_tensor_batch_from_records(s_recs, train=True))
            query_tensors.append(_tensor_batch_from_records(q_recs, train=True))
            support_labels.extend([cls_idx] * len(s_recs))
            query_labels.extend([cls_idx] * len(q_recs))

        s_x = torch.cat(support_tensors, dim=0).to(device)
        q_x = torch.cat(query_tensors, dim=0).to(device)
        s_y = torch.tensor(support_labels, dtype=torch.long, device=device)
        q_y = torch.tensor(query_labels, dtype=torch.long, device=device)

        s_emb = model(s_x)
        q_emb = model(q_x)

        protos = []
        for cls_idx in range(n_way):
            cls_mask = s_y == cls_idx
            proto = F.normalize(s_emb[cls_mask].mean(dim=0, keepdim=True), p=2, dim=-1)
            protos.append(proto)
        proto_mat = torch.cat(protos, dim=0)

        scale = torch.clamp(model.logit_scale, min=1.0, max=40.0)
        logits = scale * (q_emb @ proto_mat.T)
        ce_loss = F.cross_entropy(logits, q_y)
        target_sims = (q_emb * proto_mat[q_y]).sum(dim=-1)
        compact_loss = (1.0 - target_sims).mean()
        loss = ce_loss + 0.15 * compact_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == q_y).float().mean().item()
        running_loss += float(loss.item())
        running_acc += float(acc)
        steps_since_log += 1

        if ep % log_interval == 0 or ep == episodes:
            avg_loss = running_loss / max(1, steps_since_log)
            avg_acc = running_acc / max(1, steps_since_log)
            step_metrics = {"episode": ep, "loss": round(avg_loss, 4), "train_acc": round(avg_acc, 4)}
            history.append(step_metrics)
            running_loss = 0.0
            running_acc = 0.0
            steps_since_log = 0
            if progress_cb:
                progress_cb(ep, episodes, step_metrics)

    proto_records = {c: train_by_cls[c][:60] for c in base_classes}
    base_prototypes = _compute_prototypes(model, proto_records, device)

    val_eval = evaluate_prototype_classifier(
        model=model,
        prototypes=base_prototypes,
        records=[r for c in base_classes for r in val_by_cls[c][:120]],
        device=device,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_kind": "meta_xray_episodic",
        "backbone_name": backbone_name,
        "embedding_dim": model.embedding_dim,
        "use_pretrained": model.use_pretrained,
        "strict_pretrained": model.strict_pretrained,
        "pretrained_weights": model.pretrained_weights,
        "use_projector": model.use_projector,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "base_classes": base_classes,
        "novel_classes": [],
        "prototypes": {k: v.cpu() for k, v in base_prototypes.items()},
        "calibrated_threshold": 0.55,
        "calibration_info": {"calibrated": False},
        "manifest_path": str(manifest_path.resolve()),
        "history": history,
        "val_metrics": val_eval,
    }
    _atomic_torch_save(payload, checkpoint_path)
    return {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "backbone_name": backbone_name,
        "episodes": episodes,
        "base_classes": base_classes,
        "history": history,
        "val_metrics": val_eval,
    }


def train_conventional_classifier(
    manifest_path: Path,
    checkpoint_path: Path,
    backbone_name: str = "resnet18",
    epochs: int = 8,
    batch_size: int = 32,
    learning_rate: float = 5e-4,
    use_pretrained: bool = True,
    strict_pretrained: bool = True,
    seed: int = 42,
    max_per_class: int = 300,
) -> dict[str, Any]:
    """
    Conventional closed-set supervised baseline trained with standard cross-entropy
    and a linear classification head strictly on base_classes.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_classes: list[str] = manifest["base_classes"]
    _set_reproducible_seed(seed)
    rng = random.Random(seed)

    train_records: list[tuple[dict[str, Any], int]] = []
    by_cls: dict[str, list[dict[str, Any]]] = {c: [] for c in base_classes}
    for rec in manifest["rois"]["train"]:
        if rec["role"] == "base" and rec["class_name"] in by_cls:
            by_cls[rec["class_name"]].append(rec)
    for idx, c in enumerate(base_classes):
        pool = by_cls[c]
        if len(pool) > max_per_class:
            rng.shuffle(pool)
            pool = pool[:max_per_class]
        train_records.extend((r, idx) for r in pool)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MetaXRayEncoder(
        backbone_name=backbone_name,
        embedding_dim=EMBEDDING_DIM,
        use_pretrained=use_pretrained,
        use_projector=True,
        strict_pretrained=strict_pretrained,
    ).to(device)
    if backbone_name == "resnet18":
        for name, param in model.backbone.named_parameters():
            if not (name.startswith("layer4") or name.startswith("layer3")):
                param.requires_grad = False

    classifier_head = nn.Linear(EMBEDDING_DIM, len(base_classes)).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(classifier_head.parameters()),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    for _ in range(epochs):
        model.train()
        classifier_head.train()
        rng.shuffle(train_records)
        for start in range(0, len(train_records), batch_size):
            batch_items = train_records[start : start + batch_size]
            if len(batch_items) < 2:
                continue
            bx = _tensor_batch_from_records([r for r, _ in batch_items], train=True).to(device)
            by = torch.tensor([y for _, y in batch_items], dtype=torch.long, device=device)
            emb = model(bx)
            logits = classifier_head(emb)
            loss = F.cross_entropy(logits, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    proto_records = {c: by_cls[c][:60] for c in base_classes}
    base_prototypes = _compute_prototypes(model, proto_records, device)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_kind": "conventional_baseline",
        "backbone_name": backbone_name,
        "embedding_dim": model.embedding_dim,
        "use_pretrained": model.use_pretrained,
        "strict_pretrained": model.strict_pretrained,
        "pretrained_weights": model.pretrained_weights,
        "use_projector": model.use_projector,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "head_state_dict": {k: v.cpu() for k, v in classifier_head.state_dict().items()},
        "head_classes": list(base_classes),
        "base_classes": base_classes,
        "novel_classes": [],
        "prototypes": {k: v.cpu() for k, v in base_prototypes.items()},
        "calibrated_threshold": 0.55,
        "calibration_info": {"calibrated": False},
        "manifest_path": str(manifest_path.resolve()),
    }
    _atomic_torch_save(payload, checkpoint_path)
    return {"checkpoint_path": str(checkpoint_path.resolve()), "base_classes": base_classes}


def build_pretrained_prototype_baseline(
    manifest_path: Path,
    checkpoint_path: Path,
    backbone_name: str = "resnet18",
    use_pretrained: bool = True,
    strict_pretrained: bool = True,
    seed: int = 42,
    max_per_class: int = 400,
) -> dict[str, Any]:
    """
    Build a non-meta-learned, frozen ImageNet-pretrained ResNet18 prototype baseline
    using direct L2-normalized 512-d backbone features without a projection MLP or training.
    """
    if backbone_name != "resnet18":
        raise ValueError(
            f"pretrained_resnet18_prototype baseline requires backbone_name='resnet18'; got '{backbone_name}'."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_classes: list[str] = manifest["base_classes"]
    if not base_classes:
        raise ValueError("Manifest contains no base_classes for prototype construction.")

    rng = random.Random(seed)
    train_by_cls: dict[str, list[dict[str, Any]]] = {c: [] for c in base_classes}
    for rec in manifest["rois"]["train"]:
        if rec["role"] == "base" and rec["class_name"] in train_by_cls:
            train_by_cls[rec["class_name"]].append(rec)

    val_by_cls: dict[str, list[dict[str, Any]]] = {c: [] for c in base_classes}
    for rec in manifest["rois"]["val"]:
        if rec["role"] == "base" and rec["class_name"] in val_by_cls:
            val_by_cls[rec["class_name"]].append(rec)

    for c in base_classes:
        if not train_by_cls[c]:
            raise ValueError(f"Base class '{c}' has no training RoIs for prototype construction.")
        if len(train_by_cls[c]) > max_per_class:
            rng.shuffle(train_by_cls[c])
            train_by_cls[c] = train_by_cls[c][:max_per_class]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MetaXRayEncoder(
        backbone_name="resnet18",
        use_pretrained=use_pretrained,
        use_projector=False,
        strict_pretrained=strict_pretrained,
    ).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    base_prototypes = _compute_prototypes(model, train_by_cls, device, flip_aug=True)
    val_eval = evaluate_prototype_classifier(
        model=model,
        prototypes=base_prototypes,
        records=[r for c in base_classes for r in val_by_cls[c][:120]],
        device=device,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_kind": "pretrained_resnet18_prototype",
        "method": "pretrained_resnet18_prototype",
        "backbone_name": "resnet18",
        "embedding_dim": model.embedding_dim,
        "use_pretrained": model.use_pretrained,
        "strict_pretrained": model.strict_pretrained,
        "pretrained_weights": model.pretrained_weights,
        "use_projector": False,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "base_classes": base_classes,
        "novel_classes": [],
        "prototypes": {k: v.cpu() for k, v in base_prototypes.items()},
        "calibrated_threshold": 0.55,
        "calibration_info": {"calibrated": False},
        "manifest_path": str(manifest_path.resolve()),
        "val_metrics": val_eval,
    }
    _atomic_torch_save(payload, checkpoint_path)
    return {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "method": "pretrained_resnet18_prototype",
        "backbone_name": "resnet18",
        "embedding_dim": model.embedding_dim,
        "use_pretrained": model.use_pretrained,
        "use_projector": model.use_projector,
        "pretrained_weights": model.pretrained_weights,
        "base_classes": base_classes,
        "val_metrics": val_eval,
    }


def load_meta_checkpoint(
    checkpoint_path: Path,
    device_override: str | None = None,
) -> tuple[MetaXRayEncoder, dict[str, Any], torch.device]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    device = resolve_training_device(device_override)
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except Exception as exc:
        raise ValueError(f"Failed to load checkpoint '{checkpoint_path}': {exc}") from exc
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Corrupt or invalid checkpoint payload in '{checkpoint_path}': missing 'state_dict'.")
    if "prototypes" not in payload and "head_state_dict" not in payload:
        raise ValueError(
            f"Corrupt or invalid checkpoint payload in '{checkpoint_path}': missing 'prototypes' and 'head_state_dict'."
        )
    backbone_name = str(payload.get("backbone_name", "resnet18"))
    use_projector = bool(payload.get("use_projector", True))
    expected_dim = int(payload.get("embedding_dim", EMBEDDING_DIM))
    model = MetaXRayEncoder(
        backbone_name=backbone_name,
        embedding_dim=expected_dim,
        use_pretrained=False,
        use_projector=use_projector,
        strict_pretrained=False,
    ).to(device)
    if model.embedding_dim != expected_dim:
        raise ValueError(
            f"Checkpoint embedding_dim mismatch in '{checkpoint_path}': expected {expected_dim}, constructed {model.embedding_dim}."
        )
    model.load_state_dict(payload["state_dict"])
    model.use_pretrained = bool(payload.get("use_pretrained", False))
    model.pretrained_weights = payload.get("pretrained_weights")
    model.eval()
    return model, payload, device


def _compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> dict[str, Any]:
    if not y_true:
        return {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "support": 0,
        }
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true)

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    per_class: dict[str, dict[str, float | int]] = {}

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        sup = sum(1 for t in y_true if t == lbl)
        if sup == 0 and fp == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "recall": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "support": len(y_true),
        "per_class": per_class,
    }


def _score_records_against_prototypes(
    model: MetaXRayEncoder,
    prototypes: dict[str, torch.Tensor],
    records: list[dict[str, Any]],
    device: torch.device,
    domain_name: str = "source_clean",
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    class_names = list(prototypes.keys())
    proto_mat = torch.stack([prototypes[c] for c in class_names], dim=0).to(device)
    model.eval()
    scored: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            bx = _tensor_batch_from_records(chunk, train=False, domain_name=domain_name).to(device)
            emb = model(bx)
            sims = emb @ proto_mat.T
            for i, rec in enumerate(chunk):
                row_sims = sims[i]
                sorted_vals, sorted_idx = torch.sort(row_sims, descending=True)
                max_sim = float(sorted_vals[0].item())
                second_sim = float(sorted_vals[1].item()) if len(sorted_vals) > 1 else 0.0
                margin = max(0.0, max_sim - second_sim)
                knownness = float(np.clip(0.85 * max_sim + 0.15 * margin, 0.0, 1.0))
                pred_cls = class_names[int(sorted_idx[0].item())]
                scored.append({
                    "true_label": rec["class_name"],
                    "role": rec["role"],
                    "pred_closed": pred_cls,
                    "max_similarity": round(max_sim, 6),
                    "margin": round(margin, 6),
                    "knownness": round(knownness, 6),
                    "novelty": round(1.0 - knownness, 6),
                })
    return scored


def _score_records_with_linear_head(
    model: MetaXRayEncoder,
    head_state_dict: dict[str, torch.Tensor],
    head_classes: list[str],
    records: list[dict[str, Any]],
    device: torch.device,
    domain_name: str = "source_clean",
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """Score RoI crops using a standard supervised linear classifier head (logits + softmax MSP)."""
    head = nn.Linear(model.embedding_dim, len(head_classes)).to(device)
    head.load_state_dict({k: v.to(device) for k, v in head_state_dict.items()})
    model.eval()
    head.eval()
    scored: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            bx = _tensor_batch_from_records(chunk, train=False, domain_name=domain_name).to(device)
            emb = model(bx)
            logits = head(emb)
            probs = F.softmax(logits, dim=-1)
            for i, rec in enumerate(chunk):
                row_probs = probs[i]
                sorted_probs, sorted_idx = torch.sort(row_probs, descending=True)
                msp = float(sorted_probs[0].item())
                second_p = float(sorted_probs[1].item()) if len(sorted_probs) > 1 else 0.0
                pred_cls = head_classes[int(sorted_idx[0].item())]
                scored.append({
                    "true_label": rec["class_name"],
                    "role": rec["role"],
                    "pred_closed": pred_cls,
                    "max_similarity": round(msp, 6),
                    "margin": round(max(0.0, msp - second_p), 6),
                    "knownness": round(msp, 6),
                    "novelty": round(1.0 - msp, 6),
                })
    return scored


def _score_records_for_checkpoint(
    model: MetaXRayEncoder,
    payload: dict[str, Any],
    records: list[dict[str, Any]],
    device: torch.device,
    domain_name: str = "source_clean",
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Score records consistently with the checkpoint's classifier architecture:
    linear head logits/softmax for conventional baselines, cosine prototypes for meta models.
    """
    model_kind = payload.get("model_kind", "")
    if (
        model_kind in {"conventional_baseline", "conventional_finetuned"}
        and payload.get("head_state_dict")
        and payload.get("head_classes")
    ):
        head_classes = list(payload["head_classes"])
        scored = _score_records_with_linear_head(
            model=model,
            head_state_dict=payload["head_state_dict"],
            head_classes=head_classes,
            records=records,
            device=device,
            domain_name=domain_name,
        )
        return scored, head_classes

    prototypes: dict[str, torch.Tensor] = {
        k: v.to(device) for k, v in payload.get("prototypes", {}).items()
    }
    if not prototypes:
        raise ValueError("Checkpoint has no class prototypes.")
    scored = _score_records_against_prototypes(
        model=model,
        prototypes=prototypes,
        records=records,
        device=device,
        domain_name=domain_name,
    )
    return scored, list(prototypes.keys())


def evaluate_prototype_classifier(
    model: MetaXRayEncoder,
    prototypes: dict[str, torch.Tensor],
    records: list[dict[str, Any]],
    device: torch.device,
    domain_name: str = "source_clean",
) -> dict[str, Any]:
    if not records or not prototypes:
        return {"accuracy": None, "precision": None, "recall": None, "f1": None, "support": 0}
    scored = _score_records_against_prototypes(model, prototypes, records, device, domain_name=domain_name)
    y_true = [s["true_label"] for s in scored]
    y_pred = [s["pred_closed"] for s in scored]
    return _compute_classification_metrics(y_true, y_pred, list(prototypes.keys()))


def compute_base_accuracy_on_records(
    checkpoint_path: Path,
    records: list[dict[str, Any]],
    domain_name: str = "source_clean",
) -> float | None:
    """Evaluate closed-set classification accuracy of a checkpoint on a fixed list of RoI records."""
    if not records:
        return None
    model, payload, device = load_meta_checkpoint(checkpoint_path)
    scored, _ = _score_records_for_checkpoint(
        model=model,
        payload=payload,
        records=records,
        device=device,
        domain_name=domain_name,
    )
    if not scored:
        return None
    correct = sum(1 for s in scored if s["pred_closed"] == s["true_label"])
    return round(correct / len(scored), 4)


def describe_method_training_config(method: str, config: dict[str, Any]) -> dict[str, Any]:
    """Return an explicit, honest summary of training/adaptation hyperparameters for a method."""
    backbone = str(config.get("backbone", "resnet18"))
    lr = float(config.get("learning_rate", 5e-4))
    max_per_class = int(config.get("max_per_class", 250))
    if method == "pretrained_resnet18_prototype":
        return {
            "method": method,
            "backbone": "resnet18",
            "use_pretrained": bool(config.get("pretrained_use_imagenet", True)),
            "use_projector": False,
            "embedding_dim": 512,
            "base_training": "none (frozen ImageNet-pretrained backbone; mean L2 prototypes)",
            "optimizer": "none",
            "learning_rate": None,
            "trainable_parameters_base": 0,
            "trainable_parameters_adaptation": 0,
            "adaptation_steps": 0,
            "max_per_class": max_per_class,
            "open_set_scoring": "l2_prototype_cosine_similarity_margin",
            "budgets_identical_across_methods": False,
        }
    if method == "meta_prototype":
        return {
            "method": method,
            "backbone": backbone,
            "use_pretrained": bool(config.get("use_pretrained", True)),
            "use_projector": True,
            "embedding_dim": EMBEDDING_DIM,
            "base_training": f"episodic_protonet ({int(config.get('episodes', 80))} episodes, "
                             f"{int(config.get('episode_k_shot', 5))}-shot, {int(config.get('episode_q_query', 4))}-query)",
            "optimizer": "AdamW",
            "learning_rate": lr,
            "weight_decay": 1e-4,
            "trainable_parameters_base": "backbone_layer3_layer4_and_projector_plus_logit_scale" if backbone == "resnet18" else "all_backbone_and_projector_plus_logit_scale",
            "trainable_parameters_adaptation": 0,
            "adaptation_steps": 0,
            "max_per_class": max_per_class,
            "open_set_scoring": "l2_prototype_cosine_similarity_margin",
            "budgets_identical_across_methods": False,
        }
    if method == "conventional_finetune":
        return {
            "method": method,
            "backbone": backbone,
            "use_pretrained": bool(config.get("use_pretrained", True)),
            "use_projector": True,
            "embedding_dim": EMBEDDING_DIM,
            "base_training": f"cross_entropy_linear_head ({int(config.get('conv_epochs', 6))} epochs, batch_size=32)",
            "optimizer": "AdamW",
            "learning_rate": lr,
            "adaptation_optimizer": "AdamW",
            "adaptation_learning_rate": 5e-3,
            "weight_decay": 1e-4,
            "trainable_parameters_base": "backbone_layer3_layer4_projector_and_linear_head" if backbone == "resnet18" else "all_backbone_projector_and_linear_head",
            "trainable_parameters_adaptation": "linear_classifier_head_only (frozen_encoder)",
            "adaptation_steps": 25,
            "max_per_class": max_per_class,
            "open_set_scoring": "linear_head_logits_softmax_msp",
            "budgets_identical_across_methods": False,
        }
    raise ValueError(f"Unknown comparison method: {method}")


def adapt_few_shot_model(
    base_checkpoint: Path,
    manifest_path: Path | None,
    novel_class: str,
    shots: int,
    adapted_checkpoint_path: Path,
    method: str = "meta_prototype",
    support_image_paths: list[Path] | None = None,
    seed: int = 42,
    domain_name: str = "source_clean",
    max_query_per_class: int = 120,
    explicit_support_by_class: dict[str, list[dict[str, Any]]] | None = None,
    explicit_query_records: list[dict[str, Any]] | None = None,
    manifest_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Adapt a trained base checkpoint to a novel prohibited-object class using K=1/5/10 shots
    strictly from training support pools (or validated non-eval uploaded support images),
    then evaluate on held-out test query RoIs (base + novel).
    """
    if shots not in {1, 5, 10}:
        raise ValueError("shots must be 1, 5, or 10")

    model, payload, device = load_meta_checkpoint(base_checkpoint)
    prototypes: dict[str, torch.Tensor] = {
        k: v.to(device) for k, v in payload.get("prototypes", {}).items()
    }
    base_classes: list[str] = list(payload.get("base_classes", []))

    if manifest_data is not None:
        manifest = manifest_data
    elif manifest_path and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = None
    if manifest is not None and novel_class in set(manifest.get("unknown_classes", [])):
        raise ValueError(
            f"Class '{novel_class}' is designated as an unknown open-set class and cannot be adapted."
        )

    support_records: list[dict[str, Any]] = []
    if explicit_support_by_class is not None:
        support_records = list(explicit_support_by_class.get(novel_class, []))
    elif support_image_paths:
        for img_path in support_image_paths[:shots]:
            support_records.append({
                "image_path": str(img_path),
                "class_name": novel_class,
                "role": "novel",
                "bbox_xywhn": [0.5, 0.5, 0.9, 0.9],
            })
    elif manifest is not None:
        pool_indices = manifest.get("support_pools", {}).get(str(shots), {}).get(novel_class)
        if not pool_indices:
            candidates = [
                r for r in manifest["rois"]["train"]
                if r["class_name"] == novel_class and r["role"] in {"novel", "base"}
            ]
            rng = random.Random(seed)
            rng.shuffle(candidates)
            support_records = candidates[:shots]
        else:
            support_records = [manifest["rois"]["train"][idx] for idx in pool_indices]
    else:
        raise ValueError("Provide either support_image_paths or a valid dataset manifest.")

    if not support_records:
        raise ValueError(f"No support images found for novel class '{novel_class}'.")

    # Gather identical K-shot base support records when manifest or explicit support is available
    base_support_map: dict[str, list[dict[str, Any]]] = {}
    if explicit_support_by_class is not None:
        for bc in base_classes:
            if explicit_support_by_class.get(bc):
                base_support_map[bc] = list(explicit_support_by_class[bc])
    elif manifest is not None:
        for bc in base_classes:
            bc_idx = manifest.get("support_pools", {}).get(str(shots), {}).get(bc, [])
            if bc_idx:
                base_support_map[bc] = [manifest["rois"]["train"][i] for i in bc_idx]

    # Guard against any source-image leakage between support and query records
    if explicit_query_records:
        query_paths = {str(Path(r["image_path"]).resolve()) for r in explicit_query_records}
        query_hashes = {r.get("image_sha256") for r in explicit_query_records if r.get("image_sha256")}
        all_sup = list(support_records) + [r for lst in base_support_map.values() for r in lst]
        for s_rec in all_sup:
            s_path = str(Path(s_rec["image_path"]).resolve())
            s_hash = s_rec.get("image_sha256")
            if s_path in query_paths or (s_hash and s_hash in query_hashes):
                raise ValueError(
                    f"Support/query source-image overlap detected for {s_rec['image_path']}."
                )

    adapted_payload = dict(payload)

    if method == "meta_finetune":
        if not model.use_projector:
            raise ValueError("meta_finetune requires an encoder with a projector.")
        model.train()
        for param in model.backbone.parameters():
            param.requires_grad = False
        for param in model.projector.parameters():
            param.requires_grad = True
        opt = torch.optim.SGD(model.projector.parameters(), lr=0.01, momentum=0.9)

        step_recs: dict[str, list[dict[str, Any]]] = {novel_class: support_records, **base_support_map}
        all_recs = [(r, c) for c, rlist in step_recs.items() for r in rlist]
        cls_list = list(step_recs.keys())
        if len(all_recs) >= 2 and len(cls_list) >= 2:
            bx = _tensor_batch_from_records([r for r, _ in all_recs], train=True).to(device)
            by = torch.tensor([cls_list.index(c) for _, c in all_recs], dtype=torch.long, device=device)
            anchor_protos = {c: prototypes[c].detach() for c in base_classes if c in prototypes}
            for _ in range(12):
                emb = model(bx)
                cur_protos = []
                for idx, _ in enumerate(cls_list):
                    mask = by == idx
                    cur_protos.append(F.normalize(emb[mask].mean(dim=0, keepdim=True), p=2, dim=-1))
                pmat = torch.cat(cur_protos, dim=0)
                logits = 14.0 * (emb @ pmat.T)
                loss = F.cross_entropy(logits, by)
                if anchor_protos:
                    drift = sum(
                        1.0 - F.cosine_similarity(
                            pmat[cls_list.index(bc)].unsqueeze(0),
                            anchor_protos[bc].unsqueeze(0),
                        ).mean()
                        for bc in anchor_protos
                        if bc in cls_list
                    )
                    loss = loss + 0.3 * drift
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        # Recompute prototypes using strictly the same K-shot support pool (no extra shots)
        recompute_dict = dict(base_support_map)
        recompute_dict[novel_class] = support_records
        updated_protos = _compute_prototypes(model, recompute_dict, device)
        for k_cls, p_vec in updated_protos.items():
            prototypes[k_cls] = p_vec.to(device)
        adapted_payload["model_kind"] = "meta_xray_adapted"

    elif method == "conventional_finetune":
        # Conventional fine-tuning preserves and extends the trained linear classifier head
        # rather than discarding base weights, then fine-tunes on the exact K-shot support set.
        torch.manual_seed(seed)
        all_cls = list(dict.fromkeys(base_classes + [novel_class]))
        head = nn.Linear(model.embedding_dim, len(all_cls)).to(device)
        prev_head = payload.get("head_state_dict")
        prev_head_classes = list(payload.get("head_classes", base_classes))
        if prev_head and "weight" in prev_head and "bias" in prev_head:
            with torch.no_grad():
                prev_w = prev_head["weight"].to(device)
                prev_b = prev_head["bias"].to(device)
                for idx, cname in enumerate(prev_head_classes):
                    if cname in all_cls and idx < prev_w.shape[0]:
                        target_idx = all_cls.index(cname)
                        head.weight[target_idx].copy_(prev_w[idx])
                        head.bias[target_idx].copy_(prev_b[idx])

        # Initialize the novel class row from its K-shot mean normalized embedding
        novel_proto = _compute_prototypes(model, {novel_class: support_records}, device, flip_aug=True)[novel_class].to(device)
        novel_idx = all_cls.index(novel_class)
        with torch.no_grad():
            head.weight[novel_idx].copy_(novel_proto)
            head.bias[novel_idx].zero_()

        support_map = {novel_class: support_records, **base_support_map}
        recs = [(r, all_cls.index(c)) for c, lst in support_map.items() for r in lst]
        if recs:
            bx = _tensor_batch_from_records([r for r, _ in recs], train=False).to(device)
            by = torch.tensor([y for _, y in recs], dtype=torch.long, device=device)
            with torch.no_grad():
                feats = model(bx)
            opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-4)
            head.train()
            for _ in range(25):
                loss = F.cross_entropy(head(feats), by)
                opt.zero_grad()
                loss.backward()
                opt.step()
            head.eval()

        prototypes[novel_class] = novel_proto
        adapted_payload["model_kind"] = "conventional_finetuned"
        adapted_payload["head_state_dict"] = {k: v.cpu() for k, v in head.state_dict().items()}
        adapted_payload["head_classes"] = all_cls

    elif method == "pretrained_resnet18_prototype":
        if model.use_projector:
            raise ValueError(
                "pretrained_resnet18_prototype expects a projector-free pretrained ResNet18 checkpoint (use_projector=False)."
            )
        novel_proto = _compute_prototypes(model, {novel_class: support_records}, device, flip_aug=True)[novel_class].to(device)
        prototypes[novel_class] = novel_proto
        adapted_payload["model_kind"] = "pretrained_resnet18_prototype"
        adapted_payload["method"] = "pretrained_resnet18_prototype"

    else:
        # Prototypical meta-adaptation (meta_prototype)
        novel_proto = _compute_prototypes(model, {novel_class: support_records}, device, flip_aug=True)[novel_class].to(device)
        prototypes[novel_class] = novel_proto
        adapted_payload["model_kind"] = "meta_xray_adapted"

    novel_classes = list(dict.fromkeys(list(payload.get("novel_classes", [])) + [novel_class]))
    adapted_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    adapted_payload.update({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "prototypes": {k: v.cpu() for k, v in prototypes.items()},
        "novel_classes": novel_classes,
        "last_adaptation": {"novel_class": novel_class, "shots": shots, "method": method},
    })
    torch.save(adapted_payload, adapted_checkpoint_path)

    eval_metrics: dict[str, Any] = {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "novel_f1": None,
        "base_accuracy": None,
        "novel_accuracy": None,
        "status": "Adapted checkpoint saved; no query manifest available for evaluation",
    }

    if explicit_query_records is not None or manifest is not None:
        eval_split = "test"
        known_eval_classes = set(adapted_payload.get("head_classes") or prototypes.keys())
        if explicit_query_records is not None:
            query_records = [
                rec for rec in explicit_query_records if rec["class_name"] in known_eval_classes
            ]
        else:
            by_cls: dict[str, list[dict[str, Any]]] = {}
            for rec in manifest["rois"].get(eval_split, []):
                if rec["class_name"] in known_eval_classes:
                    by_cls.setdefault(rec["class_name"], []).append(rec)
            query_records = [
                rec for _, recs in sorted(by_cls.items()) for rec in recs[:max_query_per_class]
            ]
        if query_records:
            scored, eval_labels = _score_records_for_checkpoint(
                model=model,
                payload=adapted_payload,
                records=query_records,
                device=device,
                domain_name=domain_name,
            )
            y_true = [s["true_label"] for s in scored]
            y_pred = [s["pred_closed"] for s in scored]
            overall = _compute_classification_metrics(y_true, y_pred, eval_labels)

            base_pairs = [(s["true_label"], s["pred_closed"]) for s in scored if s["true_label"] in base_classes]
            novel_pairs = [(s["true_label"], s["pred_closed"]) for s in scored if s["true_label"] == novel_class]
            base_acc = sum(1 for t, p in base_pairs if t == p) / len(base_pairs) if base_pairs else None
            novel_acc = sum(1 for t, p in novel_pairs if t == p) / len(novel_pairs) if novel_pairs else None
            novel_f1 = overall.get("per_class", {}).get(novel_class, {}).get("f1")

            eval_metrics = {
                "accuracy": overall["accuracy"],
                "precision": overall["precision"],
                "recall": overall["recall"],
                "f1": overall["f1"],
                "base_accuracy": round(base_acc, 4) if base_acc is not None else None,
                "novel_accuracy": round(novel_acc, 4) if novel_acc is not None else None,
                "novel_f1": novel_f1,
                "support_used": len(support_records),
                "query_evaluated": len(query_records),
                "per_class": overall.get("per_class", {}),
                "status": "Evaluated on held-out test query split",
            }

    return {
        "adapted_checkpoint": str(adapted_checkpoint_path.resolve()),
        "novel_class": novel_class,
        "shots": shots,
        "support_count": len(support_records),
        "method": method,
        "metrics": eval_metrics,
    }


def _build_binary_roc_points(
    known_scores: list[float],
    unknown_scores: list[float],
) -> list[tuple[float, float]]:
    """
    Build tie-aware ROC operating points (fpr, tpr) across descending score thresholds,
    treating known samples as positive and unknown samples as negative.
    """
    score_counts: dict[float, list[int]] = {}
    for s in known_scores:
        fval = float(s)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite known score encountered in ROC computation: {s!r}.")
        bucket = score_counts.setdefault(fval, [0, 0])
        bucket[0] += 1  # known (positive)
    for s in unknown_scores:
        fval = float(s)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite unknown score encountered in ROC computation: {s!r}.")
        bucket = score_counts.setdefault(fval, [0, 0])
        bucket[1] += 1  # unknown (negative)

    total_pos = len(known_scores)
    total_neg = len(unknown_scores)
    tp = 0
    fp = 0
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for score in sorted(score_counts.keys(), reverse=True):
        pos_cnt, neg_cnt = score_counts[score]
        tp += pos_cnt
        fp += neg_cnt
        points.append((fp / total_neg, tp / total_pos))
    if points[-1] != (1.0, 1.0):
        points.append((1.0, 1.0))
    return points


def _compute_auroc(known_scores: list[float], unknown_scores: list[float]) -> float | None:
    """Tie-aware trapezoidal ROC area where higher score indicates knownness."""
    if not known_scores or not unknown_scores:
        return None
    points = _build_binary_roc_points(known_scores, unknown_scores)
    fprs = [pt[0] for pt in points]
    tprs = [pt[1] for pt in points]
    area = float(np.trapezoid(tprs, fprs) if hasattr(np, "trapezoid") else np.trapz(tprs, fprs))
    return round(area, 4)


def _compute_fpr_at_tpr(
    known_scores: list[float],
    unknown_scores: list[float],
    target_tpr: float = 0.95,
) -> float | None:
    """
    Compute false-positive rate at approximately target_tpr known-sample TPR from
    the tie-aware ROC curve (known=positive, unknown=negative).
    """
    if not known_scores or not unknown_scores:
        return None
    if not math.isfinite(target_tpr) or not (0.0 < target_tpr <= 1.0):
        raise ValueError(f"target_tpr must be in (0, 1]; got {target_tpr!r}.")
    points = _build_binary_roc_points(known_scores, unknown_scores)
    for fpr, tpr in points:
        if tpr + 1e-12 >= target_tpr:
            return round(float(fpr), 4)
    return 1.0


def _select_known_tpr_threshold(
    known_scores: list[float],
    target_tpr: float = 0.95,
) -> tuple[float, float]:
    """
    Select the highest knownness threshold achieving at least target_tpr retention
    on known validation scores under the `score >= threshold` acceptance rule.
    """
    if not known_scores:
        raise ValueError("Known-only calibration requires at least one known validation sample.")
    if not math.isfinite(target_tpr) or not (0.0 < target_tpr <= 1.0):
        raise ValueError(f"target_tpr must be in (0, 1]; got {target_tpr!r}.")
    cleaned: list[float] = []
    for val in known_scores:
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite known validation score encountered: {val!r}.")
        cleaned.append(fval)

    total = len(cleaned)
    unique_desc = sorted(set(cleaned), reverse=True)
    selected = unique_desc[-1]
    retained_tpr = 1.0
    for cand in unique_desc:
        tpr = sum(1 for s in cleaned if s >= cand) / total
        if tpr + 1e-12 >= target_tpr:
            selected = cand
            retained_tpr = tpr
            break
    return float(selected), round(retained_tpr, 4)


def _compute_oscr(
    known_scored: list[dict[str, Any]],
    unknown_scored: list[dict[str, Any]],
) -> tuple[float | None, list[dict[str, float]]]:
    """Tie-aware, endpoint-anchored Open-Set Classification Rate (OSCR) area and curve."""
    if not known_scored or not unknown_scored:
        return None, []
    unique_scores = sorted(
        {s["knownness"] for s in known_scored} | {s["knownness"] for s in unknown_scored}
    )
    thresholds = sorted({0.0, 1.0 + 1e-6} | set(unique_scores))
    fpr_to_max_ccr: dict[float, float] = {}
    curve: list[dict[str, float]] = []
    for thr in thresholds:
        ccr = sum(
            1 for s in known_scored
            if s["knownness"] >= thr and s["pred_closed"] == s["true_label"]
        ) / len(known_scored)
        fpr = sum(
            1 for s in unknown_scored
            if s["knownness"] >= thr
        ) / len(unknown_scored)
        fpr_r = round(fpr, 4)
        ccr_r = round(ccr, 4)
        fpr_to_max_ccr[fpr_r] = max(fpr_to_max_ccr.get(fpr_r, 0.0), ccr_r)
        curve.append({"threshold": round(min(1.0, float(thr)), 4), "fpr": fpr_r, "ccr": ccr_r})

    fpr_to_max_ccr.setdefault(0.0, 0.0)
    max_ccr = max(fpr_to_max_ccr.values(), default=0.0)
    fpr_to_max_ccr[1.0] = max(fpr_to_max_ccr.get(1.0, 0.0), max_ccr)

    sorted_fprs = sorted(fpr_to_max_ccr.keys())
    ys = [fpr_to_max_ccr[x] for x in sorted_fprs]
    area = float(np.trapezoid(ys, sorted_fprs) if hasattr(np, "trapezoid") else np.trapz(ys, sorted_fprs))
    curve_sorted = sorted(curve, key=lambda pt: (pt["fpr"], pt["ccr"]))
    return round(area, 4), curve_sorted


def _gather_split_known_unknown(
    manifest: dict[str, Any],
    split_key: str,
    known_classes: set[str],
    max_per_class: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    unknown_classes = set(manifest.get("unknown_classes", []))
    k_by_cls: dict[str, list[dict[str, Any]]] = {}
    u_recs: list[dict[str, Any]] = []
    for rec in manifest["rois"].get(split_key, []):
        if rec["class_name"] in known_classes:
            k_by_cls.setdefault(rec["class_name"], []).append(rec)
        elif rec["class_name"] in unknown_classes or rec["role"] == "unknown":
            u_recs.append(rec)
    k_recs = [r for _, recs in sorted(k_by_cls.items()) for r in recs[:max_per_class]]
    return k_recs, u_recs[: max_per_class * max(1, len(unknown_classes))]


def calibrate_open_set_threshold(
    checkpoint_path: Path,
    manifest_path: Path,
    threshold: float | None = None,
    max_per_class: int = 120,
    save_calibration: bool = True,
    calibration_method: str = "known_tpr_95",
    target_tpr: float = 0.95,
    manifest_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Calibrate the open-set rejection threshold strictly on source validation ('val')
    data and freeze it into the checkpoint. Never reads 'test'.

    - `known_tpr_95` (default): known-only calibration; selects threshold retaining
      approximately `target_tpr` (95%) of validation known RoIs without reading unknowns.
    - `youden_j`: legacy mode requiring both known and unknown validation RoIs.
    """
    if threshold is None and calibration_method not in {"known_tpr_95", "youden_j"}:
        raise ValueError(
            f"Unsupported calibration_method '{calibration_method}'. Expected 'known_tpr_95' or 'youden_j'."
        )

    model, payload, device = load_meta_checkpoint(checkpoint_path)
    known_classes = set(payload.get("head_classes") or payload.get("prototypes", {}).keys())
    if not known_classes:
        raise ValueError("Checkpoint has no class prototypes or head classes.")

    manifest = manifest_data if manifest_data is not None else json.loads(manifest_path.read_text(encoding="utf-8"))
    cal_known, cal_unknown = _gather_split_known_unknown(
        manifest, split_key="val", known_classes=known_classes, max_per_class=max_per_class
    )
    if not cal_known:
        raise ValueError(
            "Open-set calibration requires known samples in the validation ('val') split."
        )

    cal_k_scored, _ = _score_records_for_checkpoint(model, payload, cal_known, device, domain_name="source_clean")

    if threshold is None:
        if calibration_method == "known_tpr_95":
            selected_threshold, val_known_tpr = _select_known_tpr_threshold(
                [s["knownness"] for s in cal_k_scored],
                target_tpr=target_tpr,
            )
            calibration_mode = "known_tpr_95"
            method_recorded = "known_tpr_95"
            uses_unknown_samples = False
            val_unknown_count = 0
            target_known_tpr_meta: float | None = float(target_tpr)
            is_calibrated = True
        else:
            if not cal_unknown:
                raise ValueError(
                    "Youden's J calibration requires both known and unknown samples in the validation ('val') split."
                )
            cal_u_scored, _ = _score_records_for_checkpoint(
                model, payload, cal_unknown, device, domain_name="source_clean"
            )
            calibration_mode = "youden_j_calibrated"
            method_recorded = "youden_j"
            best_j = -1.0
            best_thr = 0.5
            for cand in np.linspace(0.10, 0.90, 81):
                udr = sum(1 for s in cal_u_scored if s["knownness"] < cand) / len(cal_u_scored)
                fpr_known = sum(1 for s in cal_k_scored if s["knownness"] < cand) / len(cal_k_scored)
                j_score = udr - fpr_known
                if j_score > best_j:
                    best_j = j_score
                    best_thr = float(cand)
            selected_threshold = round(best_thr, 3)
            val_known_tpr = round(
                sum(1 for s in cal_k_scored if s["knownness"] >= selected_threshold) / len(cal_k_scored),
                4,
            )
            uses_unknown_samples = True
            val_unknown_count = len(cal_u_scored)
            target_known_tpr_meta = None
            is_calibrated = True
    else:
        selected_threshold = float(threshold)
        if not math.isfinite(selected_threshold):
            raise ValueError(f"Manual threshold must be finite; got {threshold!r}.")
        calibration_mode = "manual"
        method_recorded = "manual"
        uses_unknown_samples = False
        val_unknown_count = 0
        target_known_tpr_meta = None
        val_known_tpr = round(
            sum(1 for s in cal_k_scored if s["knownness"] >= selected_threshold) / len(cal_k_scored),
            4,
        )
        is_calibrated = False

    if save_calibration:
        payload["calibrated_threshold"] = selected_threshold
        payload["calibration_info"] = {
            "calibrated": is_calibrated,
            "mode": calibration_mode,
            "calibration_method": method_recorded,
            "calibration_split": "val",
            "uses_unknown_samples": uses_unknown_samples,
            "target_known_tpr": target_known_tpr_meta,
            "val_known_tpr": val_known_tpr,
            "val_known_count": len(cal_k_scored),
            "val_unknown_count": val_unknown_count,
        }
        _atomic_torch_save(payload, checkpoint_path)

    return {
        "threshold": selected_threshold,
        "calibration_mode": calibration_mode,
        "calibration_method": method_recorded,
        "calibrated": is_calibrated,
        "calibration_split": "val",
        "uses_unknown_samples": uses_unknown_samples,
        "target_known_tpr": target_known_tpr_meta,
        "val_known_tpr": val_known_tpr,
        "val_known_count": len(cal_k_scored),
        "val_unknown_count": val_unknown_count,
    }


def evaluate_open_set(
    checkpoint_path: Path,
    manifest_path: Path,
    threshold: float | None = None,
    domain_name: str = "source_clean",
    max_per_class: int = 120,
    explicit_known_records: list[dict[str, Any]] | None = None,
    explicit_unknown_records: list[dict[str, Any]] | None = None,
    manifest_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate a checkpoint strictly on the held-out 'test' split using either an explicit
    threshold (e.g. 0.0 for closed-set baselines) or the frozen validation-calibrated
    threshold stored in the checkpoint. Never modifies the checkpoint.
    """
    model, payload, device = load_meta_checkpoint(checkpoint_path)
    known_classes = set(payload.get("head_classes") or payload.get("prototypes", {}).keys())
    if not known_classes:
        raise ValueError("Checkpoint has no class prototypes or head classes.")

    cal_info = payload.get("calibration_info", {})
    if threshold is None:
        if not cal_info.get("calibrated"):
            raise ValueError(
                "Checkpoint threshold is not calibrated. Run calibrate_open_set_threshold on validation data first."
            )
        selected_threshold = float(payload["calibrated_threshold"])
        calibration_mode = str(cal_info.get("mode", "frozen_val_calibrated"))
        calibration_method_used = str(cal_info.get("calibration_method") or calibration_mode)
    else:
        selected_threshold = float(threshold)
        calibration_mode = "explicit_threshold"
        calibration_method_used = "explicit_threshold"

    if explicit_known_records is not None and explicit_unknown_records is not None:
        test_known = [r for r in explicit_known_records if r["class_name"] in known_classes]
        test_unknown = list(explicit_unknown_records)
    else:
        manifest = manifest_data if manifest_data is not None else json.loads(manifest_path.read_text(encoding="utf-8"))
        test_known, test_unknown = _gather_split_known_unknown(
            manifest, split_key="test", known_classes=known_classes, max_per_class=max_per_class
        )
    if not test_known or not test_unknown:
        raise ValueError(
            "Open-set evaluation requires both known and unknown samples in the 'test' split."
        )

    test_k_scored, eval_known_labels = _score_records_for_checkpoint(
        model, payload, test_known, device, domain_name=domain_name
    )
    test_u_scored, _ = _score_records_for_checkpoint(
        model, payload, test_unknown, device, domain_name=domain_name
    )

    all_cm_labels = eval_known_labels + ["UNKNOWN"]
    cm = [[0 for _ in all_cm_labels] for _ in all_cm_labels]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(all_cm_labels)}

    y_true_open: list[str] = []
    y_pred_open: list[str] = []

    for s in test_k_scored:
        pred = s["pred_closed"] if s["knownness"] >= selected_threshold else "UNKNOWN"
        y_true_open.append(s["true_label"])
        y_pred_open.append(pred)
        cm[label_to_idx[s["true_label"]]][label_to_idx[pred]] += 1

    for s in test_u_scored:
        pred = s["pred_closed"] if s["knownness"] >= selected_threshold else "UNKNOWN"
        y_true_open.append("UNKNOWN")
        y_pred_open.append(pred)
        cm[label_to_idx["UNKNOWN"]][label_to_idx[pred]] += 1

    udr = sum(1 for s in test_u_scored if s["knownness"] < selected_threshold) / len(test_u_scored)
    unknown_false_accept = 1.0 - udr
    known_false_reject = sum(1 for s in test_k_scored if s["knownness"] < selected_threshold) / len(test_k_scored)
    closed_acc = sum(1 for s in test_k_scored if s["pred_closed"] == s["true_label"]) / len(test_k_scored)

    known_scores_test = [s["knownness"] for s in test_k_scored]
    unknown_scores_test = [s["knownness"] for s in test_u_scored]
    auroc = _compute_auroc(known_scores_test, unknown_scores_test)
    fpr_at_95_tpr = _compute_fpr_at_tpr(known_scores_test, unknown_scores_test, target_tpr=0.95)
    oscr, oscr_curve = _compute_oscr(test_k_scored, test_u_scored)
    open_cls_metrics = _compute_classification_metrics(y_true_open, y_pred_open, all_cm_labels)

    out_metrics = {
        "threshold": selected_threshold,
        "calibration_mode": calibration_mode,
        "calibration_method": calibration_method_used,
        "domain": domain_name,
        "auroc": auroc,
        "fpr_at_95_tpr": fpr_at_95_tpr,
        "oscr": oscr,
        "unknown_detection_rate": round(udr, 4),
        "false_positive_rate": round(known_false_reject, 4),
        "unknown_false_accept_rate": round(unknown_false_accept, 4),
        "closed_set_accuracy": round(closed_acc, 4),
        "precision": open_cls_metrics["precision"],
        "recall": open_cls_metrics["recall"],
        "f1": open_cls_metrics["f1"],
        "accuracy": open_cls_metrics["accuracy"],
        "known_evaluated": len(test_k_scored),
        "unknown_evaluated": len(test_u_scored),
        "confusion_matrix": {
            "labels": all_cm_labels,
            "matrix": cm,
        },
        "oscr_curve": oscr_curve,
    }
    _assert_finite_metrics(out_metrics, context="evaluate_open_set")
    return out_metrics


def calibrate_and_evaluate_open_set(
    checkpoint_path: Path,
    manifest_path: Path,
    threshold: float | None = None,
    domain_name: str = "source_clean",
    max_per_class: int = 120,
    save_calibration: bool = True,
    calibration_method: str = "known_tpr_95",
    target_tpr: float = 0.95,
) -> dict[str, Any]:
    """
    Calibrate rejection threshold strictly on validation ('val') data,
    freeze it, and evaluate on held-out 'test' RoIs.
    """
    cal = calibrate_open_set_threshold(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        threshold=threshold,
        max_per_class=max_per_class,
        save_calibration=save_calibration,
        calibration_method=calibration_method,
        target_tpr=target_tpr,
    )
    res = evaluate_open_set(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        threshold=cal["threshold"],
        domain_name=domain_name,
        max_per_class=max_per_class,
    )
    res["calibration_mode"] = cal["calibration_mode"]
    res["calibration_method"] = cal["calibration_method"]
    res["uses_unknown_samples"] = cal["uses_unknown_samples"]
    res["target_known_tpr"] = cal["target_known_tpr"]
    res["val_known_tpr"] = cal["val_known_tpr"]
    res["val_known_count"] = cal["val_known_count"]
    res["val_unknown_count"] = cal["val_unknown_count"]
    return res


def predict_crop_open_set(
    checkpoint_path: Path,
    image: Image.Image,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    """Classify a single image or RoI crop using MetaXRay checkpoint and frozen/override threshold."""
    model, payload, device = load_meta_checkpoint(checkpoint_path)
    novel_set = set(payload.get("novel_classes", []))
    threshold = (
        threshold_override
        if threshold_override is not None
        else float(payload.get("calibrated_threshold", 0.55))
    )

    tensor = _tensor_from_pil(image, train=False).unsqueeze(0).to(device)
    model_kind = payload.get("model_kind", "")

    if (
        model_kind in {"conventional_baseline", "conventional_finetuned"}
        and payload.get("head_state_dict")
        and payload.get("head_classes")
    ):
        head_classes = list(payload["head_classes"])
        head = nn.Linear(model.embedding_dim, len(head_classes)).to(device)
        head.load_state_dict({k: v.to(device) for k, v in payload["head_state_dict"].items()})
        head.eval()
        with torch.no_grad():
            emb = model(tensor)
            probs = F.softmax(head(emb), dim=-1).squeeze(0)
            sorted_vals, sorted_idx = torch.sort(probs, descending=True)
        max_sim = float(sorted_vals[0].item())
        knownness = max_sim
        top_label = head_classes[int(sorted_idx[0].item())]
    else:
        prototypes: dict[str, torch.Tensor] = {
            k: v.to(device) for k, v in payload.get("prototypes", {}).items()
        }
        if not prototypes:
            raise ValueError("Checkpoint contains no prototypes.")
        class_names = list(prototypes.keys())
        proto_mat = torch.stack([prototypes[c] for c in class_names], dim=0).to(device)
        with torch.no_grad():
            emb = model(tensor)
            sims = (emb @ proto_mat.T).squeeze(0)
            sorted_vals, sorted_idx = torch.sort(sims, descending=True)
        max_sim = float(sorted_vals[0].item())
        second_sim = float(sorted_vals[1].item()) if len(sorted_vals) > 1 else 0.0
        margin = max(0.0, max_sim - second_sim)
        knownness = float(np.clip(0.85 * max_sim + 0.15 * margin, 0.0, 1.0))
        top_label = class_names[int(sorted_idx[0].item())]

    novelty = 1.0 - knownness
    if knownness < threshold:
        decision = "UNKNOWN"
        category = "UNKNOWN"
        unknown_flag = True
    else:
        decision = top_label
        category = "NOVEL" if top_label in novel_set else "KNOWN"
        unknown_flag = False

    return {
        "decision": decision,
        "top_candidate": top_label,
        "category": category,
        "unknown_flag": unknown_flag,
        "similarity": round(max_sim, 4),
        "knownness": round(knownness, 4),
        "novelty": round(novelty, 4),
        "threshold": round(threshold, 4),
        "calibrated": bool(payload.get("calibration_info", {}).get("calibrated", False)),
    }
