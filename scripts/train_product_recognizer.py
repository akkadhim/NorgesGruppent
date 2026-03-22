from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


ROOT = Path("/workspace")
ANNOTATIONS_PATH = ROOT / "data" / "raw" / "train" / "annotations.json"
TRAIN_IMAGE_DIR = ROOT / "data" / "raw" / "train" / "images"
REFERENCE_MAP_PATH = ROOT / "data" / "processed" / "reference_map.json"
ARTIFACTS_DIR = ROOT / "artifacts" / "train"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--all-data", action="store_true")
    parser.add_argument("--init-weights", default="")
    parser.add_argument(
        "--architecture",
        choices=[
            "mobilenet_v3_small",
            "convnext_tiny",
            "convnext_small",
            "convnext_base",
            "efficientnet_v2_s",
            "efficientnet_v2_m",
            "efficientnet_v2_l",
        ],
        default="mobilenet_v3_small",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--classifier-mode", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--classifier-scale", type=float, default=24.0)
    parser.add_argument("--classifier-margin", type=float, default=0.2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epoch-samples", type=int, default=12000)
    parser.add_argument("--skip-train-eval", action="store_true")
    parser.add_argument("--name", default="product_recognizer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=50)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_annotations() -> dict:
    return json.loads(ANNOTATIONS_PATH.read_text())


def load_fold_ids(fold: int, split: str) -> set[int]:
    path = ROOT / "data" / "processed" / "folds" / f"fold_{fold}" / f"{split}_image_ids.txt"
    return {int(line.strip()) for line in path.read_text().splitlines() if line.strip()}


def image_path_from_id(image_id: int) -> Path:
    jpg = TRAIN_IMAGE_DIR / f"img_{image_id:05d}.jpg"
    jpeg = TRAIN_IMAGE_DIR / f"img_{image_id:05d}.jpeg"
    return jpg if jpg.exists() else jpeg


class CropRecordDataset(Dataset):
    def __init__(self, records: list[dict], transform):
        self.records = records
        self.transform = transform
        self.image_cache: dict[str, Image.Image] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, path: str) -> Image.Image:
        cached = self.image_cache.get(path)
        if cached is None:
            cached = Image.open(path).convert("RGB")
            self.image_cache[path] = cached
        return cached

    def __getitem__(self, idx: int):
        record = self.records[idx]
        if record["kind"] == "reference":
            image = self._load_image(record["path"]).copy()
        else:
            image = self._load_image(record["path"])
            width, height = image.size
            x, y, w, h = record["bbox"]
            pad = record["pad_ratio"]
            pad_x = w * pad
            pad_y = h * pad
            left = max(0, int(round(x - pad_x)))
            top = max(0, int(round(y - pad_y)))
            right = min(width, int(round(x + w + pad_x)))
            bottom = min(height, int(round(y + h + pad_y)))
            image = image.crop((left, top, right, bottom))
        return self.transform(image), int(record["category_id"])


class ProductRecognizer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embed_dim: int,
        architecture: str,
        classifier_mode: str,
        classifier_scale: float,
        classifier_margin: float,
    ):
        super().__init__()
        self.backbone, in_features = build_backbone(architecture, pretrained=True)
        self.architecture = architecture
        self.embed = nn.Linear(in_features, embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.classifier_mode = classifier_mode
        self.classifier_scale = classifier_scale
        self.classifier_margin = classifier_margin

    def compute_logits(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        if self.classifier_mode == "cosine":
            weights = torch.nn.functional.normalize(self.classifier.weight, dim=1)
            logits = torch.matmul(embeddings, weights.t())
            if labels is not None and self.training and self.classifier_margin > 0.0:
                margin = torch.zeros_like(logits)
                margin.scatter_(1, labels.unsqueeze(1), self.classifier_margin)
                logits = logits - margin
            return logits * self.classifier_scale
        return self.classifier(embeddings)

    def forward(self, images: torch.Tensor, labels: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(images)
        embeddings = self.embed(feats)
        embeddings = torch.nn.functional.normalize(embeddings, dim=1)
        logits = self.compute_logits(embeddings, labels=labels)
        return logits, embeddings


def build_backbone(architecture: str, pretrained: bool) -> tuple[nn.Module, int]:
    if architecture == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Identity()
        return model, in_features
    if architecture == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier = nn.Identity()
        return nn.Sequential(model, nn.Flatten(1)), in_features
    if architecture == "convnext_small":
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        model = models.convnext_small(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier = nn.Identity()
        return nn.Sequential(model, nn.Flatten(1)), in_features
    if architecture == "convnext_base":
        weights = models.ConvNeXt_Base_Weights.DEFAULT if pretrained else None
        model = models.convnext_base(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier = nn.Identity()
        return nn.Sequential(model, nn.Flatten(1)), in_features
    if architecture == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
        return model, in_features
    if architecture == "efficientnet_v2_m":
        weights = models.EfficientNet_V2_M_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_m(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
        return model, in_features
    if architecture == "efficientnet_v2_l":
        weights = models.EfficientNet_V2_L_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_l(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
        return model, in_features
    raise ValueError(f"Unsupported architecture: {architecture}")


def build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.55, 1.0)),
            transforms.RandomApply([transforms.ColorJitter(0.25, 0.25, 0.25, 0.08)], p=0.8),
            transforms.RandomHorizontalFlip(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return train_transform, eval_transform


def build_records(args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    annotations = load_annotations()
    reference_map = json.loads(REFERENCE_MAP_PATH.read_text())["reference_map"]

    if args.all_data:
        train_ids = {image["id"] for image in annotations["images"]}
        val_ids: set[int] = set()
    else:
        if args.fold < 0:
            raise ValueError("Specify --fold or --all-data")
        train_ids = load_fold_ids(args.fold, "train")
        val_ids = load_fold_ids(args.fold, "val")

    train_records: list[dict] = []
    val_records: list[dict] = []

    for annotation in annotations["annotations"]:
        image_id = int(annotation["image_id"])
        record = {
            "kind": "crop",
            "path": str(image_path_from_id(image_id)),
            "bbox": annotation["bbox"],
            "category_id": int(annotation["category_id"]),
            "pad_ratio": 0.08,
        }
        if image_id in train_ids:
            train_records.append(record)
        elif image_id in val_ids:
            val_records.append(record)

    prototype_support: list[dict] = []
    for category_id, item in reference_map.items():
        class_id = int(category_id)
        for rel_path in item["images"]:
            path = ROOT / rel_path
            if not path.exists():
                continue
            reference_record = {
                "kind": "reference",
                "path": str(path),
                "category_id": class_id,
            }
            train_records.append(reference_record)
            prototype_support.append(reference_record)

    for annotation in annotations["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id not in train_ids:
            continue
        prototype_support.append(
            {
                "kind": "crop",
                "path": str(image_path_from_id(image_id)),
                "bbox": annotation["bbox"],
                "category_id": int(annotation["category_id"]),
                "pad_ratio": 0.08,
            }
        )

    return train_records, val_records, prototype_support


@torch.inference_mode()
def evaluate(model: ProductRecognizer, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total = 0
    correct1 = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, _ = model(images)
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)
        total += labels.numel()
        correct1 += (preds == labels).sum().item()
        loss_sum += float(loss.item()) * labels.numel()
    if total == 0:
        return {"loss": 0.0, "top1": 0.0}
    return {"loss": loss_sum / total, "top1": correct1 / total}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    train_records, val_records, prototype_support = build_records(args)
    annotations = load_annotations()
    num_classes = len(annotations["categories"])
    print(
        json.dumps(
            {
                "stage": "dataset_ready",
                "train_records": len(train_records),
                "val_records": len(val_records),
                "prototype_support": len(prototype_support),
                "architecture": args.architecture,
                "device": str(device),
            }
        ),
        flush=True,
    )

    train_transform, eval_transform = build_transforms(args.image_size)
    train_dataset = CropRecordDataset(train_records, train_transform)
    eval_train_dataset = CropRecordDataset(train_records, eval_transform)
    val_dataset = CropRecordDataset(val_records, eval_transform)

    counts = Counter(record["category_id"] for record in train_records)
    sample_weights = [1.0 / math.sqrt(counts[record["category_id"]]) for record in train_records]
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=min(len(sample_weights), args.epoch_samples),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    eval_train_loader = DataLoader(
        eval_train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = ProductRecognizer(
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        architecture=args.architecture,
        classifier_mode=args.classifier_mode,
        classifier_scale=args.classifier_scale,
        classifier_margin=args.classifier_margin,
    ).to(device)
    if args.init_weights:
        init_artifact = torch.load(args.init_weights, map_location="cpu")
        if str(init_artifact.get("architecture", args.architecture)) != args.architecture:
            raise ValueError("Init weights architecture does not match requested architecture")
        if int(init_artifact.get("embed_dim", args.embed_dim)) != args.embed_dim:
            raise ValueError("Init weights embed_dim does not match requested embed_dim")
        model.load_state_dict(init_artifact["state_dict"], strict=False)
        print(
            json.dumps(
                {
                    "stage": "init_weights_loaded",
                    "path": args.init_weights,
                    "architecture": args.architecture,
                    "embed_dim": args.embed_dim,
                }
            ),
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    run_dir = ARTIFACTS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    history: list[dict[str, float]] = []
    best_metric = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_count = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits, _ = model(images, labels=labels)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_size = labels.numel()
            running_loss += float(loss.item()) * batch_size
            running_count += batch_size
            if args.log_interval > 0 and (running_count // max(1, args.batch_size)) % args.log_interval == 0:
                print(
                    json.dumps(
                        {
                            "stage": "train_batch",
                            "epoch": epoch,
                            "samples_seen": running_count,
                            "epoch_samples": min(len(sample_weights), args.epoch_samples),
                            "avg_loss": running_loss / max(1, running_count),
                        }
                    ),
                    flush=True,
                )
        scheduler.step()

        train_loss = running_loss / max(1, running_count)
        train_metrics = {"loss": 0.0, "top1": 0.0}
        if not args.skip_train_eval:
            print(json.dumps({"stage": "eval_train", "epoch": epoch}), flush=True)
            train_metrics = evaluate(model, eval_train_loader, device)
        print(json.dumps({"stage": "eval_val", "epoch": epoch}), flush=True)
        val_metrics = evaluate(model, val_loader, device)
        metric = val_metrics["top1"] if len(val_dataset) else train_metrics["top1"]
        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_top1": train_metrics["top1"],
            "val_top1": val_metrics["top1"],
            "val_loss": val_metrics["loss"],
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary), flush=True)

        state = {
            "architecture": args.architecture,
            "image_size": args.image_size,
            "embed_dim": args.embed_dim,
            "classifier_mode": args.classifier_mode,
            "classifier_scale": args.classifier_scale,
            "classifier_margin": args.classifier_margin,
            "num_classes": num_classes,
            "state_dict": model.state_dict(),
            "history": history,
            "prototype_support": prototype_support,
            "train_records_count": len(train_records),
            "val_records_count": len(val_records),
            "fold": None if args.all_data else args.fold,
            "all_data": args.all_data,
        }
        torch.save(state, run_dir / "last.pt")
        if metric > best_metric:
            best_metric = metric
            torch.save(state, best_path)

    summary = {
        "run_dir": str(run_dir),
        "best_weights": str(best_path),
        "last_weights": str(run_dir / "last.pt"),
        "best_metric": best_metric,
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
