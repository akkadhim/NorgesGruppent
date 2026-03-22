from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ROOT = Path("/workspace")


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], transform: transforms.Compose):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), str(path)


class CropDataset(Dataset):
    def __init__(self, image_dir: Path, predictions: list[dict], transform: transforms.Compose, pad_ratio: float):
        self.image_dir = image_dir
        self.predictions = predictions
        self.transform = transform
        self.pad_ratio = pad_ratio
        self.image_cache: dict[int, Image.Image] = {}

    def __len__(self) -> int:
        return len(self.predictions)

    def _image_path(self, image_id: int) -> Path:
        jpg = self.image_dir / f"img_{image_id:05d}.jpg"
        jpeg = self.image_dir / f"img_{image_id:05d}.jpeg"
        return jpg if jpg.exists() else jpeg

    def __getitem__(self, idx: int):
        pred = self.predictions[idx]
        image_id = int(pred["image_id"])
        if image_id not in self.image_cache:
            self.image_cache[image_id] = Image.open(self._image_path(image_id)).convert("RGB")
        image = self.image_cache[image_id]
        width, height = image.size

        x, y, w, h = [float(v) for v in pred["bbox"]]
        pad_x = w * self.pad_ratio
        pad_y = h * self.pad_ratio
        left = max(0, int(round(x - pad_x)))
        top = max(0, int(round(y - pad_y)))
        right = min(width, int(round(x + w + pad_x)))
        bottom = min(height, int(round(y + h + pad_y)))
        crop = image.crop((left, top, right, bottom))
        return self.transform(crop), idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--reference-map", default=str(ROOT / "data/processed/reference_map.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics-output", required=True)
    parser.add_argument("--ground-truth", default=str(ROOT / "data/raw/train/annotations.json"))
    parser.add_argument("--subset", default="")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pad-ratio", type=float, default=0.08)
    return parser.parse_args()


def build_backbone(device: torch.device):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    backbone = nn.Sequential(
        model.features,
        model.avgpool,
        nn.Flatten(),
    ).to(device)
    backbone.eval()
    transform = weights.transforms()
    return backbone, transform


@torch.inference_mode()
def embed_paths(paths: list[Path], transform, backbone, device: torch.device, batch_size: int) -> dict[str, np.ndarray]:
    loader = DataLoader(ImagePathDataset(paths, transform), batch_size=batch_size, shuffle=False, num_workers=0)
    embeddings: dict[str, np.ndarray] = {}
    for images, batch_paths in loader:
        feats = backbone(images.to(device))
        feats = torch.nn.functional.normalize(feats, dim=1).cpu().numpy()
        for path, feat in zip(batch_paths, feats):
            embeddings[path] = feat
    return embeddings


@torch.inference_mode()
def embed_predictions(predictions: list[dict], image_dir: Path, transform, backbone, device: torch.device, batch_size: int, pad_ratio: float) -> np.ndarray:
    loader = DataLoader(CropDataset(image_dir, predictions, transform, pad_ratio), batch_size=batch_size, shuffle=False, num_workers=0)
    output = np.zeros((len(predictions), 576), dtype=np.float32)
    for images, indices in loader:
        feats = backbone(images.to(device))
        feats = torch.nn.functional.normalize(feats, dim=1).cpu().numpy()
        output[np.array(indices)] = feats
    return output


def load_subset(path: str) -> set[int]:
    if not path:
        return set()
    return {int(line.strip()) for line in Path(path).read_text().splitlines() if line.strip()}


def build_gt_files(gt_path: Path, subset_ids: set[int]) -> tuple[Path, Path]:
    gt_full = json.loads(gt_path.read_text())
    cls_gt = {
        "images": [item for item in gt_full["images"] if not subset_ids or item["id"] in subset_ids],
        "annotations": [item for item in gt_full["annotations"] if not subset_ids or item["image_id"] in subset_ids],
        "categories": gt_full["categories"],
    }
    det_gt = {
        "images": cls_gt["images"],
        "annotations": [
            {
                "id": item["id"],
                "image_id": item["image_id"],
                "category_id": 0,
                "bbox": item["bbox"],
                "area": item["area"],
                "iscrowd": item.get("iscrowd", 0),
            }
            for item in cls_gt["annotations"]
        ],
        "categories": [{"id": 0, "name": "product", "supercategory": "product"}],
    }
    out_dir = ROOT / "artifacts" / "rerank_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_path = out_dir / "cls_gt.json"
    det_path = out_dir / "det_gt.json"
    cls_path.write_text(json.dumps(cls_gt))
    det_path.write_text(json.dumps(det_gt))
    return cls_path, det_path


def ap50(gt_path: Path, predictions: list[dict]) -> float:
    if not predictions:
        return 0.0
    coco_gt = COCO(str(gt_path))
    coco_dt = coco_gt.loadRes(predictions)
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.iouThrs = np.array([0.5])
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"]
    valid = precision[precision > -1]
    return float(valid.mean()) if valid.size else 0.0


def score_predictions(cls_gt_path: Path, det_gt_path: Path, predictions: list[dict]) -> dict:
    det_predictions = [
        {
            "image_id": item["image_id"],
            "category_id": 0,
            "bbox": item["bbox"],
            "score": item["score"],
        }
        for item in predictions
    ]
    classification_ap50 = ap50(cls_gt_path, predictions)
    detection_ap50 = ap50(det_gt_path, det_predictions)
    return {
        "detection_ap50": detection_ap50,
        "classification_ap50": classification_ap50,
        "hybrid_score": 0.7 * detection_ap50 + 0.3 * classification_ap50,
        "num_predictions": len(predictions),
    }


def main() -> None:
    args = parse_args()
    predictions = json.loads(Path(args.predictions).read_text())
    reference_map = json.loads(Path(args.reference_map).read_text())["reference_map"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    backbone, transform = build_backbone(device)

    reference_items = []
    reference_paths = []
    class_ids = []
    for category_id, item in reference_map.items():
        for rel_path in item["images"]:
            path = ROOT / rel_path
            if path.exists():
                reference_paths.append(path)
                reference_items.append((path, int(category_id)))
                class_ids.append(int(category_id))

    reference_embeddings = embed_paths(reference_paths, transform, backbone, device, args.batch_size)
    by_class: dict[int, list[np.ndarray]] = {}
    for path, category_id in reference_items:
        by_class.setdefault(category_id, []).append(reference_embeddings[str(path)])

    class_embedding_matrix = []
    class_id_list = []
    for category_id, feats in sorted(by_class.items()):
        class_id_list.append(category_id)
        class_embedding_matrix.append(np.mean(np.stack(feats, axis=0), axis=0))
    class_embedding_matrix = np.stack(class_embedding_matrix, axis=0)
    class_embedding_matrix /= np.linalg.norm(class_embedding_matrix, axis=1, keepdims=True)

    crop_embeddings = embed_predictions(
        predictions,
        Path(args.image_dir),
        transform,
        backbone,
        device,
        args.batch_size,
        args.pad_ratio,
    )

    similarities = crop_embeddings @ class_embedding_matrix.T
    nearest_idx = similarities.argmax(axis=1)
    nearest_scores = similarities[np.arange(len(predictions)), nearest_idx]
    nearest_classes = np.array([class_id_list[idx] for idx in nearest_idx])

    subset_ids = load_subset(args.subset)
    cls_gt_path, det_gt_path = build_gt_files(Path(args.ground_truth), subset_ids)

    baseline = score_predictions(cls_gt_path, det_gt_path, predictions)
    trials = [{"mode": "baseline", **baseline}]
    best_predictions = predictions
    best_score = baseline["hybrid_score"]
    best_meta = trials[0]

    for sim_thresh in [0.75, 0.80, 0.85, 0.90, 0.93]:
        for det_score_thresh in [0.05, 0.10, 0.15, 0.20, 0.30, 1.01]:
            reranked = []
            for pred, nearest_class, nearest_score in zip(predictions, nearest_classes, nearest_scores):
                item = dict(pred)
                if pred["score"] <= det_score_thresh and nearest_score >= sim_thresh:
                    item["category_id"] = int(nearest_class)
                reranked.append(item)
            scored = score_predictions(cls_gt_path, det_gt_path, reranked)
            trial = {
                "mode": "rerank_low_score",
                "similarity_threshold": sim_thresh,
                "detector_score_threshold": det_score_thresh,
                **scored,
            }
            trials.append(trial)
            if scored["hybrid_score"] > best_score:
                best_score = scored["hybrid_score"]
                best_predictions = reranked
                best_meta = trial

    for sim_thresh in [0.80, 0.85, 0.90, 0.93]:
        reranked = []
        for pred, nearest_class, nearest_score in zip(predictions, nearest_classes, nearest_scores):
            item = dict(pred)
            if nearest_score >= sim_thresh:
                item["category_id"] = int(nearest_class)
            reranked.append(item)
        scored = score_predictions(cls_gt_path, det_gt_path, reranked)
        trial = {
            "mode": "rerank_all",
            "similarity_threshold": sim_thresh,
            **scored,
        }
        trials.append(trial)
        if scored["hybrid_score"] > best_score:
            best_score = scored["hybrid_score"]
            best_predictions = reranked
            best_meta = trial

    Path(args.output).write_text(json.dumps(best_predictions))
    Path(args.metrics_output).write_text(
        json.dumps(
            {
                "best": best_meta,
                "baseline": baseline,
                "trials": sorted(trials, key=lambda item: item["hybrid_score"], reverse=True),
            },
            indent=2,
        )
    )
    print(json.dumps({"best": best_meta, "baseline": baseline}, indent=2))


if __name__ == "__main__":
    main()
