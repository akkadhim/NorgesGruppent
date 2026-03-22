from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms


ROOT = Path("/workspace")
SUBMISSION_SOURCE_DIR = ROOT / "submission"
OUTPUT_DIR = ROOT / "artifacts" / "submission"
ANNOTATIONS_PATH = ROOT / "data" / "raw" / "train" / "annotations.json"
REFERENCE_MAP_PATH = ROOT / "data" / "processed" / "reference_map.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--extra-weights", nargs="*", default=[])
    parser.add_argument("--mode", choices=["legacy_rerank", "recognizer"], default="legacy_rerank")
    parser.add_argument("--recognizer-weights", default="")
    parser.add_argument("--recognizer-fold", type=int, default=-1)
    parser.add_argument("--recognizer-all-data", action="store_true")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--detector-imgsz", nargs="*", type=int, default=[])
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--recognizer-sim-thresh", type=float, default=0.72)
    parser.add_argument("--recognizer-det-score-thresh", type=float, default=0.12)
    parser.add_argument("--recognizer-pad-ratios", default="0.04,0.08,0.12")
    parser.add_argument("--recognizer-max-train-crops-per-class", type=int, default=8)
    parser.add_argument("--disable-recognizer", action="store_true")
    parser.add_argument("--rerank-sim-thresh", type=float, default=0.75)
    parser.add_argument("--rerank-det-score-thresh", type=float, default=0.05)
    parser.add_argument("--rerank-pad-ratio", type=float, default=0.08)
    parser.add_argument("--disable-rerank", action="store_true")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    return parser.parse_args()


def zip_directory(source_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(source_dir.rglob("*")):
            if path.is_file() and path.name != zip_path.name:
                zf.write(path, path.relative_to(source_dir))


def select_artifact_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda:0")
            return torch.device("cuda:0")
        except Exception:
            pass
    return torch.device("cpu")


def _image_path_from_id(image_id: int) -> Path:
    jpg = ROOT / "data" / "raw" / "train" / "images" / f"img_{image_id:05d}.jpg"
    jpeg = ROOT / "data" / "raw" / "train" / "images" / f"img_{image_id:05d}.jpeg"
    return jpg if jpg.exists() else jpeg


def _crop_image(image_path: Path, bbox: list[float], pad_ratio: float = 0.08) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    x, y, w, h = bbox
    pad_x = w * pad_ratio
    pad_y = h * pad_ratio
    left = max(0, int(round(x - pad_x)))
    top = max(0, int(round(y - pad_y)))
    right = min(width, int(round(x + w + pad_x)))
    bottom = min(height, int(round(y + h + pad_y)))
    return image.crop((left, top, right, bottom))


def _load_support_ids(fold: int) -> set[int]:
    path = ROOT / "data" / "processed" / "folds" / f"fold_{fold}" / "train_image_ids.txt"
    return {int(line.strip()) for line in path.read_text().splitlines() if line.strip()}


def build_feature_backbone(architecture: str, pretrained: bool):
    if architecture == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    if architecture == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier = torch.nn.Identity()
        return torch.nn.Sequential(model, torch.nn.Flatten(1)), in_features
    if architecture == "convnext_small":
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        model = models.convnext_small(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier = torch.nn.Identity()
        return torch.nn.Sequential(model, torch.nn.Flatten(1)), in_features
    if architecture == "convnext_base":
        weights = models.ConvNeXt_Base_Weights.DEFAULT if pretrained else None
        model = models.convnext_base(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier = torch.nn.Identity()
        return torch.nn.Sequential(model, torch.nn.Flatten(1)), in_features
    if architecture == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    if architecture == "efficientnet_v2_m":
        weights = models.EfficientNet_V2_M_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_m(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    if architecture == "efficientnet_v2_l":
        weights = models.EfficientNet_V2_L_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_l(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    raise ValueError(f"Unsupported recognizer architecture: {architecture}")


def build_legacy_rerank_artifacts(output_dir: Path) -> dict[str, object]:
    device = select_artifact_device()
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    backbone = torch.nn.Sequential(model.features, model.avgpool, torch.nn.Flatten()).to(device)
    backbone.eval()
    transform = weights.transforms()

    reference_map = json.loads(REFERENCE_MAP_PATH.read_text())["reference_map"]
    per_class: dict[int, list[torch.Tensor]] = {}

    with torch.inference_mode():
        for category_id, item in reference_map.items():
            class_id = int(category_id)
            for rel_path in item["images"]:
                image_path = ROOT / rel_path
                if not image_path.exists():
                    continue
                image = Image.open(image_path).convert("RGB")
                tensor = transform(image).unsqueeze(0).to(device)
                feat = backbone(tensor)
                feat = torch.nn.functional.normalize(feat, dim=1).squeeze(0).cpu()
                per_class.setdefault(class_id, []).append(feat)

    class_ids = sorted(per_class)
    prototypes = torch.stack([torch.stack(per_class[class_id], dim=0).mean(dim=0) for class_id in class_ids], dim=0)
    prototypes = torch.nn.functional.normalize(prototypes, dim=1)

    torch.save(
        {
            "class_ids": class_ids,
            "prototypes": prototypes,
            "backbone_state_dict": model.state_dict(),
        },
        output_dir / "rerank_legacy.pt",
    )
    return {
        "enabled": True,
        "class_count": len(class_ids),
        "artifact_path": str(output_dir / "rerank_legacy.pt"),
    }


def build_recognizer_artifacts(
    output_dir: Path,
    weights_path: Path | None,
    fold: int,
    all_data: bool,
    max_train_crops_per_class: int,
) -> dict[str, object]:
    artifact = None
    if weights_path is not None:
        artifact = torch.load(weights_path, map_location="cpu")

    device = select_artifact_device()
    architecture = str(artifact.get("architecture", "mobilenet_v3_small")) if artifact is not None else "mobilenet_v3_small"
    classifier_mode = str(artifact.get("classifier_mode", "linear")) if artifact is not None else "linear"
    classifier_scale = float(artifact.get("classifier_scale", 1.0)) if artifact is not None else 1.0
    classifier_margin = float(artifact.get("classifier_margin", 0.0)) if artifact is not None else 0.0
    model, in_features = build_feature_backbone(architecture, pretrained=artifact is None)
    annotations = json.loads(ANNOTATIONS_PATH.read_text())
    num_classes = len(annotations["categories"])
    embed_dim = int(artifact["embed_dim"]) if artifact is not None else in_features
    embed = torch.nn.Linear(in_features, embed_dim)
    classifier = torch.nn.Linear(embed_dim, num_classes)
    if artifact is not None:
        state_dict = artifact["state_dict"]
        model.load_state_dict({key.removeprefix("backbone."): value for key, value in state_dict.items() if key.startswith("backbone.")})
        embed.load_state_dict({key.removeprefix("embed."): value for key, value in state_dict.items() if key.startswith("embed.")})
        classifier.load_state_dict({key.removeprefix("classifier."): value for key, value in state_dict.items() if key.startswith("classifier.")})
    else:
        embed.weight.data.zero_()
        embed.bias.data.zero_()
        eye = torch.eye(embed_dim, in_features)
        embed.weight.data[: eye.shape[0], : eye.shape[1]] = eye
        classifier.weight.data.zero_()
        classifier.bias.data.zero_()
    model = model.to(device).eval()
    embed = embed.to(device).eval()
    classifier = classifier.to(device).eval()
    transform = transforms.Compose(
        [
            transforms.Resize(int((artifact["image_size"] if artifact is not None else 224) * 1.15)),
            transforms.CenterCrop(int(artifact["image_size"] if artifact is not None else 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    batch_size = 32 if device.type == "cuda" else 16

    reference_map = json.loads(REFERENCE_MAP_PATH.read_text())["reference_map"]
    support_ids = {image["id"] for image in annotations["images"]} if all_data else _load_support_ids(fold)
    per_class: dict[int, list[torch.Tensor]] = {category["id"]: [] for category in annotations["categories"]}

    def encode_batch(images: list[Image.Image]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if not images:
            return [], []
        tensor = torch.stack([transform(image) for image in images], dim=0).to(device)
        with torch.inference_mode():
            features = model(tensor)
            embedding = embed(features)
            embedding = torch.nn.functional.normalize(embedding, dim=1)
            logits = classifier(embedding)
        embeddings = [item.cpu() for item in embedding]
        logits_list = [item.cpu() for item in logits]
        return embeddings, logits_list

    pending_class_ids: list[int] = []
    pending_images: list[Image.Image] = []

    def flush_pending() -> None:
        nonlocal pending_class_ids, pending_images
        embeddings, _ = encode_batch(pending_images)
        for class_id, embedding in zip(pending_class_ids, embeddings):
            per_class[class_id].append(embedding)
        pending_class_ids = []
        pending_images = []

    for category_id, item in reference_map.items():
        class_id = int(category_id)
        for rel_path in item["images"]:
            image_path = ROOT / rel_path
            if not image_path.exists():
                continue
            pending_class_ids.append(class_id)
            pending_images.append(Image.open(image_path).convert("RGB"))
            if len(pending_images) >= batch_size:
                flush_pending()
    if pending_images:
        flush_pending()

    train_support_counts = {category["id"]: 0 for category in annotations["categories"]}
    pending_class_ids = []
    pending_images = []
    for annotation in annotations["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id not in support_ids:
            continue
        class_id = int(annotation["category_id"])
        if train_support_counts[class_id] >= max_train_crops_per_class:
            continue
        crop = _crop_image(_image_path_from_id(image_id), annotation["bbox"], pad_ratio=0.08)
        pending_class_ids.append(class_id)
        pending_images.append(crop)
        train_support_counts[class_id] += 1
        if len(pending_images) >= batch_size:
            flush_pending()
    if pending_images:
        flush_pending()

    class_ids = sorted(per_class)
    prototypes = []
    for class_id in class_ids:
        feats = per_class[class_id]
        if feats:
            prototype = torch.stack(feats, dim=0).mean(dim=0)
        else:
            prototype = torch.zeros(embed_dim)
        norm = float(prototype.norm().item())
        if norm > 0:
            prototype = prototype / norm
        prototypes.append(prototype)
    prototypes = torch.stack(prototypes, dim=0)

    torch.save(
        {
            "architecture": architecture,
            "image_size": int(artifact["image_size"] if artifact is not None else 224),
            "embed_dim": embed_dim,
            "classifier_mode": classifier_mode,
            "classifier_scale": classifier_scale,
            "classifier_margin": classifier_margin,
            "num_classes": num_classes,
            "state_dict": {
                **{f"backbone.{key}": value.cpu() for key, value in model.state_dict().items()},
                **{f"embed.{key}": value.cpu() for key, value in embed.state_dict().items()},
                **{f"classifier.{key}": value.cpu() for key, value in classifier.state_dict().items()},
            },
            "class_ids": class_ids,
            "prototypes": prototypes,
            "support_counts": {str(class_id): len(per_class[class_id]) for class_id in class_ids},
        },
        output_dir / "product_recognizer.pt",
    )

    return {
        "enabled": True,
        "class_count": len(class_ids),
        "artifact_path": str(output_dir / "product_recognizer.pt"),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        for path in output_dir.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = Path(args.weights)
    detector_weights = [weights_path] + [Path(path) for path in args.extra_weights]
    for idx, detector_path in enumerate(detector_weights):
        target_name = "model.pt" if idx == 0 else f"model_{idx + 1}.pt"
        shutil.copy2(detector_path, output_dir / target_name)
    shutil.copy2(SUBMISSION_SOURCE_DIR / "run.py", output_dir / "run.py")

    categories = sorted(json.loads(ANNOTATIONS_PATH.read_text())["categories"], key=lambda item: item["id"])
    (output_dir / "categories.json").write_text(json.dumps(categories, indent=2))
    shutil.copy2(REFERENCE_MAP_PATH, output_dir / "reference_map.json")

    pad_ratios = [float(value.strip()) for value in args.recognizer_pad_ratios.split(",") if value.strip()]
    config = {
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "detectors": [
            {
                "weight_file": "model.pt" if idx == 0 else f"model_{idx + 1}.pt",
                **({"imgsz": args.detector_imgsz[idx]} if idx < len(args.detector_imgsz) else {}),
            }
            for idx in range(len(detector_weights))
        ],
        "recognizer": {"enabled": False},
        "rerank": {"enabled": False},
    }

    recognizer_summary = {"enabled": False}
    rerank_summary = {"enabled": False}
    if args.mode == "recognizer" and not args.disable_recognizer:
        config["recognizer"] = {
            "enabled": True,
            "similarity_threshold": args.recognizer_sim_thresh,
            "pad_ratios": pad_ratios,
            "artifact_file": "product_recognizer.pt",
            "classifier_weight": 0.60 if args.recognizer_weights else 0.0,
            "prototype_weight": 0.40 if args.recognizer_weights else 1.0,
        }
        recognizer_summary = build_recognizer_artifacts(
            output_dir,
            Path(args.recognizer_weights) if args.recognizer_weights else None,
            fold=args.recognizer_fold,
            all_data=args.recognizer_all_data,
            max_train_crops_per_class=args.recognizer_max_train_crops_per_class,
        )
    if args.mode == "legacy_rerank" and not args.disable_rerank:
        config["rerank"] = {
            "enabled": True,
            "similarity_threshold": args.rerank_sim_thresh,
            "detector_score_threshold": args.rerank_det_score_thresh,
            "pad_ratio": args.rerank_pad_ratio,
            "artifact_file": "rerank_legacy.pt",
        }
        rerank_summary = build_legacy_rerank_artifacts(output_dir)

    (output_dir / "config.json").write_text(json.dumps(config, indent=2))

    zip_path = output_dir / "submission.zip"
    zip_directory(output_dir, zip_path)

    summary = {
        "weights": [str(path) for path in detector_weights],
        "packaged_weights": [str(output_dir / item["weight_file"]) for item in config["detectors"]],
        "submission_zip": str(zip_path),
        "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
        "mode": args.mode,
        "rerank": rerank_summary,
        "recognizer": recognizer_summary,
    }
    (output_dir / "export_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
