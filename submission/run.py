from pathlib import Path
import argparse
import json
import re

from PIL import Image
import numpy as np
import torch
from torchvision import models, transforms
from ultralytics import YOLO

try:
    from ensemble_boxes import weighted_boxes_fusion
    HAS_WBF = True
except ImportError:
    HAS_WBF = False


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())


_original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def image_id_from_path(path):
    match = re.search(r"img_(\d+)", path.stem)
    return int(match.group(1)) if match else int(path.stem)


def select_torch_device():
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda:0")
            return torch.device("cuda:0")
        except Exception:
            pass
    return torch.device("cpu")


def load_models():
    torch.load = patched_torch_load
    detector_configs = CONFIG.get("detectors") or [{"weight_file": "model.pt"}]
    return [YOLO(str(ROOT / item["weight_file"])) for item in detector_configs]


def build_feature_backbone(architecture):
    if architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[0].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    if architecture == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier = torch.nn.Identity()
        return torch.nn.Sequential(model, torch.nn.Flatten(1)), in_features
    if architecture == "convnext_small":
        model = models.convnext_small(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier = torch.nn.Identity()
        return torch.nn.Sequential(model, torch.nn.Flatten(1)), in_features
    if architecture == "convnext_base":
        model = models.convnext_base(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier = torch.nn.Identity()
        return torch.nn.Sequential(model, torch.nn.Flatten(1)), in_features
    if architecture == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    if architecture == "efficientnet_v2_m":
        model = models.efficientnet_v2_m(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    if architecture == "efficientnet_v2_l":
        model = models.efficientnet_v2_l(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
        return model, in_features
    raise ValueError(f"Unsupported recognizer architecture: {architecture}")


class ProductRecognizer:
    def __init__(self):
        recognizer_config = CONFIG.get("recognizer", {})
        self.enabled = bool(recognizer_config.get("enabled"))
        self.similarity_threshold = float(recognizer_config.get("similarity_threshold", 0.55))
        self.pad_ratios = [float(value) for value in recognizer_config.get("pad_ratios", [0.04, 0.08, 0.12])]
        self.classifier_weight = float(recognizer_config.get("classifier_weight", 0.55))
        self.prototype_weight = float(recognizer_config.get("prototype_weight", 0.45))
        self.device = select_torch_device()
        self.prototype_matrix = None
        self.class_ids = None
        self.transform = None
        self.backbone = None
        self.embed = None
        self.classifier = None
        self.classifier_mode = "linear"
        self.classifier_scale = 1.0

        if not self.enabled:
            return

        artifact_path = ROOT / recognizer_config.get("artifact_file", "product_recognizer.pt")
        if not artifact_path.exists():
            self.enabled = False
            return

        artifact = torch.load(artifact_path, map_location="cpu")
        self.class_ids = artifact["class_ids"]
        self.prototype_matrix = artifact["prototypes"].cpu().numpy()
        architecture = str(artifact.get("architecture", "mobilenet_v3_small"))
        image_size = int(artifact.get("image_size", 224))
        embed_dim = int(artifact.get("embed_dim", 512))
        num_classes = int(artifact.get("num_classes", len(self.class_ids)))
        self.classifier_mode = str(artifact.get("classifier_mode", "linear"))
        self.classifier_scale = float(artifact.get("classifier_scale", 1.0))

        self.transform = transforms.Compose(
            [
                transforms.Resize(int(image_size * 1.15), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

        backbone, in_features = build_feature_backbone(architecture)
        embed = torch.nn.Linear(in_features, embed_dim)
        classifier = torch.nn.Linear(embed_dim, num_classes)

        state_dict = artifact["state_dict"]
        backbone.load_state_dict({key.removeprefix("backbone."): value for key, value in state_dict.items() if key.startswith("backbone.")})
        embed.load_state_dict({key.removeprefix("embed."): value for key, value in state_dict.items() if key.startswith("embed.")})
        classifier.load_state_dict({key.removeprefix("classifier."): value for key, value in state_dict.items() if key.startswith("classifier.")})
        self.backbone = backbone.to(self.device).eval()
        self.embed = embed.to(self.device).eval()
        self.classifier = classifier.to(self.device).eval()

    def compute_classifier_logits(self, embeddings):
        if self.classifier_mode == "cosine":
            weight = torch.nn.functional.normalize(self.classifier.weight, dim=1)
            return torch.matmul(embeddings, weight.t()) * self.classifier_scale
        return self.classifier(embeddings)

    def rerank_predictions(self, image_path, predictions):
        if not self.enabled or not predictions:
            return predictions

        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        candidate_indices = []
        tensors = []
        mapping = []

        for index, prediction in enumerate(predictions):
            added = False
            for pad_ratio in self.pad_ratios:
                x, y, w, h = [float(value) for value in prediction["bbox"]]
                pad_x = w * pad_ratio
                pad_y = h * pad_ratio
                left = max(0, int(round(x - pad_x)))
                top = max(0, int(round(y - pad_y)))
                right = min(width, int(round(x + w + pad_x)))
                bottom = min(height, int(round(y + h + pad_y)))
                if right <= left or bottom <= top:
                    continue
                crop = image.crop((left, top, right, bottom))
                mapping.append(index)
                tensors.append(self.transform(crop))
                added = True
            if added:
                candidate_indices.append(index)

        if not tensors:
            return predictions

        batch_size = 64
        all_embeddings = []
        all_probabilities = []
        with torch.inference_mode():
            for start in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[start:start + batch_size], dim=0).to(self.device)
                if self.device.type == "cuda":
                    batch = batch.half()
                    self.backbone.half()
                    self.embed.half()
                    self.classifier.half()
                features = self.backbone(batch)
                embeddings = self.embed(features)
                embeddings = torch.nn.functional.normalize(embeddings, dim=1)
                logits = self.compute_classifier_logits(embeddings)
                probabilities = torch.softmax(logits.float(), dim=1).cpu()
                all_embeddings.append(embeddings.float().cpu())
                all_probabilities.append(probabilities)

        embeddings = torch.cat(all_embeddings, dim=0)
        probabilities = torch.cat(all_probabilities, dim=0)

        grouped_embeddings = {}
        grouped_probabilities = {}
        for crop_index, pred_index in enumerate(mapping):
            grouped_embeddings.setdefault(pred_index, []).append(embeddings[crop_index])
            grouped_probabilities.setdefault(pred_index, []).append(probabilities[crop_index])

        updated = [dict(item) for item in predictions]
        prototype_tensor = torch.from_numpy(self.prototype_matrix)
        class_ids_tensor = torch.tensor(self.class_ids, dtype=torch.long)
        for pred_index in candidate_indices:
            embedding = torch.stack(grouped_embeddings[pred_index], dim=0).mean(dim=0)
            embedding = torch.nn.functional.normalize(embedding.unsqueeze(0), dim=1).squeeze(0)
            probability = torch.stack(grouped_probabilities[pred_index], dim=0).mean(dim=0)
            similarities = torch.matmul(prototype_tensor, embedding)
            prototype_scores = (similarities + 1.0) / 2.0
            combined = self.classifier_weight * probability
            combined = combined.clone()
            combined[class_ids_tensor] += self.prototype_weight * prototype_scores
            best_index = int(torch.argmax(combined).item())
            best_similarity = float(similarities[class_ids_tensor == best_index].max().item()) if int((class_ids_tensor == best_index).sum().item()) else -1.0
            best_prob = float(probability[best_index].item())
            det_score = float(predictions[pred_index]["score"])
            yolo_cat = int(predictions[pred_index]["category_id"])

            if best_index == yolo_cat:
                updated[pred_index]["category_id"] = best_index
            elif det_score < 0.3:
                if best_similarity >= self.similarity_threshold or best_prob >= 0.25:
                    updated[pred_index]["category_id"] = best_index
            elif det_score < 0.7:
                if best_similarity >= (self.similarity_threshold + 0.05) or best_prob >= 0.35:
                    updated[pred_index]["category_id"] = best_index
            else:
                if best_similarity >= (self.similarity_threshold + 0.10) or best_prob >= 0.50:
                    updated[pred_index]["category_id"] = best_index
        return updated


def convert_result(result, image_id):
    predictions = []
    boxes = result.boxes
    xywh = boxes.xywh.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy()
    for box, score, category in zip(xywh, conf, cls):
        x_center, y_center, width, height = [float(value) for value in box]
        x = x_center - width / 2.0
        y = y_center - height / 2.0
        predictions.append(
            {
                "image_id": image_id,
                "category_id": int(category),
                "bbox": [round(x, 2), round(y, 2), round(width, 2), round(height, 2)],
                "score": round(float(score), 6),
            }
        )
    return predictions


def wbf_ensemble(prediction_groups, image_width, image_height, iou_threshold=0.55, max_det=300):
    boxes_list = []
    scores_list = []
    labels_list = []
    for group in prediction_groups:
        boxes = []
        scores = []
        labels = []
        for pred in group:
            x, y, w, h = pred["bbox"]
            x1 = max(0.0, x / image_width)
            y1 = max(0.0, y / image_height)
            x2 = min(1.0, (x + w) / image_width)
            y2 = min(1.0, (y + h) / image_height)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            scores.append(pred["score"])
            labels.append(pred["category_id"])
        boxes_list.append(boxes)
        scores_list.append(scores)
        labels_list.append(labels)

    if not any(boxes_list):
        return []

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list, scores_list, labels_list,
        iou_thr=iou_threshold,
        skip_box_thr=0.0001,
        conf_type="max",
    )

    results = []
    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
        x1, y1, x2, y2 = box
        x = x1 * image_width
        y = y1 * image_height
        w = (x2 - x1) * image_width
        h = (y2 - y1) * image_height
        results.append({
            "bbox": [round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2)],
            "score": round(float(score), 6),
            "category_id": int(label),
        })
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:max_det]


def bbox_iou_xywh(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def ensemble_predictions(prediction_groups, iou_threshold):
    merged = []
    all_predictions = []
    for group_index, group in enumerate(prediction_groups):
        for prediction in group:
            all_predictions.append({**prediction, "model_index": group_index})

    all_predictions.sort(key=lambda item: item["score"], reverse=True)
    for prediction in all_predictions:
        best_cluster = None
        best_iou = 0.0
        for cluster in merged:
            iou = bbox_iou_xywh(cluster["bbox"], prediction["bbox"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_cluster = cluster
        if best_cluster is None:
            merged.append({**prediction, "members": [prediction]})
            continue

        best_cluster["members"].append(prediction)
        scores = np.array([item["score"] for item in best_cluster["members"]], dtype=np.float32)
        boxes = np.array([item["bbox"] for item in best_cluster["members"]], dtype=np.float32)
        weights = scores / max(float(scores.sum()), 1e-6)
        fused_box = (boxes * weights[:, None]).sum(axis=0)

        category_votes = {}
        for member in best_cluster["members"]:
            category_votes[int(member["category_id"])] = category_votes.get(int(member["category_id"]), 0.0) + float(member["score"])
        fused_category = max(category_votes.items(), key=lambda item: item[1])[0]

        fused_score = 1.0 - float(np.prod(1.0 - np.clip(scores, 0.0, 0.999999)))
        best_cluster["bbox"] = [round(float(value), 2) for value in fused_box.tolist()]
        best_cluster["score"] = round(fused_score, 6)
        best_cluster["category_id"] = fused_category

    output = []
    for cluster in merged:
        item = {key: value for key, value in cluster.items() if key != "members"}
        output.append(item)
    output.sort(key=lambda item: item["score"], reverse=True)
    return output[: CONFIG["max_det"]]


def main():
    args = parse_args()
    detector_models = load_models()
    recognizer = ProductRecognizer()
    selected_device = select_torch_device()
    detector_device = 0 if selected_device.type == "cuda" else "cpu"
    use_half = selected_device.type == "cuda"
    image_dir = Path(args.input)
    output_path = Path(args.output)
    all_predictions = []

    detector_configs = CONFIG.get("detectors") or [{"weight_file": "model.pt"}]

    image_paths = sorted([path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg"}])
    for image_path in image_paths:
        image_id = image_id_from_path(image_path)

        prediction_groups = []
        for idx, model in enumerate(detector_models):
            det_cfg = detector_configs[idx] if idx < len(detector_configs) else {}
            det_imgsz = det_cfg.get("imgsz", CONFIG["imgsz"])
            results = model.predict(
                source=str(image_path),
                imgsz=det_imgsz,
                conf=CONFIG["conf"],
                iou=CONFIG["iou"],
                max_det=CONFIG["max_det"],
                device=detector_device,
                half=use_half,
                verbose=False,
            )
            prediction_groups.append(convert_result(results[0], image_id))

        if HAS_WBF and len(prediction_groups) > 1:
            img = Image.open(image_path)
            img_w, img_h = img.size
            predictions = wbf_ensemble(prediction_groups, img_w, img_h,
                                       iou_threshold=0.55, max_det=CONFIG["max_det"])
            for pred in predictions:
                pred["image_id"] = image_id
        else:
            predictions = ensemble_predictions(prediction_groups, iou_threshold=0.6)

        predictions = recognizer.rerank_predictions(image_path, predictions)
        all_predictions.extend(predictions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_predictions))


if __name__ == "__main__":
    main()
