from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--subset", default="")
    return parser.parse_args()


def load_subset(path: str) -> set[int]:
    if not path:
        return set()
    return {int(line.strip()) for line in Path(path).read_text().splitlines() if line.strip()}


def filter_ground_truth(gt: dict, subset_ids: set[int]) -> dict:
    if not subset_ids:
        return gt
    return {
        "images": [item for item in gt["images"] if item["id"] in subset_ids],
        "annotations": [item for item in gt["annotations"] if item["image_id"] in subset_ids],
        "categories": gt["categories"],
    }


def build_detection_only_gt(gt: dict) -> dict:
    return {
        "images": gt["images"],
        "annotations": [
            {
                "id": item["id"],
                "image_id": item["image_id"],
                "category_id": 0,
                "bbox": item["bbox"],
                "area": item["area"],
                "iscrowd": item.get("iscrowd", 0),
            }
            for item in gt["annotations"]
        ],
        "categories": [{"id": 0, "name": "product", "supercategory": "product"}],
    }


def build_detection_only_predictions(preds: list[dict]) -> list[dict]:
    return [
        {
            "image_id": item["image_id"],
            "category_id": 0,
            "bbox": item["bbox"],
            "score": item["score"],
        }
        for item in preds
    ]


def compute_ap50(gt_path: Path, predictions: list[dict]) -> float:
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


def main() -> None:
    args = parse_args()
    gt_full = json.loads(Path(args.ground_truth).read_text())
    predictions = json.loads(Path(args.predictions).read_text())
    subset_ids = load_subset(args.subset)

    if subset_ids:
        predictions = [item for item in predictions if int(item["image_id"]) in subset_ids]

    cls_gt = filter_ground_truth(gt_full, subset_ids)
    det_gt = build_detection_only_gt(cls_gt)

    tmp_dir = Path("/workspace/artifacts/eval_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cls_gt_path = tmp_dir / "cls_gt.json"
    det_gt_path = tmp_dir / "det_gt.json"
    cls_gt_path.write_text(json.dumps(cls_gt))
    det_gt_path.write_text(json.dumps(det_gt))

    classification_ap50 = compute_ap50(cls_gt_path, predictions)
    detection_ap50 = compute_ap50(det_gt_path, build_detection_only_predictions(predictions))
    hybrid_score = 0.7 * detection_ap50 + 0.3 * classification_ap50

    output = {
        "detection_ap50": detection_ap50,
        "classification_ap50": classification_ap50,
        "hybrid_score": hybrid_score,
        "num_predictions": len(predictions),
        "subset_size": len(subset_ids) if subset_ids else len(cls_gt["images"]),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
