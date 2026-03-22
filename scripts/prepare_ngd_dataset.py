from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from sklearn.model_selection import KFold


ROOT = Path("/workspace")
RAW_DIR = ROOT / "data" / "raw" / "train"
IMAGES_DIR = RAW_DIR / "images"
ANNOTATIONS_PATH = RAW_DIR / "annotations.json"
PRODUCTS_DIR = ROOT / "data" / "product_images"
PROCESSED_DIR = ROOT / "data" / "processed"
YOLO_DIR = PROCESSED_DIR / "yolo"
YOLO_IMAGES_DIR = YOLO_DIR / "images"
YOLO_LABELS_DIR = YOLO_DIR / "labels"
FOLDS_DIR = PROCESSED_DIR / "folds"
DATA_YAMLS_DIR = PROCESSED_DIR / "data_yamls"


def coco_to_yolo_bbox(box: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = box
    x_center = (x + w / 2.0) / width
    y_center = (y + h / 2.0) / height
    return x_center, y_center, w / width, h / height


def write_lines(path: Path, values: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + "\n")


def safe_link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def normalize_name(value: str) -> str:
    return " ".join(value.replace("  ", " ").strip().split())


def build_reference_map(categories: list[dict], product_meta: dict) -> dict:
    products = product_meta["products"]
    categories_by_name = {normalize_name(item["name"]): item for item in categories}
    reference_map: dict[str, dict] = {}
    unmatched: list[dict] = []

    for product in products:
        if not product.get("has_images"):
            continue
        key = normalize_name(product["product_name"])
        category = categories_by_name.get(key)
        if not category:
            unmatched.append(product)
            continue
        code = product["product_code"]
        product_dir = PRODUCTS_DIR / code
        reference_map[str(category["id"])] = {
            "category_id": category["id"],
            "category_name": category["name"],
            "product_code": code,
            "annotation_count": product["annotation_count"],
            "corrected_count": product["corrected_count"],
            "images": sorted(str(path.relative_to(ROOT)) for path in product_dir.glob("*.jpg")),
        }

    return {
        "matched_categories": len(reference_map),
        "total_categories": len(categories),
        "unmatched_products": [
            {
                "product_code": item["product_code"],
                "product_name": item["product_name"],
            }
            for item in unmatched
        ],
        "reference_map": reference_map,
    }


def main() -> None:
    random.seed(42)
    annotation_data = json.loads(ANNOTATIONS_PATH.read_text())
    product_meta = json.loads((PRODUCTS_DIR / "metadata.json").read_text())

    categories = sorted(annotation_data["categories"], key=lambda item: item["id"])
    images = sorted(annotation_data["images"], key=lambda item: item["id"])
    annotations = annotation_data["annotations"]

    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    image_class_counts: dict[int, Counter] = defaultdict(Counter)

    for item in annotations:
        annotations_by_image[item["image_id"]].append(item)
        image_class_counts[item["image_id"]][item["category_id"]] += 1

    YOLO_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_YAMLS_DIR.mkdir(parents=True, exist_ok=True)

    for image in images:
        image_name = image["file_name"]
        source = IMAGES_DIR / image_name
        target = YOLO_IMAGES_DIR / image_name
        safe_link_or_copy(source, target)

        label_path = YOLO_LABELS_DIR / f"{Path(image_name).stem}.txt"
        lines: list[str] = []
        for ann in annotations_by_image[image["id"]]:
            x_center, y_center, w_norm, h_norm = coco_to_yolo_bbox(ann["bbox"], image["width"], image["height"])
            lines.append(
                f"{ann['category_id']} "
                f"{x_center:.8f} {y_center:.8f} {w_norm:.8f} {h_norm:.8f}"
            )
        write_lines(label_path, lines)

    image_records = []
    for image in images:
        counts = image_class_counts[image["id"]]
        image_records.append(
            {
                "id": image["id"],
                "file_name": image["file_name"],
                "dominant_class": counts.most_common(1)[0][0],
                "annotation_count": sum(counts.values()),
            }
        )

    shuffled_indices = list(range(len(image_records)))
    random.shuffle(shuffled_indices)
    shuffled_records = [image_records[idx] for idx in shuffled_indices]

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_manifest = {"seed": 42, "folds": []}

    all_images_txt = FOLDS_DIR / "train_all.txt"
    all_image_ids_txt = FOLDS_DIR / "train_all_image_ids.txt"
    write_lines(all_images_txt, [str(YOLO_IMAGES_DIR / item["file_name"]) for item in shuffled_records])
    write_lines(all_image_ids_txt, [str(item["id"]) for item in shuffled_records])

    names_lines = []
    for cat in categories:
        safe_name = cat["name"].replace('"', '\\"')
        names_lines.append(f'  {cat["id"]}: "{safe_name}"')
    names_yaml = "\n".join(names_lines)
    all_data_yaml = (
        f"path: {YOLO_DIR}\n"
        f"train: {all_images_txt}\n"
        f"val: {all_images_txt}\n"
        f"names:\n{names_yaml}\n"
    )
    (DATA_YAMLS_DIR / "ngd_all.yaml").write_text(all_data_yaml)

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(shuffled_records)):
        fold_dir = FOLDS_DIR / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_records = [shuffled_records[idx] for idx in train_idx]
        val_records = [shuffled_records[idx] for idx in val_idx]

        train_images = [str(YOLO_IMAGES_DIR / item["file_name"]) for item in train_records]
        val_images = [str(YOLO_IMAGES_DIR / item["file_name"]) for item in val_records]
        train_ids = [str(item["id"]) for item in train_records]
        val_ids = [str(item["id"]) for item in val_records]

        write_lines(fold_dir / "train.txt", train_images)
        write_lines(fold_dir / "val.txt", val_images)
        write_lines(fold_dir / "train_image_ids.txt", train_ids)
        write_lines(fold_dir / "val_image_ids.txt", val_ids)

        yolo_yaml = (
            f"path: {YOLO_DIR}\n"
            f"train: {fold_dir / 'train.txt'}\n"
            f"val: {fold_dir / 'val.txt'}\n"
            f"names:\n{names_yaml}\n"
        )
        (DATA_YAMLS_DIR / f"ngd_fold_{fold_idx}.yaml").write_text(yolo_yaml)

        val_image_dir = fold_dir / "images_val"
        val_image_dir.mkdir(exist_ok=True)
        for record in val_records:
            safe_link_or_copy(YOLO_IMAGES_DIR / record["file_name"], val_image_dir / record["file_name"])

        fold_manifest["folds"].append(
            {
                "fold": fold_idx,
                "train_images": len(train_records),
                "val_images": len(val_records),
                "train_annotations": sum(item["annotation_count"] for item in train_records),
                "val_annotations": sum(item["annotation_count"] for item in val_records),
            }
        )

    reference_map = build_reference_map(categories, product_meta)
    (PROCESSED_DIR / "reference_map.json").write_text(json.dumps(reference_map, indent=2))
    (PROCESSED_DIR / "fold_manifest.json").write_text(json.dumps(fold_manifest, indent=2))

    summary = {
        "images": len(images),
        "annotations": len(annotations),
        "categories": len(categories),
        "median_annotations_per_image": sorted(len(annotations_by_image[item["id"]]) for item in images)[len(images) // 2],
        "reference_match_count": reference_map["matched_categories"],
    }
    (PROCESSED_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
