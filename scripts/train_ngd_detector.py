from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from ultralytics import YOLO


_original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)


ROOT = Path("/workspace")
PROCESSED_DIR = ROOT / "data" / "processed"
DATA_YAMLS_DIR = PROCESSED_DIR / "data_yamls"
ARTIFACTS_DIR = ROOT / "artifacts" / "train"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8x.pt")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--all-data", action="store_true")
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0,1,2,3")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--name", default="")
    parser.add_argument("--project", default=str(ARTIFACTS_DIR))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache", default="False")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", "/workspace/.yolo")

    data_yaml = DATA_YAMLS_DIR / ("ngd_all.yaml" if args.all_data else f"ngd_fold_{args.fold}.yaml")
    run_name = args.name or ("yolov8x_all_data" if args.all_data else f"yolov8x_fold_{args.fold}")
    project_dir = Path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)

    torch.load = patched_torch_load
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_yaml),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(project_dir),
        "name": run_name,
        "patience": args.patience,
        "pretrained": True,
        "optimizer": "AdamW",
        "lr0": 1e-3,
        "lrf": 0.01,
        "weight_decay": 5e-4,
        "warmup_epochs": 3.0,
        "close_mosaic": 15,
        "degrees": 0.0,
        "translate": 0.05,
        "scale": 0.20,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.0,
        "mosaic": 0.5,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "erasing": 0.0,
        "hsv_h": 0.01,
        "hsv_s": 0.25,
        "hsv_v": 0.20,
        "cache": args.cache if args.cache not in {"False", "false", "0", "none", "None"} else False,
        "amp": True,
        "cos_lr": True,
        "single_cls": False,
        "save": True,
        "save_period": -1,
        "val": True,
        "plots": True,
        "verbose": True,
        "exist_ok": True,
        "seed": 42,
        "deterministic": False,
    }

    if args.resume:
        train_kwargs["resume"] = True

    results = model.train(**train_kwargs)
    run_dir = project_dir / run_name
    summary = {
        "run_dir": str(run_dir),
        "best_weights": str(run_dir / "weights" / "best.pt"),
        "last_weights": str(run_dir / "weights" / "last.pt"),
        "results": getattr(results, "results_dict", {}),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
