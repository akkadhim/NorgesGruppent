import json
import shutil
import zipfile
import subprocess
from pathlib import Path

def create_final_submission():
    artifacts = Path("/workspace/artifacts")
    train_dir = artifacts / "train"
    
    # 1. Find the best recognizer automatically
    best_recognizer = None
    best_score = 0.0
    
    if not train_dir.exists():
        print(f"Error: {train_dir} does not exist.")
        return

    for summary_path in train_dir.rglob("train_summary.json"):
        try:
            with open(summary_path) as f:
                data = json.load(f)
                score = data.get("best_metric", 0.0)
                
                # Check for weights either directly in the dir or inside a 'weights' folder
                weight_path = summary_path.parent / "best.pt"
                if not weight_path.exists():
                    weight_path = summary_path.parent / "weights" / "best.pt"
                    
                if weight_path.exists() and score > best_score:
                    best_score = score
                    best_recognizer = weight_path
        except Exception:
            continue
                
    if best_recognizer:
        print(f"Found best recognizer: {best_recognizer} (Score: {best_score:.4f})")
    else:
        print("Could not automatically find the newly trained recognizer checkpoints.")
        return

    # 2. Locate the most recent submission package to use as our base configuration
    candidate_dirs = [d for d in artifacts.iterdir() if d.is_dir() and d.name.startswith("submission") and (d / "run.py").exists()]
    if not candidate_dirs:
        print("Could not find a base submission directory in /workspace/artifacts.")
        return
        
    latest_sub_dir = max(candidate_dirs, key=lambda d: d.stat().st_mtime)
    print(f"Using base submission package: {latest_sub_dir}")
    
    # Extract config from the base submission
    config_path = latest_sub_dir / "config.json"
    imgsz = "1536"
    if config_path.exists():
        try:
            with open(config_path) as f:
                cfg = json.load(f)
                imgsz = str(cfg.get("imgsz", 1536))
        except Exception:
            pass

    weights = []
    if (latest_sub_dir / "model.pt").exists():
        weights.append(str(latest_sub_dir / "model.pt"))
    for i in range(1, 10):
        if (latest_sub_dir / f"model_{i}.pt").exists():
            weights.append(str(latest_sub_dir / f"model_{i}.pt"))
            
    if not weights:
        print("Could not find detector weights in the base submission.")
        return

    final_dir = artifacts / "submission_final_09297"
        
    cmd = [
        "python3", "/workspace/scripts/export_submission.py",
        "--weights", weights[0],
        "--mode", "recognizer",
        "--recognizer-weights", str(best_recognizer),
        "--recognizer-all-data",
        "--imgsz", imgsz,
        "--conf", "0.001",
        "--iou", "0.6",
        "--max-det", "300",
        "--output-dir", str(final_dir)
    ]
    if len(weights) > 1:
        cmd.extend(["--extra-weights"] + weights[1:])
        
    print(f"Exporting new submission bundle...")
    subprocess.run(cmd, check=True)
    
    zip_path = final_dir / "submission.zip"
    target_zip = artifacts / "submission_final_0.9297.zip"
    if zip_path.exists():
        shutil.copy2(zip_path, target_zip)
        print(f"\nDone! Submission successfully packed. Size: {target_zip.stat().st_size / (1024*1024):.2f} MB")

if __name__ == "__main__":
    create_final_submission()