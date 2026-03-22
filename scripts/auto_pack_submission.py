from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/workspace")
ARTIFACTS_DIR = ROOT / "artifacts"
TRAIN_DIR = ARTIFACTS_DIR / "train"
SUBMISSION_DIR = ARTIFACTS_DIR / "submission"
BASELINE_ZIP = ARTIFACTS_DIR / "baselines" / "submission_public_0.7106.zip"
BEST_LOCAL_SUMMARY = ARTIFACTS_DIR / "final_submission_summary.json"
WATCH_DIR = ARTIFACTS_DIR / "auto_pack"
GT_PATH = ROOT / "data" / "raw" / "train" / "annotations.json"
VAL_IMAGE_DIR = ROOT / "data" / "processed" / "folds" / "fold_0" / "images_val"
VAL_SUBSET_PATH = ROOT / "data" / "processed" / "folds" / "fold_0" / "val_image_ids.txt"
DEFAULT_RUNS = [
    "yolov8m_all_data_e20_continue_b2_gpu1",
    "yolov8x_all_data_e16_b1_gpu2",
    "yolov8m_all_data_img1536_e16_b2_gpu3",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--poll-interval", type=int, default=60)
    parser.add_argument("--output-root", default=str(WATCH_DIR))
    parser.add_argument("--best-summary", default=str(BEST_LOCAL_SUMMARY))
    parser.add_argument("--submission-dir", default=str(SUBMISSION_DIR))
    parser.add_argument("--baseline-zip", default=str(BASELINE_ZIP))
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def run_json(cmd: list[str], cwd: Path | None = None) -> dict:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    stdout = result.stdout.strip()
    if not stdout:
        raise ValueError(f"command produced no stdout: {' '.join(cmd)}")
    start = stdout.rfind("\n{")
    json_text = stdout[start + 1 :] if start != -1 else stdout
    return json.loads(json_text)


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)


def current_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_best_local_baseline(best_summary_path: Path) -> dict:
    summary = json.loads(best_summary_path.read_text())
    return {
        "name": summary["model"],
        "weights": summary["weights"],
        "score": float(summary["fold0_submission_eval"]["hybrid_score"]),
        "source_summary": str(best_summary_path),
        "submission_zip": summary["submission_zip"],
    }


def process_running(run_name: str) -> bool:
    pattern = f"train_ngd_detector.py .*--name {run_name}($| )"
    cmd = ["bash", "-lc", f"pgrep -af '{pattern}' >/dev/null"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def candidate_paths(output_root: Path, run_name: str) -> dict[str, Path]:
    safe_name = run_name.replace("/", "_")
    root = output_root / "candidates" / safe_name
    return {
        "root": root,
        "package_dir": root / "package",
        "predictions": root / "predictions.json",
        "eval": root / "eval.json",
        "rules": root / "rules.json",
        "summary": root / "candidate_summary.json",
    }


def evaluate_run(run_name: str, output_root: Path) -> dict:
    run_dir = TRAIN_DIR / run_name
    train_summary_path = run_dir / "train_summary.json"
    if not train_summary_path.exists():
        raise FileNotFoundError(f"missing train summary for {run_name}")

    train_summary = json.loads(train_summary_path.read_text())
    weights_path = Path(train_summary["best_weights"])
    if not weights_path.exists():
        raise FileNotFoundError(f"missing best weights for {run_name}")

    paths = candidate_paths(output_root, run_name)
    if paths["root"].exists():
        shutil.rmtree(paths["root"])
    paths["package_dir"].mkdir(parents=True, exist_ok=True)

    export_cmd = [
        "python3",
        str(ROOT / "scripts" / "export_submission.py"),
        "--mode",
        "legacy_rerank",
        "--weights",
        str(weights_path),
        "--imgsz",
        "1280",
        "--conf",
        "0.001",
        "--iou",
        "0.5",
        "--max-det",
        "500",
        "--rerank-sim-thresh",
        "0.75",
        "--rerank-det-score-thresh",
        "0.05",
        "--rerank-pad-ratio",
        "0.08",
        "--output-dir",
        str(paths["package_dir"]),
    ]
    export_summary = run_json(export_cmd)

    start = time.monotonic()
    run_cmd(
        [
            "python3",
            str(paths["package_dir"] / "run.py"),
            "--input",
            str(VAL_IMAGE_DIR),
            "--output",
            str(paths["predictions"]),
        ]
    )
    runtime_seconds = round(time.monotonic() - start, 3)
    eval_result = run_json(
        [
            "python3",
            str(ROOT / "scripts" / "evaluate_predictions.py"),
            "--predictions",
            str(paths["predictions"]),
            "--ground-truth",
            str(GT_PATH),
            "--subset",
            str(VAL_SUBSET_PATH),
        ]
    )
    rules_result = run_json(
        [
            "python3",
            str(ROOT / "scripts" / "check_submission_rules.py"),
            str(paths["package_dir"] / "submission.zip"),
        ]
    )

    paths["eval"].write_text(json.dumps(eval_result, indent=2))
    paths["rules"].write_text(json.dumps(rules_result, indent=2))

    candidate_summary = {
        "run_name": run_name,
        "completed_at": current_utc(),
        "run_dir": str(run_dir),
        "train_summary": train_summary,
        "weights": str(weights_path),
        "export_summary": export_summary,
        "evaluation": eval_result,
        "rules": rules_result,
        "runtime_seconds": runtime_seconds,
        "package_dir": str(paths["package_dir"]),
        "submission_zip": str(paths["package_dir"] / "submission.zip"),
    }
    paths["summary"].write_text(json.dumps(candidate_summary, indent=2))
    return candidate_summary


def promote_candidate(candidate: dict, output_root: Path, submission_dir: Path, baseline_zip: Path) -> None:
    src_package = Path(candidate["package_dir"])
    if submission_dir.exists():
        shutil.rmtree(submission_dir)
    shutil.copytree(src_package, submission_dir)

    best_manifest = {
        "updated_at": current_utc(),
        "selected_run": candidate["run_name"],
        "hybrid_score": candidate["evaluation"]["hybrid_score"],
        "candidate_submission_zip": candidate["submission_zip"],
        "package_dir": candidate["package_dir"],
        "submission_zip": str(submission_dir / "submission.zip"),
        "baseline_zip": str(baseline_zip),
    }
    (output_root / "best_so_far.json").write_text(json.dumps(best_manifest, indent=2))


def write_final_status(
    output_root: Path,
    best_candidate: dict,
    processed: dict[str, dict],
    failed: dict[str, dict],
    baseline_zip: Path,
    submission_dir: Path,
) -> None:
    final_status = {
        "finished_at": current_utc(),
        "best_local": best_candidate,
        "processed_runs": processed,
        "failed_runs": failed,
        "baseline_zip": str(baseline_zip),
        "active_submission_zip": str(submission_dir / "submission.zip"),
    }
    (output_root / "final_status.json").write_text(json.dumps(final_status, indent=2))


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    best_summary_path = Path(args.best_summary)
    submission_dir = Path(args.submission_dir)
    baseline_zip = Path(args.baseline_zip)
    output_root.mkdir(parents=True, exist_ok=True)

    best_candidate = load_best_local_baseline(best_summary_path)
    (output_root / "best_so_far.json").write_text(
        json.dumps(
            {
                "updated_at": current_utc(),
                "selected_run": best_candidate["name"],
                "hybrid_score": best_candidate["score"],
                "source_summary": best_candidate["source_summary"],
                "submission_zip": best_candidate["submission_zip"],
                "baseline_zip": str(baseline_zip),
            },
            indent=2,
        )
    )

    processed: dict[str, dict] = {}
    failed: dict[str, dict] = {}

    while True:
        all_terminal = True
        for run_name in args.runs:
            if run_name in processed or run_name in failed:
                continue

            run_dir = TRAIN_DIR / run_name
            train_summary_path = run_dir / "train_summary.json"
            best_weights = run_dir / "weights" / "best.pt"
            is_running = process_running(run_name)

            if train_summary_path.exists() and best_weights.exists():
                candidate = evaluate_run(run_name, output_root)
                processed[run_name] = candidate
                if candidate["rules"]["rules_ok"] and candidate["evaluation"]["hybrid_score"] > best_candidate["score"]:
                    best_candidate = {
                        "name": run_name,
                        "weights": candidate["weights"],
                        "score": candidate["evaluation"]["hybrid_score"],
                        "submission_zip": candidate["submission_zip"],
                    }
                    promote_candidate(candidate, output_root, submission_dir, baseline_zip)
                continue

            if is_running:
                all_terminal = False
                continue

            if train_summary_path.exists() or best_weights.exists():
                failed[run_name] = {
                    "run_name": run_name,
                    "status": "incomplete_artifacts",
                    "checked_at": current_utc(),
                    "train_summary_exists": train_summary_path.exists(),
                    "best_weights_exists": best_weights.exists(),
                }
            else:
                failed[run_name] = {
                    "run_name": run_name,
                    "status": "missing_or_failed",
                    "checked_at": current_utc(),
                }

        write_final_status(output_root, best_candidate, processed, failed, baseline_zip, submission_dir)
        if args.once or all_terminal:
            break
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
