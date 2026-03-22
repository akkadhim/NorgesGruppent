from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path


ALLOWED_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".cfg", ".pt", ".pth", ".onnx", ".safetensors", ".npy"}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_submission_rules.py /path/to/submission.zip")

    zip_path = Path(sys.argv[1])
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        names = [info.filename for info in infos if not info.is_dir()]

    suffix_errors = [name for name in names if Path(name).suffix.lower() not in ALLOWED_SUFFIXES]
    weight_files = [name for name in names if Path(name).suffix.lower() in {".pt", ".pth", ".onnx", ".safetensors", ".npy"}]
    weight_uncompressed_mb = 0.0
    total_uncompressed_mb = 0.0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            total_uncompressed_mb += info.file_size / (1024 * 1024)
            if Path(info.filename).suffix.lower() in {".pt", ".pth", ".onnx", ".safetensors", ".npy"}:
                weight_uncompressed_mb += info.file_size / (1024 * 1024)

    summary = {
        "zip": str(zip_path),
        "has_root_run_py": "run.py" in names,
        "disallowed_files": suffix_errors,
        "weight_files": weight_files,
        "weight_file_count": len(weight_files),
        "weight_uncompressed_mb": round(weight_uncompressed_mb, 2),
        "zip_uncompressed_mb": round(total_uncompressed_mb, 2),
        "rules_ok": (
            "run.py" in names
            and not suffix_errors
            and len(weight_files) <= 3
            and weight_uncompressed_mb <= 420
            and total_uncompressed_mb <= 420
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
