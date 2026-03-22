# NorgesGruppen Object Detection Pipeline

This workspace now contains a full pipeline for the competition:

- prepare the provided COCO dataset for Ultralytics YOLO training
- build train/val folds and a mapped product-reference catalog
- train a multi-class detector
- evaluate the competition hybrid score locally
- package a sandbox-matching `.pt` submission bundle with `run.py`

## Data Layout

Expected source files:

- `/workspace/NM_NGD_coco_dataset.zip`
- `/workspace/NM_NGD_product_images.zip`
- `/workspace/NorgesGruppent.txt`

Prepared data is written under:

- `/workspace/data/raw`
- `/workspace/data/processed`
- `/workspace/artifacts`

## 1. Prepare The Dataset

```bash
python3 scripts/prepare_ngd_dataset.py
```

This creates:

- YOLO-style labels
- 5 shuffled folds
- `reference_map.json` matching category names to product reference images
- training YAML files for each fold and for all-data training

## 2. Train

Shared-memory-safe single-GPU run that was verified in this container:

```bash
python3 scripts/train_ngd_detector.py   --fold 0   --device 0   --model yolov8n.pt   --imgsz 1280   --epochs 5   --batch 16   --workers 0   --cache False   --name yolov8n_fold0_e5_u81_sgpu
```

If you move to an environment where `/dev/shm` is larger and the torch/Ultralytics combination is friendlier for DDP, you can scale the same script back up to `--device 0,1,2,3`.

## 3. Package The Submission Bundle

```bash
python3 scripts/export_submission.py   --weights /workspace/artifacts/train/yolov8n_fold0_e5_u81_sgpu/weights/best.pt   --imgsz 1280   --conf 0.001   --iou 0.6   --max-det 300
```

This creates:

- `/workspace/artifacts/submission/model.pt`
- `/workspace/artifacts/submission/run.py`
- `/workspace/artifacts/submission/config.json`
- `/workspace/artifacts/submission/categories.json`
- `/workspace/artifacts/submission/submission.zip`

## 4. Local Submission Evaluation

Run the packaged submission on a validation folder:

```bash
python3 /workspace/artifacts/submission/run.py   --input /workspace/data/processed/folds/fold_0/images_val   --output /workspace/artifacts/fold0_predictions_u81_e5.json
```

Score the predictions with the competition-style hybrid metric:

```bash
python3 scripts/evaluate_predictions.py   --predictions /workspace/artifacts/fold0_predictions_u81_e5.json   --ground-truth /workspace/data/raw/train/annotations.json   --subset /workspace/data/processed/folds/fold_0/val_image_ids.txt
```

## Notes

- The training data has 248 images, 22,731 boxes, and 356 classes.
- Objects are small and shelves are dense, so the default pipeline uses high image size and disables unrealistic flips.
- The current reference-image map matches 321 shelf categories directly.
- The packaged submission bundle is about 6.2 MB, well below the competition size limit.
