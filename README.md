# Road-defect detector compression experiment

Can a nano YOLO student, trained on pseudo-labels from the existing ONNX teacher
(`road_defects.onnx`, YOLOv8m-like), run much faster on CPU while keeping acceptable detection quality?
Full brief: [instruction.md](instruction.md). Latest results: [reports/E01_final_report.md](reports/E01_final_report.md).

## Layout

```
road_defects.onnx            original teacher: never modified (not in git)
bench/                       blurred 960x540 bench frames + per-video metadata (not in git; used for video->road mapping)
src/rd_common.py             letterbox, decode + class-aware NMS (identical to Ultralytics), drawing, matching
src/bench_cpu.py             one-model benchmark in a fresh process (ORT CPU/CUDA, OpenVINO)
src/extract_frames.py        original videos -> 1 fps frames at native resolution + manifest
src/teacher_label.py         teacher over a frame manifest -> per-video JSONL (all boxes >= 0.05, resumable)
src/rd_dataset.py            inspection, filtering, QC flags, YOLO label sets, export
src/rd_eval.py               mAP / P / R with Ultralytics' definitions for any detector (agreement or accuracy)
src/demo_video.py            Phase 8 demo: detector over a video clip -> annotated MP4 + per-stage FPS
src/stage_frames.py          bench/ frames -> road_defect_experiment/raw_images (used by notebook 01)
configs/splits_v1.json       road-level train/val/test split with rationale
notebooks/01_...             teacher inspection + CPU baseline              (run on the target laptop)
notebooks/02_...             dataset inspection + pseudo-labels + split     (run on the target laptop)
notebooks/03_...             student training                               (Colab GPU)
notebooks/04_...             ONNX / OpenVINO FP32 / INT8 export + verification (laptop)
notebooks/05_...             final teacher-vs-student CPU benchmark + video demo (target laptop)
road_defect_experiment/      teacher/ frames_1080p/ pseudo_dataset/ manual_test/ student/ benchmarks/ results/ (not in git)
```

## Workflow

| Step | Where | Output |
|---|---|---|
| 01 teacher inspection, baseline | laptop | `results/01_teacher/`, `benchmarks/` |
| extract frames, teacher labels, 02 | laptop (needs the raw videos) | `pseudo_dataset/pd_v1/`, `pd_v1.zip` |
| upload to Drive | manual | `MyDrive/road_defect_experiment/{pd_v1.zip, code/src, code/configs}` |
| 03 student training | Colab GPU | `student/runs/<EXP_ID>/` on Drive |
| bring back `student/runs/<EXP_ID>/` + `results/experiments.*` | manual | same paths under `road_defect_experiment/` |
| 04 export + verification | laptop | `student/export/<EXP_ID>/`, `results/04_export/` |
| 05 CPU benchmark + demo | laptop (target CPU, AC power) | `benchmarks/final/`, `results/05_final/` |

Local setup:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python onnx onnxruntime openvino opencv-python-headless \
    numpy pandas matplotlib psutil ultralytics nbconvert ipykernel nncf onnxslim tabulate
.venv/bin/python src/extract_frames.py --make-videos-csv --workers 6
.venv/bin/python src/teacher_label.py --images road_defect_experiment/frames_1080p \
    --teacher road_defect_experiment/teacher/road_defects.onnx \
    --out road_defect_experiment/pseudo_dataset/teacher_predictions
cd notebooks && ../.venv/bin/jupyter nbconvert --execute --to notebook --inplace 02_dataset_and_pseudo_label_generation.ipynb
```

Colab: upload `road_defect_experiment/pd_v1.zip` to `MyDrive/road_defect_experiment/`, and this repo's `src/` and
`configs/` to `MyDrive/road_defect_experiment/code/`. Open `notebooks/03_student_training.ipynb` in Colab with a GPU
runtime and *Run all*. If the session drops, *Run all* again: training resumes from `last.pt` on Drive.

Pseudo-label metrics measure agreement with the teacher, not accuracy. Real accuracy requires labelling
`road_defect_experiment/manual_test/` (98 frames from the test roads) by hand.
