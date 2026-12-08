# Road-defect detector compression experiment

Can a nano YOLO student, trained on pseudo-labels from the existing ONNX teacher
(`road_defects.onnx`), run much faster on CPU while keeping acceptable detection quality?
Full brief: [instruction.md](instruction.md).

## Layout

```
road_defects.onnx              original teacher: never modified
bench/                         source of the road frames (read-only input)
src/rd_common.py               letterbox, decode + NMS, drawing, matching (shared by all notebooks)
src/bench_cpu.py               one-model benchmark in a fresh process (ORT CPU/CUDA, OpenVINO)
src/stage_frames.py            bench/ -> road_defect_experiment/raw_images (+ manifest, optional zip)
notebooks/01_...ipynb          teacher inspection + baseline (done)
road_defect_experiment/        teacher/ raw_images/ pseudo_dataset/ student/ benchmarks/ results/
```

## Running

Local (target laptop):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python onnx onnxruntime openvino opencv-python-headless \
    numpy pandas matplotlib psutil ultralytics nbclient ipykernel
python3 src/stage_frames.py --bench bench --exp road_defect_experiment
cd notebooks && ../.venv/bin/jupyter nbconvert --execute --to notebook --inplace 01_teacher_inspection_and_baseline.ipynb
```

Colab: run `python3 src/stage_frames.py --zip` locally, then upload to
`MyDrive/road_defect_experiment/`: `raw_images.zip`, `teacher/road_defects.onnx`, and `src/` as `code/src/`.
Open the notebook in Colab and *Run all*. Everything it writes is persisted on Drive.
