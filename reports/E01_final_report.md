# E01 final report: YOLO11n student vs ONNX teacher on the target CPU

Experiment `E01_yolo11n_c025_640`, 2026-12-09. Every number below was measured. Sources: notebooks 03–05 and the
files listed at the end.

## Bottom line

* **Speed: yes.** On the Intel Core Ultra 9 185H, the student exported to OpenVINO INT8 runs a frame end-to-end in
  **10.1 ms (≈99 FPS)**. The production teacher (ONNX Runtime FP32) takes **136.8 ms (7.3 FPS)**, so the student is
  **13.5× faster**. The model file is 31× smaller (3.2 MB vs 98.7 MB), and loading the model adds 2.5× less memory
  (109 MB vs 275 MB).
* **Detection quality: not yet acceptable.** On the held-out test roads the student reproduces the teacher's
  detections poorly: teacher-agreement mAP50 is 0.085 (FP32) and 0.082 (INT8). On a 30 s clip of a pothole road it
  reports 311 pothole boxes where the teacher reports 971. These are agreement figures, not accuracy, because no
  independent labels exist. Even so, a gap this large means the student is not a drop-in replacement today.
* **Worth investing further?** On speed, clearly yes: the model change alone gives 6.3×, and there is enough headroom
  to spend some of it on quality (larger input, a bigger student) and still stay far ahead of the teacher. The
  quality gap comes from the training signal, not from compression: export and INT8 cost almost nothing (§3).
  Better labels are the lever, and the original training dataset would be the biggest single improvement.

## 1 · Setup

| | |
|---|---|
| Teacher | `road_defects.onnx`, YOLOv8m-like, 25.85 M params, 11 classes, never modified |
| Student | YOLO11n (COCO-pretrained), 2.61 M params, 6.6 GFLOPs @640, same 11-class mapping |
| Training data | pd_v1: 1 fps frames from the raw videos, filtered; teacher pseudo-labels ≥ 0.25; 5,036 train images (3,561 with no boxes), 1,886 boxes |
| Split | by road: train TR0101P3/0102P3/0103P3/0113P3 · val TR0704P3/0114P3 · test PILOT-ramnagar/TR0111P3 |
| Training | Colab L4, 640 px, early-stopped at epoch 69 (best 39), about 28 min |
| Inference | rect letterbox (16:9 → 384×640), conf 0.25, IoU 0.7, batch 1; identical decode + NMS code for every model |

## 2 · Final comparison (target CPU)

3 interleaved rounds × 300 iterations, 60 test-road frames, default threads, a fresh process per run. AC power,
`balanced` profile. The `performance` profile would lower every absolute number, but the ratios hold because all
candidates ran interleaved under the same conditions. A second full run matched within ~2 % on all stable rows.

| Model | Runtime | Precision | Size MB | mAP50 | mAP50-95 | Teacher-agreement mAP50 (test) | Latency model / e2e ms | e2e p95 ms | FPS (e2e) | Model RAM MB | Speed-up |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| Existing teacher | ONNX Runtime | FP32 (original) | 98.7 | unavailable | unavailable | reference | 139.1 / 136.8 | 158.7 | 7.3 | 275 | 1.0× |
| Teacher | OpenVINO | FP32 | 98.7 | unavailable | unavailable | reference | 120.6 / 119.9 | 132.8 | 8.3 | 370 | 1.14× |
| Student | PyTorch | FP32 | 5.2 | unavailable | unavailable | 0.085 | 63.9 / 50.7 * | 76.5 | 19.7 | 568 | 2.7× * |
| Student | ONNX Runtime | FP32 | 10.6 | unavailable | unavailable | 0.085 | 22.8 / 24.6 | 26.0 | 40.6 | 54 | 5.6× |
| Student FP32 | OpenVINO | FP32 | 10.2 | unavailable | unavailable | 0.085 | 17.9 / 19.1 | 19.7 | 52.2 | 113 | 7.2× |
| **Student INT8** | OpenVINO | INT8 | **3.2** | unavailable | unavailable | 0.082 | **8.6 / 10.1** | **10.6** | **98.9** | 109 | **13.5×** |

\* PyTorch latency varied 35–71 ms between processes (round spread 60 %): on this hybrid P/E-core CPU it uses every
core by default. It is a reference row, not a deployment candidate.

mAP and mAP50-95 are **unavailable**: accuracy needs independent human labels. The agreement column measures how
well the student imitates the teacher on roads it never saw. It is not accuracy.

Where the speed-up comes from (end-to-end):

| step | factor |
|---|---:|
| runtime: teacher ONNX Runtime → teacher OpenVINO | 1.14× |
| model: teacher → student (both OpenVINO FP32) | 6.26× |
| quantisation: student FP32 → INT8 (OpenVINO) | 1.89× |

Pre-processing (≈1–2 ms) and decode + NMS (≈0.3–0.7 ms) are small for every model. Model load time is 0.1–0.4 s
for all ONNX and OpenVINO candidates.

## 3 · Does export or quantisation cost quality?

* **ONNX and OpenVINO FP32 match PyTorch exactly** in practice: on 100 test frames the largest box difference is
  0.001 px and the largest score difference is 3e-6, with identical detections. Dynamic input shapes work
  (384×640, 640×640, 480×640).
* **INT8** (NNCF post-training, 300 calibration frames from the training roads, head decode kept in FP32):
  * agreement mAP50 changes from 0.085 to 0.082 on test and from 0.126 to 0.122 on val, a 3–4 % relative drop;
  * at conf 0.25, 312 of FP32's 337 test boxes survive, 25 are lost and 44 new ones appear;
  * small boxes and thin cracks are not hurt: by size terciles, recall of the teacher's boxes is unchanged for the
    smallest third (0.113 → 0.113) and for thin, crack-shaped boxes (0.077 → 0.077). The middle third rises from
    0.094 to 0.113 and the largest third is unchanged.

Compression is therefore not the problem. The student's gap to the teacher already exists in FP32.

## 4 · Where the student falls short (FP32 and INT8 alike)

* **Low recall of the teacher's boxes:** about 13–15 % on held-out roads at conf 0.25. Agreement is best for
  ravelling (AP50 0.25–0.29), edge crack and pothole. It is near zero for alligator crack, transverse crack and
  patching, classes with fewer than 120 training boxes.
* **Stacked false crack boxes:** on TR0111P3 the student often draws clusters of overlapping "longitudinal crack"
  boxes on road that looks clean, where the teacher draws nothing (`results/04_export/vis/teacher_fp32_int8_grid.jpg`).
* **Video demo (PILOT-ramnagar, 30 s, 900 frames of 1080p):** the student reports 364 boxes on 301 frames and the
  teacher 1,256 boxes on 615 frames; potholes 311 vs 971. Stills: `results/05_final/demo/demo_stills.jpg`.
* **Causes, most likely first:** too little supervision (1,886 boxes across 11 classes; rutting 0, depression 8,
  alligator crack 17); defects are small at a 640 px input; many pseudo-labels sit in the noisy 0.25–0.5 confidence
  band. Training plateaued around epoch 20 and validation loss then rose: more epochs will not help, better labels
  will.

## 5 · Video demonstration (Phase 8)

Same 30 s clip from a test road, every frame processed, 1080p at 30 fps:

| | detection pipeline FPS (decode → draw) | incl. writing the MP4 | real-time factor |
|---|---:|---:|---:|
| Student OpenVINO INT8 | 70.4 | 44.6 | 2.35× (faster than real time) |
| Teacher ONNX Runtime | 7.1 | 6.4 | 0.24× |

The annotated videos are in `results/05_final/demo/`.

## 6 · Next steps (in order of value)

1. **Original labelled dataset** (if obtainable): train the student on human labels plus the pseudo-labelled
   Tripura frames, and report real mAP for teacher and student on its held-out split. Check its class list against
   the 11-class mapping, and check for overlap with the test roads.
2. **Label `manual_test/`** (98 frames from the test roads, in YOLO format). Notebook 04 §8 then reports real accuracy
   for every candidate automatically.
3. **E02 on the existing data:** a 960 px input or road-region crops (thin cracks), and/or a slightly bigger student
   (YOLO11s). The speed budget allows it: even a 3–4× slower student stays well ahead of the teacher.
4. Re-run notebook 05 on AC power with the `performance` profile for the final absolute numbers.

## Files

| what | where (under `road_defect_experiment/`) |
|---|---|
| student checkpoint | `student/runs/E01_yolo11n_c025_640/weights/best.pt` |
| ONNX / OpenVINO FP32 / INT8 | `student/export/E01_yolo11n_c025_640/{student_fp32.onnx, openvino_fp32/, openvino_int8/}` |
| export verification, agreement, INT8 analysis | `results/04_export/` (`export_report.json`, CSVs, `vis/`) |
| benchmark raw rounds + summary | `benchmarks/final/` (`all_rounds.csv`, `final_cpu_benchmark.csv`, per-run JSON) |
| final table, report, demo | `results/05_final/` (`final_comparison.csv`, `final_report.{md,json}`, `demo/`) |
| experiment tracking | `results/experiments.{csv,json}` |
