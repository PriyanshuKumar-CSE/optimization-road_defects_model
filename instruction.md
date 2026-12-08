# Project Instructions for Coding Agent

## Experiment: Compressing and Accelerating an Existing YOLO Road Defect Detector

### 1. Project Overview

We have an existing YOLO-based road defect detection model that performs well on Indian road conditions.

Our objective is to conduct a small proof-of-concept experiment to determine whether we can create a significantly smaller and faster student model using the existing model as a teacher.

The primary goal is:

**Reduce model size and CPU inference latency while retaining as much of the existing model's detection accuracy as possible.**

We do not currently have the original training dataset or the original PyTorch `.pt` checkpoint.

Instead, we have:

- An existing ONNX detection model.
- A collection of unlabelled road frames extracted from videos.
- Access to Google Colab GPU for experiments.

We will use the existing ONNX model to automatically generate pseudo-labels and use those labels to train a smaller student detector.

This is an experimental project. Do not assume that the student will automatically outperform the teacher.

---

### 2. Available Resources

#### A. Existing teacher model

File:

`road_defects.onnx`

Known model metadata:

| Property                      | Value               |
| ----------------------------- | ------------------- |
| Architecture family           | YOLO                |
| Task                          | Object detection    |
| Format                        | ONNX                |
| ONNX opset                    | 17                  |
| Input size in export metadata | 640 × 640           |
| Dynamic dimensions            | Enabled             |
| NMS in exported graph         | Disabled            |
| Model size                    | Approximately 99 MB |
| Ultralytics version           | 8.4.178             |
| License metadata              | AGPL-3.0            |

The exact YOLO model variant has not yet been established. Inspect the graph and output tensors before making architecture assumptions.

#### B. Detection classes

The teacher detects these 11 categories:

| Class ID | Class name         |
| -------: | ------------------ |
|        0 | alligator crack    |
|        1 | bleeding           |
|        2 | depression         |
|        3 | edge crack         |
|        4 | longitudinal crack |
|        5 | patching           |
|        6 | pothole            |
|        7 | ravelling          |
|        8 | rutting            |
|        9 | shoving            |
|       10 | transverse crack   |

Preserve the exact class IDs and names throughout the experiment.

#### C. Available training images

We have already extracted frames from road videos.

These frames are currently unlabelled.

The coding agent must support uploading or transferring a local image directory to Google Drive or Google Colab.

Do not assume that the original videos are available.

---

### 3. Development Environment

Use Google Colab for the entire experimental training workflow.

I have access to Colab GPU runtimes.

Use the available GPU for:

- Teacher inference over the image collection, where GPU execution is supported.
- Pseudo-label generation.
- Student model training.
- Model export and quantization experiments.

The final deployment target is CPU-only.

#### Environment setup requirements

The first notebook should:

1. Mount Google Drive.
2. Detect the available GPU.
3. Print GPU name and VRAM.
4. Detect CUDA availability.
5. Install compatible versions of:
   - PyTorch
   - Ultralytics
   - ONNX
   - ONNX Runtime
   - OpenVINO
   - OpenCV
6. Print installed dependency versions.
7. Create the experiment directory structure.
8. Check whether the teacher ONNX model and images are accessible.

Do not hardcode a particular GPU type. Colab may provide different GPUs across sessions.

Use Google Drive to persist checkpoints, generated annotations and experimental results because Colab sessions can disconnect.

---

### 4. Phase 1 — Inspect and Benchmark the Existing Model

Before training anything, inspect the existing ONNX model.

Tasks:

- Load the ONNX graph.
- Identify input and output tensor names and shapes.
- Determine the output tensor format.
- Inspect whether the model outputs raw detection predictions.
- Implement the correct bounding-box decoding and NMS.
- Verify that predicted class IDs match the 11 known classes.
- Check whether dynamic input dimensions work correctly.

Do not assume that the exported model already performs NMS. Its metadata indicates NMS was not enabled during export.

#### Establish the baseline

Run the existing model on a small sample of road images.

Record:

- Model loading time.
- Inference latency.
- Postprocessing latency.
- Model size.
- RAM usage.
- Detection count.
- Confidence distribution.
- Detection visualizations.

Benchmark these runtimes where possible:

1. ONNX Runtime CPU.
2. ONNX Runtime CUDA, if available in Colab.
3. Original PyTorch runtime is not required because the `.pt` checkpoint is unavailable.

Save the baseline results.

Important: Do not report mAP or accuracy for the unlabelled image collection. Without ground-truth annotations, those metrics cannot be calculated reliably.

---

### 5. Phase 2 — Prepare the Unlabelled Image Dataset

The coding agent must accept a directory containing extracted road frames.

Example:

```text
road_defect_experiment/
│
├── teacher/
│   └── road_defects.onnx
│
├── raw_images/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
│
├── pseudo_dataset/
│
├── student/
│
├── benchmarks/
│
└── results/
```

First, inspect the dataset.

Generate a report containing:

- Total image count.
- Image dimensions.
- Image formats.
- Corrupt or unreadable images.
- Duplicate images.
- Image resolution distribution.
- Available source-video information, if filenames or directory structure provide it.

#### Image filtering

Remove or flag:

- Exact duplicates.
- Near-duplicate frames.
- Extremely blurry images.
- Corrupted images.
- Completely irrelevant frames.

Do not aggressively remove images simply because the teacher does not detect any defects. Such images may be useful as negative/background examples.

Preserve original images and keep a record of all filtering decisions.

Do not overwrite the raw image directory.

---

### 6. Phase 3 — Generate Pseudo-Labels Using the Teacher

This is the central step of the experiment.

Use `road_defects.onnx` to run inference on all selected images.

For every image, generate:

- Bounding-box coordinates.
- Predicted class ID.
- Confidence score.

Save the annotations in standard YOLO detection format.

Example:

```text
class_id x_center y_center width height
```

All bounding-box coordinates must be normalized relative to the original image dimensions.

Also save confidence scores separately in JSON or another suitable metadata format because standard YOLO label files do not preserve them.

#### Confidence filtering

Experiment with a few confidence thresholds, for example:

- 0.25
- 0.40
- 0.50

These are experimental settings, not guaranteed optimal thresholds.

Do not automatically assume that high confidence means the annotation is correct.

Generate a visual inspection report with bounding boxes drawn on sample images.

#### Quality control

The coding agent must:

1. Visualize predictions from all 11 classes where available.
2. Randomly sample images for manual inspection.
3. Identify suspicious detections and false positives.
4. Identify possible missed defects through manual review.
5. Record class-wise prediction counts.
6. Record the percentage of images with no detections.

If a class has very few predictions, flag it rather than silently treating the dataset as balanced.

The purpose is to generate a reasonably clean pseudo-labelled dataset, not simply to maximize the number of annotations.

---

### 7. Phase 4 — Dataset Splitting

Avoid random image-level splitting when frames come from the same videos.

Adjacent frames are often highly similar. Placing them in both training and validation can produce misleading results.

Where source-video information is available:

- Training: frames from selected videos.
- Validation: frames from different videos.
- Test: frames from separate videos not used during training or tuning.

If the source-video identity cannot be recovered, use conservative near-duplicate grouping and document this limitation.

#### Important distinction

A validation set containing only teacher-generated labels can measure how closely the student imitates the teacher.

It cannot establish real-world detection accuracy.

For a meaningful accuracy evaluation, manually annotate a small independent validation/test subset.

This subset should include:

- Different road conditions.
- Different lighting conditions.
- Different camera angles.
- Small defects.
- Thin cracks.
- Examples from all 11 categories, wherever available.

Do not use teacher predictions as ground truth for the independent accuracy evaluation.

---

### 8. Phase 5 — Train the Student Model

Train a smaller YOLO detector using Google Colab GPU.

Start with a nano-sized Ultralytics YOLO model.

The exact model variant should be selected after inspecting available model versions and compatibility.

#### Training dataset

Use:

- Original unlabelled images.
- Teacher-generated pseudo-labels.
- Manually corrected annotations where available.

Preserve the original 11-class mapping.

#### Training objectives

The student should learn to predict:

- Defect class.
- Bounding-box location.
- Detection confidence.

Start with standard YOLO object detection training using pseudo-labels.

If confidence-weighted training or custom distillation losses are implemented, treat them as separate experiments.

Do not describe ordinary pseudo-label training as feature-level knowledge distillation.

#### Training requirements

- Use pretrained student weights.
- Use Colab GPU.
- Save the best checkpoint.
- Record training and validation losses.
- Record model architecture and parameter count.
- Save training configuration.
- Support resuming after Colab disconnection.
- Avoid validation-data leakage.
- Preserve the original teacher model.

Do not spend time implementing complex feature-level distillation in this first experiment. The original `.pt` checkpoint is unavailable, so begin with pseudo-label-based student training.

---

### 9. Phase 6 — Optimize the Student Model

After student training:

1. Export the student to ONNX.
2. Verify that ONNX predictions match the PyTorch student.
3. Benchmark ONNX Runtime CPU.
4. Convert the student to OpenVINO.
5. Benchmark OpenVINO CPU.
6. Experiment with INT8 quantization.

Compare:

| Candidate        | Runtime      | Precision |
| ---------------- | ------------ | --------- |
| Existing teacher | ONNX Runtime | Original  |
| Student          | PyTorch      | Original  |
| Student          | ONNX Runtime | FP32      |
| Student          | OpenVINO     | FP32      |
| Student          | OpenVINO     | INT8      |

Use a representative calibration dataset for INT8 post-training quantization.

Evaluate the effect of quantization on small potholes and thin cracks.

Do not assume INT8 will always improve performance. Benchmark the actual CPU backend.

---

### 10. Phase 7 — CPU Benchmarking

The final goal is CPU-only inference.

Use the Intel Core Ultra 9 185H laptop as the primary target device when available.

Compare the teacher and student on the same CPU.

Measure:

- Model loading time.
- Warm-up time.
- Average inference latency.
- Median inference latency.
- P95 inference latency.
- FPS.
- Peak RAM consumption.
- Model size.
- Preprocessing time.
- Postprocessing/NMS time.

Use identical input images, image resolution and inference settings.

Separate model-only latency from complete image-processing latency.

Run enough iterations to produce stable results.

Colab CPU performance must not be treated as equivalent to the target laptop's CPU performance.

---

### 11. Phase 8 — Small Video Demonstration

After selecting the best candidate, create a simple inference demonstration.

Input:

A road video or a sequence of extracted road frames.

Output:

- Detected road defects.
- Bounding boxes.
- Class labels.
- Confidence scores.
- Processed output video, if video input is available.

Measure end-to-end FPS.

Keep the implementation simple. Do not introduce an LLM, agentic framework or additional prediction system.

The objective is a lightweight detection pipeline.

---

### 12. Experiment Tracking

For every experiment, record:

- Experiment ID.
- Model architecture.
- Model checkpoint.
- Dataset version.
- Number of training images.
- Number of pseudo-labels.
- Per-class annotation counts.
- Input resolution.
- Confidence threshold.
- Runtime.
- Precision.
- Model size.
- Training configuration.
- Accuracy metrics, if independently labelled data exists.
- CPU latency.
- FPS.
- RAM consumption.

Save all results to CSV and JSON.

Do not fabricate missing accuracy or speed metrics.

#### Final comparison table

| Model            | Size | Precision | mAP50 | mAP50-95 | CPU Latency | FPS |
| ---------------- | ---: | --------- | ----: | -------: | ----------: | --: |
| Existing teacher |      |           |       |          |             |     |
| Student FP32     |      |           |       |          |             |     |
| Student INT8     |      |           |       |          |             |     |

If no independent ground-truth annotations exist, mark mAP as unavailable rather than reporting pseudo-label agreement as actual accuracy.

---

### 13. Expected Deliverables

Create the following Colab notebooks:

**Notebook 1: `01_teacher_inspection_and_baseline.ipynb`**

- Environment setup.
- GPU detection.
- ONNX model inspection.
- Output tensor inspection.
- Teacher inference.
- Baseline CPU benchmark.

**Notebook 2: `02_dataset_and_pseudo_label_generation.ipynb`**

- Load local road frames.
- Dataset inspection.
- Duplicate filtering.
- Teacher inference.
- YOLO annotation generation.
- Confidence filtering.
- Visual annotation inspection.
- Dataset splitting.

**Notebook 3: `03_student_training.ipynb`**

- Load pseudo-labelled dataset.
- Configure student model.
- Train on Colab GPU.
- Save checkpoints.
- Record training results.

**Notebook 4: `04_student_export_and_optimization.ipynb`**

- ONNX export.
- Prediction verification.
- OpenVINO conversion.
- INT8 quantization.

**Notebook 5: `05_final_cpu_benchmark.ipynb`**

- Teacher-versus-student comparison.
- Latency benchmarking.
- FPS benchmarking.
- Model-size comparison.
- Final results report.

Also deliver:

- Trained student `.pt` checkpoint.
- Student ONNX model.
- OpenVINO model.
- INT8 model, if successful.
- Pseudo-labelled dataset.
- Annotation visualization samples.
- Experiment configuration files.
- CSV benchmark reports.
- Final comparison report.

---

### 14. Execution Rules

1. Never overwrite the original `road_defects.onnx`.
2. Do not assume the original training dataset exists.
3. Do not assume the original `.pt` checkpoint exists.
4. Do not waste time trying to recover the `.pt` checkpoint before beginning.
5. Use the ONNX teacher to generate pseudo-labels.
6. Use Colab GPU for student training.
7. Keep the 11-class mapping unchanged.
8. Preserve the original image resolution during dataset preparation.
9. Test lower input resolutions as separate experiments.
10. Avoid random frame-level validation splits where source videos are known.
11. Keep an independent manually verified test subset wherever possible.
12. Never claim that pseudo-label agreement proves real-world accuracy.
13. Never claim speed improvements without actual CPU benchmarks.
14. Save checkpoints and outputs to Google Drive.
15. Make every notebook executable from a fresh Colab session.

---

### 15. Recommended Execution Order

This is a small experiment. Prioritize completing a working end-to-end pipeline over implementing every possible optimization.

**Stage 1:** Inspect the ONNX teacher and benchmark it.

**Stage 2:** Load existing road frames and generate pseudo-labels.

**Stage 3:** Inspect annotation quality and prepare the dataset.

**Stage 4:** Train one nano-sized YOLO student on Colab GPU.

**Stage 5:** Export the student to ONNX and benchmark CPU inference.

**Stage 6:** Test OpenVINO and INT8 optimization.

**Stage 7:** Compare teacher and student on the target CPU.

Only expand the experiments if the first student demonstrates promising results.

### 16. First Task for the Coding Agent

Start by creating `01_teacher_inspection_and_baseline.ipynb`.

Before implementing the complete pipeline:

1. Confirm that `road_defects.onnx` loads successfully.
2. Inspect its inputs and outputs.
3. Verify the detection postprocessing.
4. Run inference on 10–20 sample road frames.
5. Visualize the predictions.
6. Measure baseline CPU latency.
7. Report any issues before moving to pseudo-label generation.

Do not start student training until teacher inference and bounding-box decoding are verified.

### Final Objective

Demonstrate whether a smaller YOLO student, trained using pseudo-labels generated by the existing ONNX teacher, can achieve substantially faster CPU inference while retaining acceptable road-defect detection performance.

The result of this experiment should tell us whether investing in more advanced distillation and compression is worthwhile.
