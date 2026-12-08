"""Run the ONNX teacher over an image manifest and store every prediction above a low floor.

    python src/teacher_label.py --images road_defect_experiment/frames_1080p \
        --teacher road_defect_experiment/teacher/road_defects.onnx \
        --out road_defect_experiment/pseudo_dataset/teacher_predictions

Writes one JSONL per video (<out>/<video_id>.jsonl), one line per image:
    {"rel_path", "w", "h", "infer_ms", "boxes": [{"cls", "conf", "xyxy"}]}
Boxes are in original-image pixels. Keeping everything above --floor (0.05) lets
the confidence thresholds (0.25 / 0.40 / 0.50 ...) be applied later without
re-running the teacher. Finished videos are skipped, so the job is resumable.
Uses CUDA when onnxruntime-gpu and a GPU are present, CPU otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402

from rd_common import OnnxDetector, read_onnx_metadata  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="image root containing manifest.csv")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--square", action="store_true", help="640x640 instead of rect letterbox")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.7)
    a = ap.parse_args()

    import onnxruntime as ort
    prov = (["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"])
    det = OnnxDetector(a.teacher, providers=prov, imgsz=a.imgsz, rect=not a.square)
    root, out = Path(a.images), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(root / "manifest.csv") as f:
        rows = list(csv.DictReader(f))
    by_vid = defaultdict(list)
    for r in rows:
        by_vid[r["video_id"]].append(r["rel_path"])

    cfg = {"teacher": str(Path(a.teacher).resolve()), "teacher_names": read_onnx_metadata(a.teacher)["names"],
           "imgsz": a.imgsz, "rect": not a.square, "floor": a.floor, "iou": a.iou,
           "providers": det.providers, "ort_version": ort.__version__}
    (out / "_config.json").write_text(json.dumps(cfg, indent=2))
    print(cfg["providers"], f"{len(rows)} images in {len(by_vid)} videos", flush=True)

    t_start, done = time.perf_counter(), 0
    for vid, rels in by_vid.items():
        dst = out / f"{vid}.jsonl"
        if dst.exists():
            done += len(rels)
            continue
        q: queue.Queue = queue.Queue(maxsize=16)

        def reader():
            for rp in rels:
                q.put((rp, cv2.imread(str(root / rp))))
            q.put(None)

        threading.Thread(target=reader, daemon=True).start()
        tmp = dst.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as f:
            while (item := q.get()) is not None:
                rp, im = item
                if im is None:
                    f.write(json.dumps({"rel_path": rp, "error": "unreadable"}) + "\n")
                    continue
                d = det(im, conf=a.floor, iou=a.iou)
                f.write(json.dumps({"rel_path": rp, "w": im.shape[1], "h": im.shape[0],
                                    "infer_ms": round(d.timings_ms["infer"], 1),
                                    "boxes": [{"cls": int(c), "conf": round(float(s), 4),
                                               "xyxy": [round(float(v), 1) for v in b]}
                                              for b, s, c in zip(d.xyxy, d.conf, d.cls)]}) + "\n")
                done += 1
        tmp.rename(dst)
        el = time.perf_counter() - t_start
        print(f"{vid:48s} {len(rels):5d} imgs | {done}/{len(rows)} | {el/60:.1f} min elapsed", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
