"""Phase 8 demo: run one detector over a road video, draw boxes, write an MP4, measure FPS.

    python demo_video.py --model student.xml --backend openvino --static-hw 384x640 \
        --video road.mp4 --start-s 120 --seconds 30 --out demo.mp4 --json demo.json

Every frame of the clip is processed (no skipping). Timings are per stage:
decode (cv2 read) | preprocess | inference | decode + NMS | drawing | resize + encode.
`fps_detection_pipeline` = decode..drawing (what a live system needs);
`fps_including_video_write` adds writing the demo file.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rd_common import CLASS_NAMES, draw_detections, latency_stats, load_detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--static-hw", default="")
    ap.add_argument("--video", required=True)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--out-width", type=int, default=1280, help="demo file width (drawing is done at full res)")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    static_hw = tuple(int(v) for v in args.static_hw.lower().split("x")) if args.static_hw else None
    det = load_detector(args.model, args.backend, imgsz=args.imgsz, rect=True, static_hw=static_hw)
    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"cannot open {args.video}"
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start_s * 1000)
    n_frames = int(round(args.seconds * fps_in))

    writer, t = None, {k: [] for k in ("decode", "pre", "infer", "post", "draw", "write")}
    classes, n_det = Counter(), []
    # one untimed warm-up inference so the first frame does not carry compile / allocation cost
    ok, frame = cap.read()
    assert ok, "no frames at start position"
    det(frame, conf=args.conf, iou=args.iou)
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start_s * 1000)
    wall0 = time.perf_counter()
    for i in range(n_frames):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        t1 = time.perf_counter()
        d = det(frame, conf=args.conf, iou=args.iou)
        t2 = time.perf_counter()
        vis = draw_detections(frame, d, thickness=3, font_scale=0.9)
        t3 = time.perf_counter()
        h, w = vis.shape[:2]
        out_h = int(round(h * args.out_width / w / 2) * 2)
        small = cv2.resize(vis, (args.out_width, out_h), interpolation=cv2.INTER_AREA)
        cv2.putText(small, f"{args.label}  frame {i}  {len(d)} det", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if writer is None:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (args.out_width, out_h))
        writer.write(small)
        t4 = time.perf_counter()
        t["decode"].append((t1 - t0) * 1e3); t["pre"].append(d.timings_ms["pre"])
        t["infer"].append(d.timings_ms["infer"]); t["post"].append(d.timings_ms["post"])
        t["draw"].append((t3 - t2) * 1e3); t["write"].append((t4 - t3) * 1e3)
        classes.update(CLASS_NAMES[int(c)] for c in d.cls); n_det.append(len(d))
    wall = time.perf_counter() - wall0
    cap.release()
    if writer is not None:
        writer.release()

    h264 = False
    if writer is not None and shutil.which("ffmpeg"):
        # untimed: shrink the demo file (OpenCV's mp4v is ~4 MB/s) to H.264; timings above are unaffected
        tmp = str(Path(args.out).with_suffix(".h264.mp4"))
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", args.out, "-c:v", "libx264", "-crf", "28",
                            "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp])
        if r.returncode == 0:
            Path(tmp).replace(args.out); h264 = True
    n = len(t["decode"])
    pipe = np.array(t["decode"]) + np.array(t["pre"]) + np.array(t["infer"]) + np.array(t["post"]) + np.array(t["draw"])
    res = {"label": args.label, "model": str(Path(args.model).resolve()), "backend": args.backend, "static_hw": static_hw,
           "video": args.video, "video_fps": fps_in, "start_s": args.start_s, "frames": n,
           "input_hw": list(frame.shape[:2]) if n else None, "conf": args.conf, "iou": args.iou,
           "stage_mean_ms": {k: float(np.mean(v)) for k, v in t.items()},
           "detection_pipeline": latency_stats(pipe.tolist()),
           "fps_detection_pipeline": float(1000 / pipe.mean()),
           "fps_including_video_write": float(n / wall), "realtime_factor_vs_video": float(1000 / pipe.mean() / fps_in),
           "detections_total": int(sum(n_det)), "frames_with_detections": int(sum(1 for k in n_det if k)),
           "detections_by_class": dict(classes), "out": str(Path(args.out).resolve()),
           "out_codec": "h264 (ffmpeg, after timing)" if h264 else "mp4v"}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("label", "frames", "fps_detection_pipeline", "fps_including_video_write",
                                          "detections_total")}, indent=1))


if __name__ == "__main__":
    main()
