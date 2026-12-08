"""Benchmark one detector in a fresh process so load time and peak RAM are clean.

    python bench_cpu.py --model road_defects.onnx --backend ort-cpu \
        --images list.txt --imgsz 640 --warmup 10 --iters 200 --out result.json

Backends: ort-cpu, ort-cuda, openvino (CPU). Model-only latency is measured by
re-running the network on already-preprocessed tensors; end-to-end latency
includes image decode-free preprocessing (letterbox + normalise), inference and
decode + NMS. Images are read from disk before timing starts.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402

from rd_common import (decode_yolo, latency_stats, letterbox,  # noqa: E402
                       scale_boxes_to_original, to_tensor)


def rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb():
    # VmHWM is this process's own high-water mark; ru_maxrss would include the
    # parent's (e.g. a notebook kernel's) peak, because Linux keeps it across fork+exec.
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform != "darwin" else 2**20)


def load_backend(args):
    t0 = time.perf_counter()
    if args.backend.startswith("ort"):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if args.threads:
            so.intra_op_num_threads = args.threads
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.backend == "ort-cuda" \
            else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(args.model, sess_options=so, providers=prov)
        name = sess.get_inputs()[0].name
        info = {"providers": sess.get_providers(), "ort_version": ort.__version__}
        run = lambda x: sess.run(None, {name: x})[0]  # noqa: E731
    elif args.backend == "openvino":
        import openvino as ov
        core = ov.Core()
        cfg = {"PERFORMANCE_HINT": args.ov_hint}
        if args.threads:
            cfg["INFERENCE_NUM_THREADS"] = args.threads
        model = core.read_model(args.model)
        if args.imgsz_static:
            model.reshape([1, 3, args.imgsz, args.imgsz])
        cm = core.compile_model(model, "CPU", cfg)
        req = cm.create_infer_request()
        info = {"openvino_version": ov.__version__, "hint": args.ov_hint,
                "device": core.get_property("CPU", "FULL_DEVICE_NAME")}
        run = lambda x: req.infer({0: x})[cm.output(0)]  # noqa: E731
    else:
        raise ValueError(args.backend)
    return run, (time.perf_counter() - t0) * 1000, info


def model_size_mb(path):
    p = Path(path)
    if p.suffix == ".xml":
        return (p.stat().st_size + p.with_suffix(".bin").stat().st_size) / 2**20
    return p.stat().st_size / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="ort-cpu")
    ap.add_argument("--images", required=True, help="text file, one image path per line")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--imgsz-static", action="store_true", help="reshape OV model to imgsz x imgsz")
    ap.add_argument("--rect", action="store_true", help="minimal (stride) padding instead of square")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ov-hint", default="LATENCY")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths = [line.strip() for line in Path(args.images).read_text().splitlines() if line.strip()]
    imgs = [cv2.imread(p) for p in paths]
    assert all(i is not None for i in imgs), "unreadable image in list"

    rss0 = rss_mb()
    run, load_ms, info = load_backend(args)
    rss_loaded = rss_mb()

    pre = [letterbox(im, args.imgsz, auto=args.rect) for im in imgs]
    tensors = [to_tensor(p[0]) for p in pre]

    t0 = time.perf_counter()
    first_ms = None
    for k in range(args.warmup):
        ts = time.perf_counter()
        run(tensors[k % len(tensors)])
        if first_ms is None:
            first_ms = (time.perf_counter() - ts) * 1000
    warmup_ms = (time.perf_counter() - t0) * 1000

    # model-only
    model_ms = []
    for k in range(args.iters):
        x = tensors[k % len(tensors)]
        ts = time.perf_counter()
        run(x)
        model_ms.append((time.perf_counter() - ts) * 1000)

    # end-to-end (in-memory BGR image -> final boxes in original pixels)
    pre_ms, inf_ms, post_ms, tot_ms, ndet = [], [], [], [], []
    for k in range(args.iters):
        im = imgs[k % len(imgs)]
        t_a = time.perf_counter()
        lb, r, pad = letterbox(im, args.imgsz, auto=args.rect)
        x = to_tensor(lb)
        t_b = time.perf_counter()
        out = run(x)
        t_c = time.perf_counter()
        xyxy, s, c = decode_yolo(out[0], args.conf, args.iou)
        scale_boxes_to_original(xyxy, r, pad, im.shape[:2])
        t_d = time.perf_counter()
        pre_ms.append((t_b - t_a) * 1e3); inf_ms.append((t_c - t_b) * 1e3)
        post_ms.append((t_d - t_c) * 1e3); tot_ms.append((t_d - t_a) * 1e3)
        ndet.append(len(s))

    res = {
        "label": args.label, "model": os.path.abspath(args.model),
        "model_size_mb": model_size_mb(args.model), "backend": args.backend,
        "backend_info": info, "imgsz": args.imgsz, "rect": args.rect,
        "input_shape": list(tensors[0].shape), "conf": args.conf, "iou": args.iou,
        "threads": args.threads or "default", "n_images": len(imgs),
        "warmup_iters": args.warmup, "iters": args.iters,
        "load_ms": load_ms, "first_inference_ms": first_ms, "warmup_total_ms": warmup_ms,
        "model_only": latency_stats(model_ms),
        "end_to_end": latency_stats(tot_ms),
        "preprocess": latency_stats(pre_ms), "inference_in_e2e": latency_stats(inf_ms),
        "postprocess_nms": latency_stats(post_ms),
        "mean_detections": float(np.mean(ndet)),
        "rss_before_load_mb": rss0, "rss_after_load_mb": rss_loaded,
        "rss_load_delta_mb": rss_loaded - rss0, "peak_rss_mb": peak_rss_mb(),
        "host": {"cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
                 "python": platform.python_version(), "platform": platform.platform()},
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    res["host"]["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("label", "backend", "load_ms", "model_size_mb", "peak_rss_mb")}))
    print("model-only  ", {k: round(v, 2) for k, v in res["model_only"].items()})
    print("end-to-end  ", {k: round(v, 2) for k, v in res["end_to_end"].items()})


if __name__ == "__main__":
    main()
