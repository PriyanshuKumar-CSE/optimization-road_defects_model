"""Shared utilities for the road-defect teacher/student experiment.

Used by every notebook. Pure numpy + OpenCV + onnxruntime so it runs the same on
Colab and on the target laptop CPU.

Teacher output format (verified in notebook 01):
    output0: float32 [batch, 4 + 11, anchors]
      rows 0..3  : box centre-x, centre-y, width, height in *network input pixels*
                   (already DFL-decoded and multiplied by stride)
      rows 4..14 : per-class scores, already passed through sigmoid
    No objectness row, no NMS in the graph.
"""
from __future__ import annotations

import ast
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES: dict[int, str] = {
    0: "alligator crack",
    1: "bleeding",
    2: "depression",
    3: "edge crack",
    4: "longitudinal crack",
    5: "patching",
    6: "pothole",
    7: "ravelling",
    8: "rutting",
    9: "shoving",
    10: "transverse crack",
}
NUM_CLASSES = len(CLASS_NAMES)

# Fixed, distinguishable colours (BGR) per class for every visualisation.
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (56, 56, 255), 1: (151, 157, 255), 2: (31, 112, 255), 3: (29, 178, 255),
    4: (49, 210, 207), 5: (10, 249, 72), 6: (23, 204, 146), 7: (134, 219, 61),
    8: (211, 188, 0), 9: (255, 115, 100), 10: (236, 24, 0),
}


# --------------------------------------------------------------------------- pre
def letterbox(img: np.ndarray, new_shape=640, stride: int = 32, auto: bool = False,
              color=(114, 114, 114)):
    """Resize keeping aspect ratio and pad, matching Ultralytics' LetterBox.

    new_shape: int or (h, w). auto=True pads only to a multiple of `stride`
    (rectangular inference); auto=False pads to the full new_shape.
    Returns (padded_img, ratio, (pad_left, pad_top)).
    """
    h0, w0 = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / h0, new_shape[1] / w0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))  # (w, h)
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2
    if (w0, h0) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def to_tensor(img_bgr_lb: np.ndarray) -> np.ndarray:
    """BGR HWC uint8 -> RGB NCHW float32 in [0, 1]."""
    x = img_bgr_lb[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


# -------------------------------------------------------------------------- post
def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Greedy NMS, same rule as torchvision.ops.nms (suppress IoU > thres)."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def decode_yolo(pred: np.ndarray, conf_thres: float = 0.25, iou_thres: float = 0.7,
                max_det: int = 300, agnostic: bool = False, max_nms: int = 30000,
                max_wh: float = 7680.0):
    """Decode one image's raw output [4+nc, anchors] -> (xyxy, score, cls).

    Mirrors ultralytics.utils.nms.non_max_suppression for a detect model with
    multi_label=False: best class per anchor, confidence filter, class-offset NMS.
    Boxes are in network-input (letterboxed) pixel coordinates.
    """
    pred = pred.T  # [anchors, 4+nc]
    cls_scores = pred[:, 4:]
    cls = cls_scores.argmax(1)
    conf = cls_scores[np.arange(len(cls)), cls]
    m = conf > conf_thres
    if not m.any():
        z = np.zeros((0,), np.float32)
        return np.zeros((0, 4), np.float32), z, z.astype(np.int64)
    xywh, conf, cls = pred[m, :4], conf[m], cls[m]
    if len(conf) > max_nms:
        top = conf.argsort()[::-1][:max_nms]
        xywh, conf, cls = xywh[top], conf[top], cls[top]
    xyxy = np.empty_like(xywh)
    xyxy[:, :2] = xywh[:, :2] - xywh[:, 2:] / 2
    xyxy[:, 2:] = xywh[:, :2] + xywh[:, 2:] / 2
    offs = 0.0 if agnostic else cls[:, None].astype(np.float32) * max_wh
    keep = nms_numpy(xyxy + offs, conf, iou_thres)[:max_det]
    return xyxy[keep], conf[keep], cls[keep]


def scale_boxes_to_original(xyxy: np.ndarray, ratio: float, pad: tuple[int, int],
                            orig_hw: tuple[int, int]) -> np.ndarray:
    """Undo letterbox: remove padding, divide by ratio, clip to the original image."""
    b = xyxy.copy()
    b[:, [0, 2]] -= pad[0]
    b[:, [1, 3]] -= pad[1]
    b /= ratio
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, orig_hw[1])
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, orig_hw[0])
    return b


# ------------------------------------------------------------------------ models
@dataclass
class Detections:
    xyxy: np.ndarray          # [n, 4] original-image pixels
    conf: np.ndarray          # [n]
    cls: np.ndarray           # [n] int
    orig_hw: tuple[int, int]
    timings_ms: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.conf)

    def to_records(self) -> list[dict]:
        return [
            {"cls": int(c), "name": CLASS_NAMES[int(c)], "conf": float(s),
             "xyxy": [float(v) for v in b]}
            for b, s, c in zip(self.xyxy, self.conf, self.cls)
        ]

    def to_yolo_lines(self) -> list[str]:
        """'cls xc yc w h' normalised to the ORIGINAL image size."""
        h, w = self.orig_hw
        out = []
        for (x1, y1, x2, y2), c in zip(self.xyxy, self.cls):
            out.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                       f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        return out


def read_onnx_metadata(path) -> dict:
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    meta = {p.key: p.value for p in m.metadata_props}
    for k in ("names", "imgsz", "args"):
        if k in meta:
            try:
                meta[k] = ast.literal_eval(meta[k])
            except Exception:
                pass
    return meta


class _Detector:
    """Shared letterbox -> network -> decode + NMS -> original-pixel boxes, with timings.

    Subclasses only provide `infer(x) -> raw [1, 4+nc, anchors]`, so every backend
    (ONNX Runtime, OpenVINO, PyTorch) uses byte-identical pre- and post-processing.
    """
    imgsz: int = 640
    rect: bool = True
    load_ms: float = 0.0

    def preprocess(self, img_bgr):
        lb, r, pad = letterbox(img_bgr, self.imgsz, auto=self.rect)
        return to_tensor(lb), r, pad

    def infer(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, img_bgr, conf=0.25, iou=0.7, max_det=300, agnostic=False) -> Detections:
        t0 = time.perf_counter()
        x, r, pad = self.preprocess(img_bgr)
        t1 = time.perf_counter()
        out = self.infer(x)
        t2 = time.perf_counter()
        xyxy, s, c = decode_yolo(out[0], conf, iou, max_det, agnostic)
        xyxy = scale_boxes_to_original(xyxy, r, pad, img_bgr.shape[:2])
        t3 = time.perf_counter()
        return Detections(xyxy, s, c, img_bgr.shape[:2],
                          {"pre": (t1 - t0) * 1e3, "infer": (t2 - t1) * 1e3,
                           "post": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3,
                           "input_shape": list(x.shape)})


class OnnxDetector(_Detector):
    """ONNX Runtime YOLO detector (no NMS in graph) with timed pre/infer/post."""

    def __init__(self, path, providers=None, imgsz: int = 640, rect: bool = False,
                 intra_op_threads: int | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if intra_op_threads:
            so.intra_op_num_threads = intra_op_threads
        providers = providers or ["CPUExecutionProvider"]
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(str(path), sess_options=so, providers=providers)
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.input_name = self.session.get_inputs()[0].name
        self.providers = self.session.get_providers()
        self.imgsz = imgsz
        self.rect = rect

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: x})[0]


class OpenVINODetector(_Detector):
    """OpenVINO CPU detector for an IR (.xml/.bin) or ONNX file with the same raw output.

    static_hw=(H, W) reshapes the model to one fixed input shape (e.g. 384x640, what a
    16:9 frame becomes under rect letterboxing); None keeps the dynamic shape.
    """

    def __init__(self, path, imgsz: int = 640, rect: bool = True, static_hw=None,
                 hint: str = "LATENCY", threads: int | None = None):
        import openvino as ov
        t0 = time.perf_counter()
        core = ov.Core()
        model = core.read_model(str(path))
        if static_hw:
            model.reshape([1, 3, int(static_hw[0]), int(static_hw[1])])
        cfg = {"PERFORMANCE_HINT": hint}
        if threads:
            cfg["INFERENCE_NUM_THREADS"] = threads
        self.compiled = core.compile_model(model, "CPU", cfg)
        self.request = self.compiled.create_infer_request()
        self.output = self.compiled.output(0)
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.imgsz, self.rect, self.static_hw = imgsz, rect, static_hw

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.request.infer({0: x})[self.output]


class TorchDetector(_Detector):
    """Ultralytics .pt checkpoint run as a plain fused torch module (no Ultralytics predictor),
    so it shares this module's letterbox and NMS with the exported models."""

    def __init__(self, path, imgsz: int = 640, rect: bool = True, threads: int | None = None):
        import torch
        from ultralytics import YOLO
        if threads:
            torch.set_num_threads(threads)
        t0 = time.perf_counter()
        self.model = YOLO(str(path)).model.float().fuse().eval()
        self.load_ms = (time.perf_counter() - t0) * 1000
        self._torch = torch
        self.imgsz, self.rect = imgsz, rect

    def infer(self, x: np.ndarray) -> np.ndarray:
        with self._torch.inference_mode():
            y = self.model(self._torch.from_numpy(x))
        y = y[0] if isinstance(y, (list, tuple)) else y
        return y.numpy()


def load_detector(path, backend: str = "auto", imgsz: int = 640, rect: bool = True, **kw) -> _Detector:
    """backend: ort-cpu | ort-cuda | openvino | torch | auto (from the file suffix)."""
    path = str(path)
    if backend == "auto":
        backend = "torch" if path.endswith(".pt") else "openvino" if path.endswith(".xml") else "ort-cpu"
    if backend == "torch":
        return TorchDetector(path, imgsz, rect, threads=kw.get("threads"))
    if backend == "openvino":
        return OpenVINODetector(path, imgsz, rect, static_hw=kw.get("static_hw"),
                                hint=kw.get("hint", "LATENCY"), threads=kw.get("threads"))
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if backend == "ort-cuda" else None
    return OnnxDetector(path, prov, imgsz, rect, intra_op_threads=kw.get("threads"))


# --------------------------------------------------------------------- drawing
def draw_detections(img_bgr, det: Detections, thickness: int = 2, font_scale: float = 0.5):
    im = img_bgr.copy()
    for (x1, y1, x2, y2), s, c in zip(det.xyxy.astype(int), det.conf, det.cls):
        col = CLASS_COLORS[int(c)]
        cv2.rectangle(im, (x1, y1), (x2, y2), col, thickness)
        label = f"{CLASS_NAMES[int(c)]} {s:.2f}"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        y_t = max(y1, th + bl + 2)
        cv2.rectangle(im, (x1, y_t - th - bl - 2), (x1 + tw + 2, y_t), col, -1)
        cv2.putText(im, label, (x1 + 1, y_t - bl - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return im


# ------------------------------------------------------------------- benchmark
def latency_stats(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=np.float64)
    return {"n": int(a.size), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "min_ms": float(a.min()),
            "max_ms": float(a.max()), "std_ms": float(a.std()),
            "fps_from_mean": float(1000.0 / a.mean())}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (br - tl).clip(0).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1)
    ab = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + ab[None] - inter + 1e-9)


def match_detections(a: Detections, b: Detections, iou_thr: float = 0.5) -> dict:
    """Greedy same-class matching between two detection sets (agreement, not accuracy)."""
    iou = iou_matrix(a.xyxy, b.xyxy)
    if iou.size:
        iou = iou * (a.cls[:, None] == b.cls[None, :])
    used_b, pairs = set(), []
    for i in np.argsort(-a.conf):
        if iou.shape[1] == 0:
            break
        j = int(np.argmax(np.where([k in used_b for k in range(iou.shape[1])], -1, iou[i])))
        if iou[i, j] >= iou_thr and j not in used_b:
            used_b.add(j)
            pairs.append((int(i), j, float(iou[i, j]), float(abs(a.conf[i] - b.conf[j]))))
    return {"n_a": len(a), "n_b": len(b), "matched": len(pairs),
            "mean_iou": float(np.mean([p[2] for p in pairs])) if pairs else None,
            "max_conf_diff": float(max([p[3] for p in pairs])) if pairs else None,
            "pairs": pairs}


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
