"""Detection metrics with Ultralytics' definitions, for any detector in rd_common.

One evaluator for every candidate (teacher ONNX, student PyTorch / ONNX / OpenVINO FP32 / INT8),
so differences come from the models, not from different validation code paths.

What the numbers mean depends on the reference labels:
  * teacher pseudo-labels -> AGREEMENT with the teacher (never accuracy);
  * independent human labels (manual_test/, an original dataset) -> accuracy.
Callers must say which, and this module never relabels one as the other.

Matching and AP follow ultralytics (BaseValidator.match_predictions + metrics.ap_per_class):
10 IoU thresholds 0.50:0.95, same-class matches, each label used once, 101-point
interpolated AP, precision/recall reported at the confidence that maximises mean F1.
One difference: Ultralytics' validator runs NMS with multi_label=True (an anchor may yield
boxes for several classes); here NMS is single-label, exactly as deployed. Expect values
slightly below `model.val()`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rd_common import CLASS_NAMES, NUM_CLASSES, iou_matrix

IOU_THRS = np.linspace(0.5, 0.95, 10)


def read_yolo_labels(txt: Path, hw: tuple[int, int]):
    """YOLO txt (normalised xywh) -> (xyxy pixels [n,4], cls [n])."""
    h, w = hw
    rows = []
    if Path(txt).exists():
        for line in Path(txt).read_text().splitlines():
            if line.strip():
                c, x, y, bw, bh = map(float, line.split()[:5])
                rows.append([c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    a = np.asarray(rows, np.float64).reshape(-1, 5)
    return a[:, 1:], a[:, 0].astype(np.int64)


def match_predictions(pred_cls, gt_cls, iou):
    """[n_pred, 10] bool: is prediction i a true positive at IoU threshold k (Ultralytics logic)."""
    correct = np.zeros((len(pred_cls), len(IOU_THRS)), bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct
    iou = iou.T * (gt_cls[:, None] == pred_cls[None, :])   # [n_gt, n_pred]
    for k, t in enumerate(IOU_THRS):
        m = np.array(np.nonzero(iou >= t)).T                 # (gt, pred) pairs
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), k] = True
    return correct


class DetEval:
    """Accumulate per-image predictions and references, then summarise."""

    def __init__(self):
        self.tp, self.conf, self.pcls, self.gcls = [], [], [], []
        self.n_images = 0

    def add(self, pred_xyxy, pred_conf, pred_cls, gt_xyxy, gt_cls):
        pred_cls = np.asarray(pred_cls, np.int64)
        gt_cls = np.asarray(gt_cls, np.int64)
        iou = iou_matrix(np.asarray(pred_xyxy, np.float64), np.asarray(gt_xyxy, np.float64))
        self.tp.append(match_predictions(pred_cls, gt_cls, iou))
        self.conf.append(np.asarray(pred_conf, np.float64))
        self.pcls.append(pred_cls)
        self.gcls.append(gt_cls)
        self.n_images += 1

    def summary(self) -> dict:
        from ultralytics.utils.metrics import ap_per_class
        tp = np.concatenate(self.tp) if self.tp else np.zeros((0, 10), bool)
        conf = np.concatenate(self.conf) if self.conf else np.zeros(0)
        pcls = np.concatenate(self.pcls) if self.pcls else np.zeros(0, np.int64)
        gcls = np.concatenate(self.gcls) if self.gcls else np.zeros(0, np.int64)
        out = {"n_images": self.n_images, "n_reference_boxes": int(len(gcls)), "n_predictions": int(len(conf))}
        if len(gcls) == 0:
            out.update(mAP50=None, mAP50_95=None, precision=None, recall=None, per_class={})
            return out
        res = ap_per_class(tp, conf, pcls, gcls)
        _, _, p, r, _, ap, ucls = res[:7]
        out.update(mAP50=float(ap[:, 0].mean()), mAP50_95=float(ap.mean()),
                   precision=float(p.mean()), recall=float(r.mean()),
                   per_class={CLASS_NAMES[int(c)]: {"AP50": float(ap[i, 0]), "AP50_95": float(ap[i].mean()),
                                                    "P": float(p[i]), "R": float(r[i]),
                                                    "n_ref": int((gcls == c).sum())}
                              for i, c in enumerate(ucls)})
        return out


def evaluate_detector(det, images, label_dir, conf=0.001, iou=0.7, max_det=300, keep_preds=False):
    """Run `det` (rd_common detector) on image paths; compare with YOLO labels in label_dir.

    Returns (summary dict, list of per-image predictions if keep_preds).
    conf=0.001 is the standard low threshold for computing AP over the full PR curve.
    """
    import cv2
    ev, preds = DetEval(), []
    for p in images:
        p = Path(p)
        im = cv2.imread(str(p))
        d = det(im, conf=conf, iou=iou, max_det=max_det)
        g_xyxy, g_cls = read_yolo_labels(Path(label_dir) / (p.stem + ".txt"), im.shape[:2])
        ev.add(d.xyxy, d.conf, d.cls, g_xyxy, g_cls)
        if keep_preds:
            preds.append({"image": str(p), "hw": im.shape[:2], "xyxy": d.xyxy, "conf": d.conf, "cls": d.cls,
                          "gt_xyxy": g_xyxy, "gt_cls": g_cls})
    return ev.summary(), preds


def recall_by_group(preds, conf=0.25, iou_thr=0.5, size_edges=(0.0005, 0.002)):
    # size_edges: area fractions; notebook 04 passes the terciles of the reference boxes
    """Same-class recall of reference boxes at an operating threshold, split by class and by box
    size (area as a fraction of the image: small < edges[0] <= medium < edges[1] <= large).
    Used to see what a model (e.g. INT8) loses on small potholes and thin cracks."""
    rows = []
    for r in preds:
        h, w = r["hw"]
        keep = r["conf"] >= conf
        pb, pc = r["xyxy"][keep], r["cls"][keep]
        iou = iou_matrix(np.asarray(r["gt_xyxy"]), pb) if len(pb) else np.zeros((len(r["gt_cls"]), 0))
        for j, (b, c) in enumerate(zip(r["gt_xyxy"], r["gt_cls"])):
            frac = (b[2] - b[0]) * (b[3] - b[1]) / (h * w)
            size = "small" if frac < size_edges[0] else "medium" if frac < size_edges[1] else "large"
            hit = bool(iou.shape[1] and ((iou[j] >= iou_thr) & (pc == c)).any())
            thin = min(b[2] - b[0], b[3] - b[1]) / max(1e-9, max(b[2] - b[0], b[3] - b[1])) < 1 / 3
            rows.append({"cls": CLASS_NAMES[int(c)], "size": size, "thin": thin, "found": hit})
    return rows
