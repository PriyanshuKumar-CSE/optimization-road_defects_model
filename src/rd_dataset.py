"""Dataset inspection, filtering, pseudo-label writing, splitting and export.

Nothing here modifies the source images: filtering produces decisions (CSV), and
the exported dataset uses hard links (or copies) of the kept frames.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rd_common import CLASS_NAMES, NUM_CLASSES, iou_matrix


# ------------------------------------------------------------------ inspection
def _dhash_bits(gray: np.ndarray, size: int = 16) -> np.ndarray:
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def inspect_one(path: Path) -> dict:
    rec = {"readable": False}
    try:
        data = path.read_bytes()
    except OSError as e:
        return {**rec, "error": str(e)}
    rec["bytes"] = len(data)
    rec["md5"] = hashlib.md5(data).hexdigest()
    rec["format"] = ("jpeg" if data[:3] == b"\xff\xd8\xff" else "png" if data[:8] == b"\x89PNG\r\n\x1a\n"
                     else "other")
    rec["truncated"] = rec["format"] == "jpeg" and not data.rstrip(b"\x00").endswith(b"\xff\xd9")
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return {**rec, "error": "decode failed"}
    h, w = im.shape[:2]
    rec.update(readable=True, w=w, h=h)
    g = cv2.cvtColor(cv2.resize(im, (960, int(round(960 * h / w))), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY)
    gh, gw = g.shape
    road = g[int(gh * 0.55):, int(gw * 0.15):int(gw * 0.85)]  # lower-centre: where the road is
    rec["sharpness_road"] = float(cv2.Laplacian(road, cv2.CV_64F).var())
    rec["sharpness_full"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
    rec["brightness"] = float(g.mean())
    rec["contrast"] = float(g.std())
    # flat 16x16 blocks: grey/smeared areas from broken H.264 data, or a covered lens
    lower = g[int(gh * 0.55):]  # road area only: open sky is legitimately flat
    bh, bw = lower.shape[0] // 16, gw // 16
    blocks = lower[:bh * 16, :bw * 16].reshape(bh, 16, bw, 16).std(axis=(1, 3))
    rec["flat_block_frac"] = float((blocks < 1.5).mean())
    rec["dhash"] = np.packbits(_dhash_bits(g)).tobytes().hex()
    return rec


def inspect_images(root: Path, manifest: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    paths = [root / p for p in manifest.rel_path]
    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(inspect_one, paths))
    recs = pd.DataFrame(recs)
    base = manifest.drop(columns=[c for c in recs.columns if c in manifest.columns])  # measured values win
    return pd.concat([base.reset_index(drop=True), recs], axis=1)


def hamming_hex(a: str, b: str) -> int:
    return int(np.unpackbits(np.frombuffer(bytes.fromhex(a), np.uint8)
                             ^ np.frombuffer(bytes.fromhex(b), np.uint8)).sum())


# ------------------------------------------------------------------- filtering
def filter_decisions(df: pd.DataFrame, near_dup_bits: int = 16, blur_rel: float = 0.08,
                     blur_abs_pct: float = 1.0, dark: float = 20, bright: float = 235,
                     low_contrast: float = 12, flat_frac: float = 0.35) -> pd.DataFrame:
    """Return one row per image with `decision` (keep/drop/review) and `reasons`.

    - corrupt: unreadable or truncated JPEG                          -> drop
    - exact duplicate (same md5 as an earlier image)                 -> drop
    - near-duplicate of the previous KEPT frame of the same video
      (dHash-256 Hamming distance <= near_dup_bits; vehicle stopped) -> drop
      (calibrated by eye: distances 7-14 were a stopped vehicle; the 1st
      percentile of consecutive-frame distance is ~47)
    - extremely blurry: FULL-frame sharpness below blur_rel x the video's
      median AND below the global blur_abs_pct percentile            -> drop
      (road-region sharpness is not used to drop: smooth new asphalt
      and tree shade score low while being perfectly usable)
    - irrelevant/degenerate: very dark, blown out, no contrast       -> drop
    - many flat blocks in the road area (possible broken-video smear) -> review (kept, flagged)
    Frames with no teacher detections are NOT dropped.
    """
    df = df.copy().sort_values(["video_id", "frame_idx"]).reset_index(drop=True)
    reasons = [[] for _ in range(len(df))]
    decision = ["keep"] * len(df)
    seen_md5 = {}
    blur_floor = np.percentile(df.loc[df.readable, "sharpness_full"], blur_abs_pct)
    vid_median = df[df.readable].groupby("video_id").sharpness_full.median()
    near_dup_of = [None] * len(df)
    last_kept = {}
    for i, r in df.iterrows():
        def drop(why):
            reasons[i].append(why); decision[i] = "drop"
        if not r.readable or r.get("truncated", False):
            drop("corrupt"); continue
        if r.md5 in seen_md5:
            drop(f"exact_duplicate_of:{seen_md5[r.md5]}"); continue
        seen_md5[r.md5] = r.rel_path
        if r.brightness < dark:
            drop("too_dark")
        if r.brightness > bright:
            drop("overexposed")
        if r.contrast < low_contrast:
            drop("no_contrast")
        if r.sharpness_full < blur_floor and r.sharpness_full < blur_rel * vid_median[r.video_id]:
            drop("extremely_blurry")
        if r.flat_block_frac > flat_frac:
            reasons[i].append("many_flat_blocks")
            if decision[i] == "keep":
                decision[i] = "review"
        prev = last_kept.get(r.video_id)
        if decision[i] != "drop" and prev is not None:
            d = hamming_hex(prev[1], r.dhash)
            if d <= near_dup_bits:
                near_dup_of[i] = prev[0]
                drop(f"near_duplicate_of:{prev[0]}(d={d})")
        if decision[i] != "drop":
            last_kept[r.video_id] = (r.rel_path, r.dhash)
    df["decision"], df["reasons"], df["near_dup_of"] = decision, [";".join(x) for x in reasons], near_dup_of
    return df


# ---------------------------------------------------------------- predictions
def load_predictions(pred_dir: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(Path(pred_dir).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[r["rel_path"]] = r
    return out


def predictions_frame(preds: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for rp, r in preds.items():
        for b in r.get("boxes", []):
            x1, y1, x2, y2 = b["xyxy"]
            rows.append({"rel_path": rp, "cls": b["cls"], "name": CLASS_NAMES[b["cls"]], "conf": b["conf"],
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2, "img_w": r["w"], "img_h": r["h"]})
    d = pd.DataFrame(rows)
    if len(d):
        d["bw"], d["bh"] = d.x2 - d.x1, d.y2 - d.y1
        d["area_frac"] = d.bw * d.bh / (d.img_w * d.img_h)
        d["aspect"] = np.maximum(d.bw / d.bh.clip(lower=1), d.bh / d.bw.clip(lower=1))
        d["yc_rel"] = (d.y1 + d.y2) / 2 / d.img_h
    return d


def flag_suspicious(det: pd.DataFrame, big_area: float = 0.35, tiny_px: float = 12,
                    max_aspect: float = 12, above_horizon: float = 0.40,
                    cross_class_iou: float = 0.6) -> pd.DataFrame:
    """Heuristic flags for detections that deserve a look. Flags are not proof of error."""
    det = det.copy()
    f = [[] for _ in range(len(det))]
    for i, r in enumerate(det.itertuples()):
        if r.area_frac > big_area: f[i].append("very_large_box")
        if min(r.bw, r.bh) < tiny_px: f[i].append("tiny_box")
        if r.aspect > max_aspect: f[i].append("extreme_aspect")
        if r.y2 / r.img_h < above_horizon: f[i].append("entirely_above_road_horizon")
    # same region claimed by two different classes (class-aware NMS keeps both)
    for rp, g in det.groupby("rel_path"):
        if len(g) < 2:
            continue
        iou = iou_matrix(g[["x1", "y1", "x2", "y2"]].to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy())
        cls = g.cls.to_numpy()
        idx = g.index.to_numpy()
        for a in range(len(g)):
            for b in range(len(g)):
                if a != b and cls[a] != cls[b] and iou[a, b] > cross_class_iou:
                    f[det.index.get_loc(idx[a])].append(f"overlaps_{CLASS_NAMES[int(cls[b])].replace(' ', '_')}")
    det["qc_flags"] = [";".join(dict.fromkeys(x)) for x in f]
    return det


def yolo_lines(boxes: list[dict], w: int, h: int, conf_thr: float) -> tuple[list[str], list[float]]:
    lines, confs = [], []
    for b in boxes:
        if b["conf"] < conf_thr:
            continue
        x1, y1, x2, y2 = b["xyxy"]
        x1, x2 = max(0.0, x1), min(float(w), x2)
        y1, y2 = max(0.0, y1), min(float(h), y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{b['cls']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        confs.append(b["conf"])
    return lines, confs


# ------------------------------------------------------------------- export
def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def flat_name(rel_path: str) -> str:
    return rel_path.replace("/", "__")


def export_dataset(images_root: Path, kept: pd.DataFrame, preds: dict, out: Path,
                   thresholds: list[float], split_col: str = "split") -> dict:
    """Ultralytics layout with one label set per threshold:
         out/images/<split>/<video>__<frame>.jpg
         out/labels_c025/<split>/<video>__<frame>.txt   (empty file = background image)
         out/confidences_c025.json                        {image: [conf per label line]}
    Notebook 03 points `labels/` at the chosen labels_cXXX directory.
    """
    stats = {}
    for _, r in kept.iterrows():
        link_or_copy(images_root / r.rel_path, out / "images" / r[split_col] / flat_name(r.rel_path))
    for t in thresholds:
        tag = f"c{int(round(t * 100)):03d}"
        conf_meta, n_lab = {}, 0
        for _, r in kept.iterrows():
            p = preds[r.rel_path]
            lines, confs = yolo_lines(p.get("boxes", []), p["w"], p["h"], t)
            name = flat_name(r.rel_path)
            lp = out / f"labels_{tag}" / r[split_col] / name.replace(".jpg", ".txt")
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("\n".join(lines) + ("\n" if lines else ""))
            conf_meta[f"{r[split_col]}/{name}"] = confs
            n_lab += len(lines)
        (out / f"confidences_{tag}.json").write_text(json.dumps(conf_meta))
        stats[tag] = n_lab
    return stats


def class_count_table(preds: dict, rel_paths, thresholds) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        counts = np.zeros(NUM_CLASSES, int)
        imgs_with = np.zeros(NUM_CLASSES, int)
        empty = 0
        for rp in rel_paths:
            cl = [b["cls"] for b in preds[rp].get("boxes", []) if b["conf"] >= t]
            empty += not cl
            for c in cl:
                counts[c] += 1
            for c in set(cl):
                imgs_with[c] += 1
        rows.append({"conf>=": t, "images": len(rel_paths), "labels": int(counts.sum()),
                     "pct_images_no_detection": round(100 * empty / max(1, len(rel_paths)), 1),
                     **{CLASS_NAMES[c]: int(counts[c]) for c in range(NUM_CLASSES)},
                     **{f"img:{CLASS_NAMES[c]}": int(imgs_with[c]) for c in range(NUM_CLASSES)}})
    return pd.DataFrame(rows).set_index("conf>=")
