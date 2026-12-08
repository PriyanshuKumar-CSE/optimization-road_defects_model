"""Extract frames from the original (unblurred) survey videos at full resolution.

    python src/extract_frames.py --videos road_defect_experiment/videos.csv \
        --out road_defect_experiment/frames_1080p --fps 1 --workers 4

videos.csv columns: video_id, package, path. Use --make-videos-csv to build it from
bench/ (unit.json of every TRRDA unit + the Ramnagar pilot).

Output: <out>/<video_id>/<frame_idx:06d>.jpg (0-based frame index in the video) and
<out>/manifest.csv. Each video is written to a temp dir and renamed when complete,
so an interrupted run resumes by skipping finished videos. Source videos are only read.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

PILOT_VIDEO = "/home/priyanshu/cognecto/phyos-footage-vs-log/inputs/video/TRIPURA-RAMNAGAR-RD3__R&B_Road_Tripura_PC.mp4"


def make_videos_csv(bench: Path, out_csv: Path):
    rows = []
    for uj in sorted(bench.glob("trrda-sonnet55-v1/units/*/unit.json")):
        u = json.loads(uj.read_text())
        rows.append({"video_id": u["unit"], "package": u["package"], "path": u["video"]})
    if Path(PILOT_VIDEO).exists():
        rows.append({"video_id": "PILOT-ramnagar", "package": "PILOT-ramnagar", "path": PILOT_VIDEO})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "package", "path"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} videos -> {out_csv}")


def extract_one(args):
    video_id, package, path, out_root, fps_out, quality = args
    final = Path(out_root) / video_id
    meta_path = final / "_frames.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    tmp = Path(out_root) / f".tmp_{video_id}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / fps_out))
    rows, idx = [], 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                name = f"{idx:06d}.jpg"
                cv2.imwrite(str(tmp / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                rows.append({"video_id": video_id, "package": package, "frame_idx": idx,
                             "t_s": round(idx / fps, 3), "rel_path": f"{video_id}/{name}",
                             "w": frame.shape[1], "h": frame.shape[0]})
        idx += 1
    cap.release()
    meta = {"video_id": video_id, "package": package, "source": path, "video_fps": fps,
            "frames_in_video": n_total, "frames_decoded": idx, "step": step,
            "jpeg_quality": quality, "rows": rows}
    (tmp / "_frames.json").write_text(json.dumps(meta))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="road_defect_experiment/videos.csv")
    ap.add_argument("--make-videos-csv", action="store_true")
    ap.add_argument("--bench", default="bench")
    ap.add_argument("--out", default="road_defect_experiment/frames_1080p")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.make_videos_csv:
        make_videos_csv(Path(a.bench), Path(a.videos))
    with open(a.videos) as f:
        vids = list(csv.DictReader(f))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(v["video_id"], v["package"], v["path"], str(out), a.fps, a.quality) for v in vids]
    metas = []
    with ProcessPoolExecutor(a.workers) as ex:
        for m in ex.map(extract_one, jobs):
            print(f"{m['video_id']:48s} {len(m['rows']):5d} frames", flush=True)
            metas.append(m)
    rows = [r for m in metas for r in m["rows"]]
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"total {len(rows)} frames from {len(metas)} videos -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
