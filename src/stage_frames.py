"""Stage the bench road frames into road_defect_experiment/raw_images without touching bench/.

Layout produced:
    <exp>/raw_images/<video_id>/<frame>.jpg      (hard links when possible, else copies)
    <exp>/raw_images/manifest.csv                 video_id, package, frame, t_s, rel_path, src_path
    <exp>/raw_images.zip  (with --zip)            upload this single file to Google Drive

video_id is the bench unit name (one source video each); package is the road
(TRxxxxP3), which is the grouping used for leakage-free splits.

    python src/stage_frames.py --bench bench --exp road_defect_experiment [--zip]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import zipfile
from pathlib import Path


def iter_units(bench: Path):
    for fj in sorted(bench.glob("trrda-sonnet55-v1/units/*/frames.json")):
        unit_dir = fj.parent
        unit = json.loads((unit_dir / "unit.json").read_text())
        yield unit["unit"], unit["package"], unit_dir, json.loads(fj.read_text())
    pilot = bench / "pilot-ramnagar-sonnet-20261113"
    if (pilot / "frames.json").exists():
        yield "PILOT-ramnagar", "PILOT-ramnagar", pilot, json.loads((pilot / "frames.json").read_text())


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="bench")
    ap.add_argument("--exp", default="road_defect_experiment")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    bench, exp = Path(a.bench).resolve(), Path(a.exp).resolve()
    out = exp / "raw_images"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for vid, pkg, udir, fj in iter_units(bench):
        (out / vid).mkdir(exist_ok=True)
        for fr in fj["frames"]:
            src = udir / "frames" / Path(fr["jpg"]).name
            if not src.exists():
                continue
            rel = f"{vid}/{Path(fr['jpg']).name}"
            link_or_copy(src, out / rel)
            rows.append({"video_id": vid, "package": pkg, "frame": fr.get("frame"),
                         "t_s": fr.get("t"), "rel_path": rel, "src_path": str(src)})
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"staged {len(rows)} frames from {len({r['video_id'] for r in rows})} videos -> {out}")
    if a.zip:
        zp = exp / "raw_images.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:  # JPEGs don't compress
            z.write(out / "manifest.csv", "raw_images/manifest.csv")
            for r in rows:
                z.write(out / r["rel_path"], f"raw_images/{r['rel_path']}")
        print(f"zip -> {zp} ({zp.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
