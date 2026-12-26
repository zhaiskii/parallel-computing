#!/usr/bin/env python3
"""PHYS 421 assignment 5: download your Sentinel-2 tile and convert it to raw arrays for C/CUDA.

Usage:  python3 get_data.py --tile 41UQQ                         (any tile listed in tiles.csv)
        python3 get_data.py --tile 41UQQ --src /shared/path      (copy from a pre-staged directory instead)

Output in ./data/<tile>/:
  <date>_B04.u16, <date>_B08.u16   red and near-infrared reflectance, 10980 x 10980, uint16, row-major
  <date>_SCL.u8                     scene classification (5490 x 5490, 20 m pixels; PHYS 521 part only)
  meta.json                         sizes, dates, scale and offset
Needs: curl, numpy, tifffile, imagecodecs  (pip install numpy tifffile imagecodecs)
"""
import argparse, csv, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/sentinel-2-c1-l2a"
SCALE, OFFSET_DN = 1e-4, 1000          # reflectance = (DN - 1000) * 1e-4   (STAC raster:bands)


def item_url(item_id, band):
    # S2B_T42UXB_20260712T062302_L2A -> 42/U/XB/2026/7/<id>/B04.tif
    tile = item_id.split("_")[1][1:]
    date = item_id.split("_")[2]
    return f"{BASE}/{tile[:2]}/{tile[2]}/{tile[3:]}/{date[:4]}/{int(date[4:6])}/{item_id}/{band}.tif"


def fetch(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0 and not os.path.exists(dst + ".part"):
        return
    open(dst + ".part", "w").close()
    for attempt in range(10):                      # NU <-> AWS links can stall: resume until complete
        r = subprocess.run(["curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-all-errors",
                            "--speed-time", "60", "--speed-limit", "10000", "-C", "-", "-o", dst, url])
        if r.returncode == 0:
            os.remove(dst + ".part"); return
        print(f"  download interrupted (curl exit {r.returncode}), resuming...", flush=True)
    sys.exit(f"could not download {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", required=True)
    ap.add_argument("--src", help="directory with pre-downloaded .tif files (instructor copy)")
    ap.add_argument("--no-scl", action="store_true", help="skip the SCL band (PHYS 421 students may skip)")
    a = ap.parse_args()

    tile = a.tile
    row = {r["tile"]: r for r in csv.DictReader(open(f"{HERE}/tiles.csv"))}.get(tile) or sys.exit(f"unknown tile {tile}")

    import numpy as np, tifffile
    out = os.path.join("data", tile); os.makedirs(out, exist_ok=True)
    meta = {"tile": tile, "lon": float(row["lon"]), "lat": float(row["lat"]),
            "scale": SCALE, "offset_dn": OFFSET_DN, "nodata_dn": 0, "dates": []}
    for key in ("item_early", "item_late"):
        item = row[key]; date = item.split("_")[2][:8]
        bands = ["B04", "B08"] + ([] if a.no_scl else ["SCL"])
        for b in bands:
            tif = os.path.join(out, f"{date}_{b}.tif")
            if a.src:
                shutil.copy(os.path.join(a.src, tile, os.path.basename(tif)), tif)
            else:
                print(f"downloading {tile} {date} {b} ...", flush=True); fetch(item_url(item, b), tif)
            arr = tifffile.imread(tif)
            raw = os.path.join(out, f"{date}_{b}." + ("u8" if b == "SCL" else "u16"))
            arr.astype("u1" if b == "SCL" else "<u2").tofile(raw)
            meta.setdefault("shape", {})[b] = list(arr.shape)
            print(f"  {raw}: {arr.shape} {arr.dtype}, min {arr.min()}, max {arr.max()}", flush=True)
        meta["dates"].append(date)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("done:", os.path.join(out, "meta.json"))


if __name__ == "__main__":
    main()
