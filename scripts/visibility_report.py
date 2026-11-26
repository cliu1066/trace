"""Show which people were scored and how much each one's visibility changed.

Reads the per-frame CSV written by `latency --csv` (one scene = one scored person) and the
gray frames, and writes to --out (default results/visibility_report/):

  people.csv        one row per person: image, box, pre score, converged post score, gain,
                    final clip/tile, category
  frames/<img>.jpg  each frame with every scored person outlined in their category colour and
                    labelled "pre -> post (gain)": this is how to see who was scored in an image
  <category>.jpg    side-by-side crops (original | enhanced at the converged setting) of every
                    person in that category, worst gain first

Categories (same rule as `latency --visible-score/--no-harm`):
  needs_help_pass   pre <  visible score, gained >= 10%            (green)
  needs_help_fail   pre <  visible score, gained <  10%            (red)
  visible_ok        pre >= visible score, not worse than no-harm x (blue)
  visible_worse     pre >= visible score, made worse               (orange)

The enhanced crop is recomputed with OpenCV CLAHE at the person's final clip/tile on the whole
frame, as the C++ pipeline does.

Usage:
  ./build/latency --metric fast --frame 1440x1080 --csv results/latency_people_fast.csv
  python3 scripts/visibility_report.py --csv results/latency_people_fast.csv
"""
import argparse
import csv
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

COLORS = {"needs_help_pass": (0, 190, 0), "needs_help_fail": (0, 0, 230),
          "visible_ok": (230, 140, 0), "visible_worse": (0, 140, 255)}


def window(x, y, w, h, W, H):
    """Box + gap + background ring, clipped (the area the metric looks at; src/regions.cpp)."""
    g = max(4, round(0.1 * min(w, h))) + round(0.75 * max(w, h))
    x0, y0 = max(0, x - g), max(0, y - g)
    return x0, y0, min(W, x + w + g) - x0, min(H, y + h + g) - y0


def load_people(csv_path):
    people = OrderedDict()  # (scene, x, y, w, h) -> dict, in run order
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if "x" not in r:
                raise SystemExit("this CSV has no box columns: rerun latency (it now writes scene,x,y,w,h,...)")
            k = (r["scene"], int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))
            p = people.setdefault(k, {"pre": float(r["pre_score"])})
            p["post"] = float(r["post_score"])  # last row wins: the "best" row (best setting found) if present
            p["clip"], p["tile"] = float(r["clip"]), int(r["tile"])
    return people


def categorize(p, visible, no_harm):
    p["gain"] = p["post"] / p["pre"] - 1 if p["pre"] > 0 else 0.0
    if p["pre"] < visible:
        p["cat"] = "needs_help_pass" if p["post"] >= 1.10 * p["pre"] else "needs_help_fail"
    else:
        p["cat"] = "visible_ok" if p["post"] >= no_harm * p["pre"] else "visible_worse"


def label(p):
    return f"{p['pre']:.0f}->{p['post']:.0f} ({100 * p['gain']:+.0f}%)"


def put(img, text, org, color, scale=0.5):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def clahe(gray, clip, tile):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def tile_for(gray, key, p, height=260):
    _, x, y, w, h = key
    H, W = gray.shape
    wx, wy, ww, wh = window(x, y, w, h, W, H)
    orig = cv2.cvtColor(gray[wy:wy + wh, wx:wx + ww], cv2.COLOR_GRAY2BGR)
    enh = cv2.cvtColor(clahe(gray, p["clip"], p["tile"])[wy:wy + wh, wx:wx + ww], cv2.COLOR_GRAY2BGR)
    for im in (orig, enh):
        cv2.rectangle(im, (x - wx, y - wy), (x - wx + w, y - wy + h), COLORS[p["cat"]], 2)
    s = height / wh
    pair = np.hstack([cv2.resize(orig, None, fx=s, fy=s), np.full((height, 4, 3), 255, np.uint8),
                      cv2.resize(enh, None, fx=s, fy=s)])
    head = np.zeros((44, pair.shape[1], 3), np.uint8)
    put(head, key[0], (4, 16), (255, 255, 255), 0.45)
    put(head, f"{label(p)}  clip {p['clip']:.1f} tile {p['tile']}", (4, 36), COLORS[p["cat"]], 0.45)
    return np.vstack([head, pair])


def grid(tiles, width=1800):
    rows, row, rw = [], [], 0
    for t in tiles:
        if row and rw + t.shape[1] > width:
            rows.append(row)
            row, rw = [], 0
        row.append(t)
        rw += t.shape[1] + 6
    if row:
        rows.append(row)
    out = []
    for r in rows:
        hh = max(t.shape[0] for t in r)
        line = np.full((hh + 6, width, 3), 40, np.uint8)
        xo = 0
        for t in r:
            line[:t.shape[0], xo:xo + t.shape[1]] = t
            xo += t.shape[1] + 6
        out.append(line)
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/latency_people_fast.csv", help="per-frame CSV from latency --csv")
    ap.add_argument("--images", default="images/people_gray")
    ap.add_argument("--out", default="results/visibility_report")
    ap.add_argument("--visible-score", type=float, default=50.0)
    ap.add_argument("--no-harm", type=float, default=0.95)
    a = ap.parse_args()

    people = load_people(a.csv)
    for p in people.values():
        categorize(p, a.visible_score, a.no_harm)
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    with open(out / "people.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "x", "y", "w", "h", "pre", "post", "gain_pct", "clip", "tile", "category"])
        for k, p in sorted(people.items(), key=lambda kv: kv[1]["gain"]):
            wr.writerow([*k, f"{p['pre']:.1f}", f"{p['post']:.1f}", f"{100 * p['gain']:.1f}", p["clip"], p["tile"], p["cat"]])

    grays, tiles = {}, {c: [] for c in COLORS}
    by_image = OrderedDict()
    for k, p in people.items():
        by_image.setdefault(k[0], []).append((k, p))
    for name, items in by_image.items():
        gray = cv2.imread(str(Path(a.images) / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"skip {name}: not found in {a.images}")
            continue
        grays[name] = gray
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for k, p in items:
            _, x, y, w, h = k
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[p["cat"]], 2)
            put(frame, label(p), (x, max(14, y - 5)), COLORS[p["cat"]], 0.5)
        bar = np.zeros((34, frame.shape[1], 3), np.uint8)
        xo = 8
        for cat, text in (("needs_help_pass", "+10% reached"), ("needs_help_fail", "under +10%"),
                          ("visible_ok", "already visible, ok"), ("visible_worse", "already visible, worse")):
            cv2.putText(bar, text, (xo, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[cat], 2, cv2.LINE_AA)
            xo += 26 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
        frame = np.vstack([bar, frame])
        cv2.imwrite(str(out / "frames" / (Path(name).stem + ".jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        for k, p in items:
            tiles[p["cat"]].append((p["gain"], tile_for(gray, k, p)))

    for cat, ts in tiles.items():
        ts.sort(key=lambda t: t[0])  # worst gain first
        path = out / f"{cat}.jpg"
        if ts:
            cv2.imwrite(str(path), grid([t for _, t in ts]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        elif path.exists():
            path.unlink()

    n = len(people)
    print(f"{n} people in {len(by_image)} images (visible = pre score >= {a.visible_score:.0f})")
    for cat in COLORS:
        print(f"  {cat:16s} {len(tiles[cat]):4d}")
    print(f"-> {out}/people.csv, {out}/frames/*.jpg, {out}/<category>.jpg")


if __name__ == "__main__":
    main()
