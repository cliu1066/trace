"""Show every scored person before and after enhancement, one JPG per person, sorted by outcome.

Reads the per-frame CSV written by `latency --csv` (one scene = one scored person) and the gray
frames. Every JPG shows ONE original image and ONE target; images are never combined into a
montage. A photo with several scored people gets one JPG per person, because the controller
finds a different CLAHE setting for each person, so each has a different "after" image.

Writes to --out (default results/visibility_report/):
  fail_10pct/<image>_person<N>.jpg    enhanced, but the score rose by less than 10% (or fell)
  pass_through/<image>_person<N>.jpg  not enhanced: no CLAHE setting beat the original frame, so
                                      the original is shown and before = after
  pass_10pct/<image>_person<N>.jpg    enhanced, and the score rose by at least 10%
  frames/<image>.jpg                  the original image with all of its scored people outlined
                                      and numbered (N is the number in the file names)
  people.csv                          one row per person, with the path of their JPG

Each person's JPG has the whole image before and after with the target boxed, the visibility
scores, and a close-up of the target and its background underneath.

The folders only depend on what happened to the score. Whether the requirement is met also
depends on the starting score (same rule as `latency --visible-score/--no-harm`), and is written
on each JPG and in people.csv:
  needs help       before <  visible score (50): must gain at least 10%
  already visible  before >= visible score:      must not fall below no-harm (0.95) x before

"After" is recomputed with OpenCV CLAHE at the person's final setting. It must run on the same
pixels as in `latency`, so --frame has to match the latency run (padding moves the CLAHE tiles).

Usage:
  ./build/latency --metric fast --frame 1440x1080 --csv results/latency_people_fast.csv
  python3 scripts/visibility_report.py --csv results/latency_people_fast.csv
"""
import argparse
import csv
from collections import Counter, OrderedDict
from pathlib import Path

import cv2
import numpy as np

WHITE, GREY = (255, 255, 255), (170, 170, 170)
# outcome (= folder name) -> (colour, text)
OUTCOMES = OrderedDict([
    ("fail_10pct", ((60, 60, 255), "FAIL: gained less than 10%")),
    ("pass_through", ((0, 190, 255), "PASS-THROUGH: not enhanced")),
    ("pass_10pct", ((60, 220, 60), "PASS: gained at least 10%")),
])
PANEL = 1000   # long side of each full-image panel, px
MARGIN = 12


def load_people(csv_path):
    """(image, x, y, w, h) -> result, in run order. Uses the `best` row (best setting found)."""
    people = OrderedDict()
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        missing = {"scene", "x", "frame", "pre_score", "post_score", "clip", "tile", "bypass"} - set(
            reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{csv_path} has no {sorted(missing)} column(s): rerun latency --csv")
        for r in reader:
            if r["frame"] != "best":
                continue
            k = (r["scene"], int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))
            people[k] = {"pre": float(r["pre_score"]), "post": float(r["post_score"]), "clip": float(r["clip"]),
                         "tile": int(r["tile"]), "bypass": r["bypass"] == "1"}
    if not people:
        raise SystemExit(f"{csv_path} has no 'best' rows: rerun latency --csv")
    return people


def classify(p, visible, no_harm):
    p["gain"] = p["post"] / p["pre"] - 1 if p["pre"] > 0 else 0.0
    gained = p["post"] >= 1.10 * p["pre"]
    p["outcome"] = "pass_through" if p["bypass"] else "pass_10pct" if gained else "fail_10pct"
    if p["pre"] < visible:
        p["start"], p["met"] = "needs help", gained
    else:
        p["start"], p["met"] = "already visible", p["post"] >= no_harm * p["pre"]


def enhance(gray, p, frame):
    """The frame `latency` scored as "after": same padding (see loadScenes in latency.cpp), then CLAHE."""
    if p["bypass"]:
        return gray
    H, W = gray.shape
    src = gray
    if frame:
        short, long_ = min(frame), max(frame)
        fw, fh = (short, long_) if H > W else (long_, short)
        if W > fw or H > fh:
            raise SystemExit(f"image {W}x{H} does not fit --frame: use the --frame of the latency run")
        src = cv2.copyMakeBorder(gray, 0, fh - H, 0, fw - W, cv2.BORDER_REFLECT_101)
    return cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=(p["tile"], p["tile"])).apply(src)[:H, :W]


def window(x, y, w, h, W, H):
    """Box + gap + background ring, clipped (the area the metric compares; src/regions.cpp)."""
    g = max(4, round(0.1 * min(w, h))) + round(0.75 * max(w, h))
    x0, y0 = max(0, x - g), max(0, y - g)
    return x0, y0, min(W, x + w + g) - x0, min(H, y + h + g) - y0


# ---- drawing --------------------------------------------------------------------------------- #
def put(img, text, org, color, scale=0.7, max_width=None):
    if max_width:
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
        scale *= min(1.0, max_width / tw)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def view(gray, region, box, size, color):
    """`region` of the image scaled to size (w, h), with the box drawn after scaling (thin lines)."""
    rx, ry, rw, rh = region
    sx, sy = size[0] / rw, size[1] / rh
    img = cv2.resize(gray[ry:ry + rh, rx:rx + rw], size,
                     interpolation=cv2.INTER_AREA if sx < 1 else cv2.INTER_CUBIC)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    x, y, w, h = box
    cv2.rectangle(img, (round((x - rx) * sx), round((y - ry) * sy)),
                  (round((x + w - rx) * sx), round((y + h - ry) * sy)), color, 2)
    return img


def person_image(gray, after, key, p, n, total):
    name, *box = key
    H, W = gray.shape
    color, text = OUTCOMES[p["outcome"]]

    s = PANEL / max(W, H)
    full = (round(W * s), round(H * s))
    win = window(*box, W, H)
    zs = min(full[0] / win[2], 0.6 * PANEL / win[3])
    zoom = (max(1, round(win[2] * zs)), max(1, round(win[3] * zs)))

    header, label = 112, 40
    width = 2 * full[0] + 3 * MARGIN
    y_full = header + label
    y_zoom = y_full + full[1] + label
    canvas = np.full((y_zoom + zoom[1] + MARGIN, width, 3), 30, np.uint8)

    room = width - 2 * MARGIN
    put(canvas, f"{name}   person {n} of {total}", (MARGIN, 30), WHITE, 0.8, room)
    change = f"visibility score {p['pre']:.1f} -> {p['post']:.1f} ({100 * p['gain']:+.1f}%)"
    put(canvas, f"{text}   |   {change}", (MARGIN, 64), color, 0.8, room)
    setting = "no CLAHE setting beat the original" if p["bypass"] else f"CLAHE clip {p['clip']:.2f}, {p['tile']}x{p['tile']} tiles"
    need = "+10%" if p["start"] == "needs help" else "not made worse"
    put(canvas, f"{setting}   |   {p['start']}, requirement ({need}): {'met' if p['met'] else 'NOT met'}",
        (MARGIN, 98), GREY, 0.7, room)

    for i, (img, title, score) in enumerate([(gray, "BEFORE", p["pre"]), (after, "AFTER", p["post"])]):
        x0 = MARGIN + i * (full[0] + MARGIN)
        same = " (original shown)" if i == 1 and p["bypass"] else ""
        put(canvas, f"{title}: score {score:.1f}{same}", (x0, y_full - 12), WHITE, 0.8, full[0])
        canvas[y_full:y_full + full[1], x0:x0 + full[0]] = view(img, (0, 0, W, H), box, full, color)
        put(canvas, f"{title}: close-up", (x0, y_zoom - 12), GREY, 0.7, full[0])
        xz = x0 + (full[0] - zoom[0]) // 2
        canvas[y_zoom:y_zoom + zoom[1], xz:xz + zoom[0]] = view(img, win, box, zoom, color)
    return canvas


def overview(gray, items):
    """The original image with each scored person outlined and numbered."""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for n, (key, p) in enumerate(items, 1):
        _, x, y, w, h = key
        color = OUTCOMES[p["outcome"]][0]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        put(img, f"{n}: {p['pre']:.0f}->{p['post']:.0f}", (x, max(16, y - 6)), color, 0.5)
    bar = np.full((34, img.shape[1], 3), 30, np.uint8)
    room = img.shape[1] // len(OUTCOMES)
    for i, (color, text) in enumerate(OUTCOMES.values()):
        put(bar, text, (8 + i * room, 23), color, 0.6, room - 16)
    return np.vstack([bar, img])


def save(path, img):
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise SystemExit(f"cannot write {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/latency_people_fast.csv", help="per-frame CSV from latency --csv")
    ap.add_argument("--images", default="images/people_gray")
    ap.add_argument("--out", default="results/visibility_report")
    ap.add_argument("--frame", default="1440x1080", help="the --frame of the latency run, or 'none' if it had none")
    ap.add_argument("--visible-score", type=float, default=50.0)
    ap.add_argument("--no-harm", type=float, default=0.95)
    a = ap.parse_args()
    frame = None if a.frame.lower() == "none" else tuple(int(v) for v in a.frame.lower().split("x"))

    people = load_people(a.csv)
    by_image = OrderedDict()
    for k, p in people.items():
        classify(p, a.visible_score, a.no_harm)
        by_image.setdefault(k[0], []).append((k, p))

    missing = [n for n in by_image if not (Path(a.images) / n).is_file()]
    if missing:  # checked before anything is deleted
        raise SystemExit(f"{len(missing)} image(s) not found in {a.images}, e.g. {missing[0]}")

    # People change folders between runs: remove this script's old JPGs first.
    out = Path(a.out)
    for folder in [*OUTCOMES, "frames"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
        for old in (out / folder).glob("*.jpg"):
            old.unlink()

    rows = []
    for name, items in by_image.items():
        gray = cv2.imread(str(Path(a.images) / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"cannot read {name}")
        stem = Path(name).stem
        save(out / "frames" / f"{stem}.jpg", overview(gray, items))
        for n, (key, p) in enumerate(items, 1):
            rel = f"{p['outcome']}/{stem}_person{n}.jpg"
            save(out / rel, person_image(gray, enhance(gray, p, frame), key, p, n, len(items)))
            rows.append([name, n, *key[1:], f"{p['pre']:.1f}", f"{p['post']:.1f}", f"{100 * p['gain']:.1f}",
                         p["clip"], p["tile"], p["outcome"], p["start"], "yes" if p["met"] else "no", rel])

    rows.sort(key=lambda r: (list(OUTCOMES).index(r[11]), float(r[8])))
    with open(out / "people.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "person", "x", "y", "w", "h", "before", "after", "gain_pct", "clip", "tile", "outcome",
                     "start", "requirement_met", "file"])
        wr.writerows(rows)

    print(f"{len(people)} people in {len(by_image)} images; one JPG per person in {out}/")
    print(f"  {'folder':14s} {'people':>6s} {'images':>6s} {'needs help':>11s} {'already visible':>16s}")
    for o in OUTCOMES:
        mine = [(k, p) for k, p in people.items() if p["outcome"] == o]
        start = Counter(p["start"] for _, p in mine)
        print(f"  {o:14s} {len(mine):6d} {len({k[0] for k, _ in mine}):6d} {start['needs help']:11d} "
              f"{start['already visible']:16d}")


if __name__ == "__main__":
    main()
