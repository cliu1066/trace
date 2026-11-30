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
  region_examples/<outcome>_<small|large>.jpg
                                      one small and one large target per outcome, each in its own
                                      file, with the box, gap, ring and masked-out people drawn
                                      and their pixel counts (see pick_examples)
  people.csv                          one row per person, with the path of their JPG

Each person's JPG has the whole image before and after with the target boxed, the visibility
scores, the image size, the target's size in pixels and as a percentage of the image, and a
close-up of the target and its background underneath. frames/ lists the same sizes above the image.

The pixel counts in people.csv are at the resolution of the gray image, before the
fast metric shrinks its window. The areas do not overlap:
  image_px         the gray image, without the padding that `latency --frame` adds
  target_px        the target's box
  gap_px           the ignored strip around the box
  ring_px          the whole background ring = ring_counted_px + ring_masked_px
  ring_masked_px   ring pixels skipped because of other detected people (box + margin)
  ring_counted_px  ring pixels that are scored as background
  ring_padding_px  the part of ring_px in the mirrored padding, so not in the real image (usually 0)
Other people come from --boxes, which must be the file the latency run used. They are YOLO
detections, so the same person can be detected more than once.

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
import math
from collections import Counter, OrderedDict
from pathlib import Path

import cv2
import numpy as np

WHITE, GREY = (255, 255, 255), (170, 170, 170)
# outcome (= folder name) -> (colour, text)
OUTCOMES = OrderedDict([
    ("fail_10pct", ((60, 60, 255), "FAIL")),
    ("pass_through", ((0, 190, 255), "PASS-THROUGH")),
    ("pass_10pct", ((60, 220, 60), "PASS")),
])
START_TEXT = {"needs help": "Needs Help (Initial Visibility < {:g}%)",
              "already visible": "Already Visible (Initial Visibility >= {:g}%)"}
# Region labels -> colour in the example drawings
BOX, GAP, RING, MASKED = 1, 2, 3, 4
REGION_COLORS = {BOX: (80, 230, 80), GAP: (0, 220, 255), RING: (255, 170, 60), MASKED: (70, 70, 255)}
PX_COLUMNS = ["image_px", "target_px", "gap_px", "ring_px", "ring_counted_px", "ring_masked_px", "ring_padding_px"]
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


def scored_frame(gray, frame):
    """The frame `latency` works on: the image plus its --frame padding (loadScenes in latency.cpp)."""
    if not frame:
        return gray
    H, W = gray.shape
    short, long_ = min(frame), max(frame)
    fw, fh = (short, long_) if H > W else (long_, short)
    if W > fw or H > fh:
        raise SystemExit(f"image {W}x{H} does not fit --frame: use the --frame of the latency run")
    return cv2.copyMakeBorder(gray, 0, fh - H, 0, fw - W, cv2.BORDER_REFLECT_101)


def enhance(gray, p, frame):
    """The "after" image: CLAHE on the scored frame, cut back to the image."""
    if p["bypass"]:
        return gray
    H, W = gray.shape
    return cv2.createCLAHE(clipLimit=p["clip"],
                           tileGridSize=(p["tile"], p["tile"])).apply(scored_frame(gray, frame))[:H, :W]


# ---- geometry (must match src/regions.cpp) ----------------------------------------------------- #
def lround(v):
    """C++ lround for positive values: halves round up (Python's round(4.5) is 4)."""
    return math.floor(v + 0.5)


def box_gap(w, h):
    return max(4, lround(0.1 * min(w, h)))


def ring_width(w, h):
    return lround(0.75 * max(w, h))


def grow(box, by, W, H):
    """box grown by `by` px on every side, clipped to W x H."""
    x, y, w, h = box
    x0, y0 = max(0, x - by), max(0, y - by)
    return x0, y0, max(0, min(W, x + w + by) - x0), max(0, min(H, y + h + by) - y0)


def window(x, y, w, h, W, H):
    """Box + gap + background ring, clipped (the area the metric compares)."""
    return grow((x, y, w, h), box_gap(w, h) + ring_width(w, h), W, H)


def regions(box, others, gray, frame):
    """Which pixels of the scored frame are box, gap, ring and masked-out ring (see makeRegions).

    Returns the window (x, y, w, h), a label map of that window, the pixel counts, and the other
    people's boxes that remove part of the ring.
    """
    H, W = gray.shape
    FH, FW = scored_frame(gray, frame).shape
    win = window(*box, FW, FH)
    labels = np.full((win[3], win[2]), RING, np.uint8)

    def part(r):
        x, y, w, h = r
        x0, y0 = max(0, x - win[0]), max(0, y - win[1])
        return slice(y0, max(y0, y + h - win[1])), slice(x0, max(x0, x + w - win[0]))

    inner = part(grow(box, box_gap(*box[2:]), FW, FH))
    labels[inner] = GAP
    labels[part(box)] = BOX
    masking = []
    for o in others:
        area = labels[part(grow(o, box_gap(*o[2:]), FW, FH))]  # a view: writes go to `labels`
        if np.isin(area, (RING, MASKED)).any():
            masking.append(o)
            area[area == RING] = MASKED

    n = {k: int((labels == k).sum()) for k in (BOX, GAP, RING, MASKED)}
    real = labels[:max(0, H - win[1]), :max(0, W - win[0])]
    ring_real = int(np.isin(real, (RING, MASKED)).sum())
    px = {"image_px": W * H, "target_px": n[BOX], "gap_px": n[GAP], "ring_px": n[RING] + n[MASKED],
          "ring_counted_px": n[RING], "ring_masked_px": n[MASKED],
          "ring_padding_px": n[RING] + n[MASKED] - ring_real}
    return win, labels, px, masking


def load_others(boxes_csv, people):
    """For each scored person, the other detections in the same image (as readTargets does)."""
    by_file = {}
    targets = set()
    with open(boxes_csv) as f:
        for r in csv.DictReader(f):
            box = tuple(int(r[k]) for k in "xywh")
            by_file.setdefault(r["filename"], []).append(box)
            if (r.get("target") or "1") != "0":
                targets.add((r["filename"], *box))
    if set(people) != targets:
        raise SystemExit(f"the results and {boxes_csv} list different people ({len(set(people) - targets)} only in the "
                         f"results, {len(targets - set(people))} only in the boxes): rerun latency --csv")
    others = {}
    for key in people:
        rest = list(by_file[key[0]])
        rest.remove(key[1:])  # only the first match: a duplicate of the target stays, as in C++
        others[key] = rest
    return others


# ---- drawing --------------------------------------------------------------------------------- #
def tab_layout(text, scale):
    """Split text at its tabs: [(x offset, part), ...] and the total width.

    OpenCV cannot draw a tab (it prints "?"), so each part starts at the next tab stop.
    """
    stop, min_gap = 100 * scale, 30 * scale
    parts, x, end = [], 0, 0
    for i, part in enumerate(text.split("\t")):
        if i:
            x = lround(math.ceil((end + min_gap) / stop) * stop)
        parts.append((x, part))
        end = x + cv2.getTextSize(part, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
    return parts, end


def put(img, text, org, color, scale=0.7, max_width=None):
    """Draw one line of text, shrunk to fit max_width. Use \\t between separate pieces of information."""
    parts, width = tab_layout(text, scale)
    while max_width and width > max_width and scale > 0.2:
        scale *= 0.97
        parts, width = tab_layout(text, scale)
    for x, part in parts:
        at = (org[0] + x, org[1])
        cv2.putText(img, part, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, part, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def target_text(px):
    """Target size and its share of the image, e.g. "Target 2,976 px (0.19%)"."""
    return f"Target {px['target_px']:,} px ({100 * px['target_px'] / px['image_px']:.2f}%)"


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


def person_image(gray, after, key, p, n, total, visible):
    name, *box = key
    H, W = gray.shape
    color, text = OUTCOMES[p["outcome"]]

    s = PANEL / max(W, H)
    full = (round(W * s), round(H * s))
    win = window(*box, W, H)
    zs = min(full[0] / win[2], 0.6 * PANEL / win[3])
    zoom = (max(1, round(win[2] * zs)), max(1, round(win[3] * zs)))

    header, label = 146, 40
    width = 2 * full[0] + 3 * MARGIN
    y_full = header + label
    y_zoom = y_full + full[1] + label
    canvas = np.full((y_zoom + zoom[1] + MARGIN, width, 3), 30, np.uint8)

    room = width - 2 * MARGIN
    put(canvas, f"{name}\tPerson {n} of {total}", (MARGIN, 30), WHITE, 0.8, room)
    change = f"Visibility Score {p['pre']:.1f} -> {p['post']:.1f} ({100 * p['gain']:+.1f}%)"
    put(canvas, f"{text}\t{change}", (MARGIN, 64), color, 0.8, room)
    setting = "No CLAHE setting beat the original" if p["bypass"] else f"CLAHE clip {p['clip']:.2f}\t{p['tile']}x{p['tile']} tiles"
    need = "+10%" if p["start"] == "needs help" else "Not Made Worse"
    put(canvas, f"{setting}\t{START_TEXT[p['start']].format(visible)}\tRequirement ({need}): {'MET' if p['met'] else 'NOT MET'}",
        (MARGIN, 98), GREY, 0.7, room)
    put(canvas, f"Image {W}x{H}\t{target_text(p['px'])}", (MARGIN, 132), GREY, 0.7, room)

    for i, (img, title, score) in enumerate([(gray, "BEFORE", p["pre"]), (after, "AFTER", p["post"])]):
        x0 = MARGIN + i * (full[0] + MARGIN)
        same = " (Original)" if i == 1 and p["bypass"] else ""
        put(canvas, f"{title}: {score:.1f}{same}", (x0, y_full - 12), WHITE, 0.8, full[0])
        canvas[y_full:y_full + full[1], x0:x0 + full[0]] = view(img, (0, 0, W, H), box, full, color)
        put(canvas, f"{title}: Background", (x0, y_zoom - 12), GREY, 0.7, full[0])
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
    # Above the image: what the colours mean, the image size, then one line per person.
    H, W = gray.shape
    bar = np.full((34 + 30 * (len(items) + 1), W, 3), 30, np.uint8)
    room = W // len(OUTCOMES)
    for i, (color, text) in enumerate(OUTCOMES.values()):
        put(bar, text, (8 + i * room, 23), color, 0.6, room - 16)
    put(bar, f"Image {W}x{H}", (8, 53), WHITE, 0.6, W - 16)
    for n, (_, p) in enumerate(items, 1):
        put(bar, f"Person {n}\t{target_text(p['px'])}", (8, 53 + 30 * n), OUTCOMES[p["outcome"]][0], 0.6, W - 16)
    return np.vstack([bar, img])


def pick_examples(people):
    """One small and one large target per outcome: {(outcome, size): key}.

    Small and large come from the smallest and largest third of that outcome's targets (by
    target_px). Within that third, prefer (in order) a ring with no mirrored padding, some ring
    masked out (at least 2%), a ring that is not cut off by the edge of the image, and an image
    not used by another example. Then take the smallest or the largest target.
    """
    picks = OrderedDict()
    for outcome in OUTCOMES:
        mine = sorted((k for k, p in people.items() if p["outcome"] == outcome),
                      key=lambda k: (people[k]["px"]["target_px"], k))
        if len(mine) < 2:
            continue
        third = max(1, len(mine) // 3)
        for size, group, sign in (("small", mine[:third], 1), ("large", mine[-third:], -1)):
            def rank(k):
                px = people[k]["px"]
                return (px["ring_padding_px"] > 0, px["ring_masked_px"] < 0.02 * px["ring_px"],
                        people[k]["ring_cut"], k[0] in used, sign * px["target_px"], k)
            used = {key[0] for key in picks.values()}
            picks[outcome, size] = min(group, key=rank)
    return picks


def anchor(mask):
    """A point well inside a region (as far right as possible) for its label line to start at."""
    d = cv2.distanceTransform(cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2,
                              5)[1:-1, 1:-1]
    ys, xs = np.nonzero(d >= 0.4 * d.max())
    i = int(np.argmax(xs))
    return int(xs[i]), int(ys[i])


def region_image(gray, key, p, n, size, others, frame):
    """One target: where it is in the image, and its box, gap, ring and masked-out people."""
    name, *box = key
    box = tuple(box)
    src = scored_frame(gray, frame)
    H, W = gray.shape
    FH, FW = src.shape
    win, labels, px, masking = regions(box, others, gray, frame)
    color, text = OUTCOMES[p["outcome"]]

    # Drawing area: the window plus a little of its surroundings, so the ring's edge is visible.
    area = grow(win, max(6, lround(0.05 * max(win[2:]))), FW, FH)
    s = PANEL / max(area[2:])
    dw, dh = lround(area[2] * s), lround(area[3] * s)
    img = cv2.resize(src[area[1]:area[1] + area[3], area[0]:area[0] + area[2]], (dw, dh),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    lab = np.zeros((area[3], area[2]), np.uint8)
    oy, ox = win[1] - area[1], win[0] - area[0]
    lab[oy:oy + win[3], ox:ox + win[2]] = labels
    lab = cv2.resize(lab, (dw, dh), interpolation=cv2.INTER_NEAREST)

    for k, alpha in ((GAP, 0.5), (RING, 0.28), (MASKED, 0.5)):
        m = lab == k
        img[m] = (img[m] * (1 - alpha) + np.array(REGION_COLORS[k]) * alpha).astype(np.uint8)
    yy, xx = np.mgrid[0:dh, 0:dw]
    img[(lab == MASKED) & ((xx + yy) % 16 < 3)] = REGION_COLORS[MASKED]  # hatching

    def outline(r, c, thick):
        x, y, w, h = r
        cv2.rectangle(img, (lround((x - area[0]) * s), lround((y - area[1]) * s)),
                      (lround((x + w - area[0]) * s), lround((y + h - area[1]) * s)), c, thick)

    outline(win, REGION_COLORS[RING], 2)
    for o in masking:
        outline(o, WHITE, 2)
    outline(box, REGION_COLORS[BOX], 3)

    # Whole image on the left, with the target and its ring.
    ls = 0.7 * PANEL / max(W, H)
    loc = view(gray, (0, 0, W, H), box, (lround(W * ls), lround(H * ls)), REGION_COLORS[BOX])
    cv2.rectangle(loc, (lround(win[0] * ls), lround(win[1] * ls)),
                  (lround((win[0] + win[2]) * ls), lround((win[1] + win[3]) * ls)), REGION_COLORS[RING], 2)

    header, label, side = 44, 40, 520
    top = header + label
    x_img = 2 * MARGIN + loc.shape[1]
    x_text = x_img + dw + 60
    height = top + max(dh, loc.shape[0], 720) + MARGIN
    canvas = np.full((height, x_text + side, 3), 30, np.uint8)
    room = canvas.shape[1] - 2 * MARGIN
    put(canvas, f"{text}\tVisibility Score {p['pre']:.1f} -> {p['post']:.1f} ({100 * p['gain']:+.1f}%)", (MARGIN, 30),
        color, 0.8, room)
    put(canvas, f"Image: {W} x {H} = {px['image_px']:,} px", (MARGIN, top - 12), WHITE, 0.7, loc.shape[1])
    canvas[top:top + loc.shape[0], MARGIN:MARGIN + loc.shape[1]] = loc
    put(canvas, "Box\tGap\tRing\tMasked-Out", (x_img, top - 12), WHITE, 0.7, dw)
    canvas[top:top + dh, x_img:x_img + dw] = img

    gap_w, ring_w = box_gap(*box[2:]), ring_width(*box[2:])
    notes = [(BOX, ["BOX (Target)", f"{px['target_px']:,} px", f"{box[2]} x {box[3]} px"]),
             (GAP, ["GAP (Ignored)", f"{px['gap_px']:,} px", f"{gap_w} px wide"]),
             (RING, ["RING (Background)", f"{px['ring_px']:,} px in total", f"{px['ring_counted_px']:,} px counted",
                     f"{ring_w} px wide"])]
    if px["ring_masked_px"]:
        found = f"{len(masking)} other detections" if len(masking) > 1 else "1 other detection"
        notes.append((MASKED, ["MASKED OUT", f"{px['ring_masked_px']:,} px of the ring", found]))
    placed = sorted(((anchor(lab == k), k, lines) for k, lines in notes), key=lambda t: t[0][1])
    slot = (height - top - MARGIN) // len(placed)
    for i, ((ax, ay), k, lines) in enumerate(placed):
        y = top + i * slot + 34
        c = REGION_COLORS[k]
        cv2.line(canvas, (x_img + ax, top + ay), (x_text - 10, y - 8), c, 2, cv2.LINE_AA)
        for j, line in enumerate(lines):
            put(canvas, line, (x_text, y + 34 * j), c if j == 0 else WHITE, 0.8, side - MARGIN)
    return canvas


def save(path, img):
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise SystemExit(f"cannot write {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/latency_people_fast.csv", help="per-frame CSV from latency --csv")
    ap.add_argument("--images", default="images/people_gray")
    ap.add_argument("--boxes", default="images/boxes.csv", help="the --boxes of the latency run")
    ap.add_argument("--out", default="results/visibility_report")
    ap.add_argument("--frame", default="1440x1080", help="the --frame of the latency run, or 'none' if it had none")
    ap.add_argument("--visible-score", type=float, default=50.0)
    ap.add_argument("--no-harm", type=float, default=0.95)
    a = ap.parse_args()
    frame = None if a.frame.lower() == "none" else tuple(int(v) for v in a.frame.lower().split("x"))

    people = load_people(a.csv)
    others = load_others(a.boxes, people)
    by_image = OrderedDict()
    for k, p in people.items():
        classify(p, a.visible_score, a.no_harm)
        by_image.setdefault(k[0], []).append((k, p))

    missing = [n for n in by_image if not (Path(a.images) / n).is_file()]
    if missing:  # checked before anything is deleted
        raise SystemExit(f"{len(missing)} image(s) not found in {a.images}, e.g. {missing[0]}")

    # People change folders between runs: remove this script's old JPGs first.
    out = Path(a.out)
    for folder in [*OUTCOMES, "frames", "region_examples"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
        for old in (out / folder).glob("*.jpg"):
            old.unlink()

    rows = []
    numbers = {}
    for name, items in by_image.items():
        gray = cv2.imread(str(Path(a.images) / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"cannot read {name}")
        stem = Path(name).stem
        for n, (key, p) in enumerate(items, 1):
            rel = f"{p['outcome']}/{stem}_person{n}.jpg"
            win, _, p["px"], _ = regions(key[1:], others[key], gray, frame)
            reach = box_gap(*key[3:]) + ring_width(*key[3:])
            p["ring_cut"] = win[2:] != (key[3] + 2 * reach, key[4] + 2 * reach)
            numbers[key] = n
            save(out / rel, person_image(gray, enhance(gray, p, frame), key, p, n, len(items), a.visible_score))
            rows.append([name, n, *key[1:], f"{p['pre']:.1f}", f"{p['post']:.1f}", f"{100 * p['gain']:.1f}",
                         p["clip"], p["tile"], p["outcome"], p["start"], "yes" if p["met"] else "no",
                         *(p["px"][c] for c in PX_COLUMNS), rel])
        save(out / "frames" / f"{stem}.jpg", overview(gray, items))

    rows.sort(key=lambda r: (list(OUTCOMES).index(r[11]), float(r[8])))
    with open(out / "people.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "person", "x", "y", "w", "h", "before", "after", "gain_pct", "clip", "tile", "outcome",
                     "start", "requirement_met", *PX_COLUMNS, "file"])
        wr.writerows(rows)

    examples = pick_examples(people)
    for (outcome, size), key in examples.items():
        gray = cv2.imread(str(Path(a.images) / key[0]), cv2.IMREAD_GRAYSCALE)
        save(out / "region_examples" / f"{outcome}_{size}.jpg",
             region_image(gray, key, people[key], numbers[key], size, others[key], frame))

    print(f"{len(people)} people in {len(by_image)} images; one JPG per person in {out}/")
    print(f"  {'folder':14s} {'people':>6s} {'images':>6s} {'needs help':>11s} {'already visible':>16s}")
    for o in OUTCOMES:
        mine = [(k, p) for k, p in people.items() if p["outcome"] == o]
        start = Counter(p["start"] for _, p in mine)
        print(f"  {o:14s} {len(mine):6d} {len({k[0] for k, _ in mine}):6d} {start['needs help']:11d} "
              f"{start['already visible']:16d}")
    print("  region_examples/:")
    for (outcome, size), key in examples.items():
        px = people[key]["px"]
        print(f"    {outcome}_{size}.jpg  {key[0]} person {numbers[key]}: box {px['target_px']:,}, gap {px['gap_px']:,}, "
              f"ring {px['ring_px']:,} px ({px['ring_masked_px']:,} masked out)")


if __name__ == "__main__":
    main()
