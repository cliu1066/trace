"""Find people in the prepared gray frames and write images/boxes.csv, with automatic checks.

Detection runs on the gray frames (replicated to 3 channels), the same input the deployed
system will see. Each detection goes through these checks:

  1. Two-model consensus: a box is trusted only if both detectors (default yolo11n and yolo11s)
     find it (IoU >= --match-iou) and both are confident (conf >= --conf).
     Found by one model only, or low confidence -> FLAGGED (not scored).
  2. Geometry: box height >= --min-h px (and <= --max-h if set), not touching the frame edge, and enough of the
     CSNR background ring inside the frame -> otherwise DROPPED.
  3. Crowds. The modified CSNR compares the box with a background ring around it
     (gap = max(4, 0.1 * short side), ring = 0.75 * long side; see src/regions.cpp).
     Every other detected person (any status, any confidence) is masked out of that ring, each
     grown by its own gap, exactly as makeRegions does in C++. A target is DROPPED when
       - less than --min-ring-free of its in-frame ring is left after masking ("ring_covered"), or
       - other people cover more than --max-occlusion of its own box ("occluded").

Outputs:
  images/boxes.csv          filename,x,y,w,h,target. target=1: a person to score.
                            target=0: another person, only masked out of the targets' rings.
                            (read by latency / benchmark / metric_agreement via targets.hpp)
  images/boxes_review.csv   every detection with confidences, status, reason and coverage
  images/review/*.jpg       contact sheets: green = scored (cyan = its ring, with masked-out
                            people shaded), yellow = flagged, red = dropped, labelled with the reason

Usage:
  python3 scripts/detect_people.py [--images images/people_gray] [--models models/yolo11n.pt models/yolo11s.pt]

Needs: pip install ultralytics opencv-python numpy   (models download on first use)
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
GREEN, YELLOW, RED, CYAN = (0, 200, 0), (0, 220, 255), (0, 0, 230), (200, 200, 0)


# ---- geometry (mirrors src/regions.cpp) --------------------------------------------------- #
def box_gap(w, h):
    return max(4, round(0.1 * min(w, h)))


def expand(r, by):
    x, y, w, h = r
    return (x - by, y - by, w + 2 * by, h + 2 * by)


def ring_rects(x, y, w, h):
    gap = box_gap(w, h)
    ring = round(0.75 * max(w, h))
    return expand((x, y, w, h), gap), expand((x, y, w, h), gap + ring)


def clip(r, W, H):
    x0, y0 = max(0, r[0]), max(0, r[1])
    x1, y1 = min(W, r[0] + r[2]), min(H, r[1] + r[3])
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def inter(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def iou(a, b):
    i = inter(a, b)
    u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u > 0 else 0.0


def paint(mask, origin, r, value):
    """Set rectangle r (frame coords) inside mask (whose top-left is `origin`) to value."""
    x0, y0 = r[0] - origin[0], r[1] - origin[1]
    x1, y1 = x0 + r[2], y0 + r[3]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(mask.shape[1], x1), min(mask.shape[0], y1)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = value


def coverage(box, others, W, H):
    """(ring_in_frame, ring_free, occlusion) for `box` given the other people's boxes.

    ring_in_frame: in-frame ring area / full ring area
    ring_free    : ring area left after masking others (each grown by its gap) / in-frame ring area
    occlusion    : fraction of the box covered by other boxes
    """
    inner, outer = ring_rects(*box)
    full = outer[2] * outer[3] - inner[2] * inner[3]
    o = clip(outer, W, H)
    ring = np.zeros((o[3], o[2]), np.uint8)
    paint(ring, o, o, 1)
    paint(ring, o, inner, 0)
    in_frame = int(ring.sum())
    for b in others:
        paint(ring, o, expand(b, box_gap(b[2], b[3])), 0)
    free = int(ring.sum())

    bx = clip(box, W, H)
    tm = np.ones((max(1, bx[3]), max(1, bx[2])), np.uint8)
    for b in others:
        paint(tm, bx, b, 0)
    occl = 1.0 - tm.mean()
    return in_frame / full, (free / in_frame if in_frame else 0.0), occl


# ---- detection ------------------------------------------------------------------------------ #
def detect(model, img3, imgsz, conf_floor):
    r = model.predict(img3, classes=[0], conf=conf_floor, imgsz=imgsz, verbose=False)[0]
    out = []
    for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        x, y = int(round(x0)), int(round(y0))
        out.append(((x, y, int(round(x1)) - x, int(round(y1)) - y), float(c)))
    return out


def match(dets_a, dets_b, thr):
    """Greedy IoU matching. Returns list of (box, conf_a, conf_b), conf = 0 when unmatched."""
    pairs = sorted(((iou(a[0], b[0]), i, j) for i, a in enumerate(dets_a) for j, b in enumerate(dets_b)),
                   reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr or i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        ba, bb = dets_a[i][0], dets_b[j][0]
        # average the two boxes: steadier than either one alone
        box = tuple(int(round((p + q) / 2)) for p, q in zip(ba, bb))
        out.append((box, dets_a[i][1], dets_b[j][1]))
    out += [(d[0], d[1], 0.0) for i, d in enumerate(dets_a) if i not in used_a]
    out += [(d[0], 0.0, d[1]) for j, d in enumerate(dets_b) if j not in used_b]
    return out


def check(cands, W, H, a):
    """Assign status/reason and coverage numbers to each candidate (dict with box, ca, cb)."""
    for c in cands:
        x, y, w, h = c["box"]
        others = [o["box"] for o in cands if o is not c]
        c["ring_in_frame"], c["ring_free"], c["occlusion"] = coverage(c["box"], others, W, H)

        if min(c["ca"], c["cb"]) == 0.0:
            c["status"], c["reason"] = "flagged", "one_model"
        elif min(c["ca"], c["cb"]) < a.conf:
            c["status"], c["reason"] = "flagged", "low_conf"
        else:
            c["status"], c["reason"] = "kept", ""
        if c["status"] != "kept":
            continue
        m = a.edge
        if h < a.min_h:
            c["status"], c["reason"] = "dropped", "small"
        elif a.max_h and h > a.max_h:
            c["status"], c["reason"] = "dropped", "too_close"
        elif x < m or y < m or x + w > W - m or y + h > H - m:
            c["status"], c["reason"] = "dropped", "edge"
        elif c["ring_in_frame"] < a.min_ring_in_frame:
            c["status"], c["reason"] = "dropped", "ring_off_frame"
        elif c["occlusion"] > a.max_occlusion:
            c["status"], c["reason"] = "dropped", "occluded"
        elif c["ring_free"] < a.min_ring_free:
            c["status"], c["reason"] = "dropped", "ring_covered"


def draw_sheet(gray, cands, path, width):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    s = width / img.shape[1] if width and img.shape[1] > width else 1.0
    t = max(1, round(2 / max(s, 0.5)))
    H, W = gray.shape
    # Shade every person masked out of some scored target's ring.
    shade = img.copy()
    kept = [c for c in cands if c["status"] == "kept"]
    for c in cands:
        if any(c is not k and inter(expand(c["box"], box_gap(*c["box"][2:])), ring_rects(*k["box"])[1]) for k in kept):
            bx, by, bw, bh = clip(expand(c["box"], box_gap(*c["box"][2:])), W, H)
            cv2.rectangle(shade, (bx, by), (bx + bw, by + bh), (60, 60, 60), -1)
    img = cv2.addWeighted(shade, 0.35, img, 0.65, 0)
    for c in sorted(cands, key=lambda c: c["status"] == "kept"):  # kept on top
        x, y, w, h = c["box"]
        col = {"kept": GREEN, "flagged": YELLOW, "dropped": RED}[c["status"]]
        if c["status"] == "kept":
            _, outer = ring_rects(x, y, w, h)
            ox, oy, ow, oh = outer
            cv2.rectangle(img, (ox, oy), (ox + ow, oy + oh), CYAN, max(1, t // 2))
        cv2.rectangle(img, (x, y), (x + w, y + h), col, t)
        label = f"{min(c['ca'], c['cb']):.2f} {c['reason']}".strip()
        cv2.putText(img, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 / max(s, 0.3), col, t)
    if s != 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="images/people_gray")
    ap.add_argument("--out", default="images/boxes.csv")
    ap.add_argument("--review", default="images/review")
    ap.add_argument("--models", nargs=2, default=["models/yolo11n.pt", "models/yolo11s.pt"])
    ap.add_argument("--imgsz", type=int, default=1440, help="detector input size (multiple of 32); "
                    "the 640 default loses distant people")
    ap.add_argument("--conf", type=float, default=0.5, help="both models must reach this confidence")
    ap.add_argument("--conf-floor", type=float, default=0.25,
                    help="lowest confidence reported at all (everything reported is masked for other targets)")
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--min-h", type=int, default=40, help="min box height in px (CSNR needs pixels)")
    ap.add_argument("--max-h", type=int, default=0,
                    help="drop boxes taller than this many px (people close to the camera); 0 = off")
    ap.add_argument("--edge", type=int, default=2, help="drop boxes within this many px of the frame edge")
    ap.add_argument("--min-ring-in-frame", type=float, default=0.5,
                    help="min fraction of the background ring that lies inside the frame")
    ap.add_argument("--min-ring-free", type=float, default=0.5,
                    help="min fraction of the in-frame ring left after masking other people")
    ap.add_argument("--max-occlusion", type=float, default=0.3,
                    help="max fraction of the target box covered by other people's boxes")
    ap.add_argument("--sheet-width", type=int, default=1440)
    a = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("pip install ultralytics")

    src = Path(a.images)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS) if src.is_dir() else []
    if not files:
        sys.exit(f"no images in {src} (run scripts/prepare_images.py first)")
    review = Path(a.review)
    review.mkdir(parents=True, exist_ok=True)
    model_a, model_b = YOLO(a.models[0]), YOLO(a.models[1])

    rows, review_rows = [], []
    counts = {"kept": 0, "flagged": 0, "dropped": 0}
    reasons = {}
    for p in files:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"skip {p.name}: unreadable")
            continue
        H, W = gray.shape
        img3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        da = detect(model_a, img3, a.imgsz, a.conf_floor)
        db = detect(model_b, img3, a.imgsz, a.conf_floor)
        cands = [{"box": b, "ca": ca, "cb": cb} for b, ca, cb in match(da, db, a.match_iou)]
        check(cands, W, H, a)
        for c in cands:
            counts[c["status"]] += 1
            if c["reason"]:
                reasons[c["reason"]] = reasons.get(c["reason"], 0) + 1
            x, y, w, h = c["box"]
            review_rows.append([p.name, x, y, w, h, f"{c['ca']:.3f}", f"{c['cb']:.3f}", c["status"], c["reason"],
                                f"{c['ring_free']:.3f}", f"{c['occlusion']:.3f}", f"{c['ring_in_frame']:.3f}"])
            rows.append([p.name, x, y, w, h, 1 if c["status"] == "kept" else 0])
        draw_sheet(gray, cands, review / (p.stem + ".jpg"), a.sheet_width)

    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x", "y", "w", "h", "target"])
        wr.writerows(rows)
    review_csv = Path(a.out).with_name(Path(a.out).stem + "_review.csv")
    with open(review_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x", "y", "w", "h", f"conf_{Path(a.models[0]).stem}", f"conf_{Path(a.models[1]).stem}",
                     "status", "reason", "ring_free", "occlusion", "ring_in_frame"])
        wr.writerows(review_rows)

    total = sum(counts.values())
    scored = [r for r in rows if r[5] == 1]
    print(f"{len(files)} images, {total} detections")
    for k in ("kept", "flagged", "dropped"):
        print(f"  {k:8s} {counts[k]:5d}" + (f"  ({100 * counts[k] / total:.0f}%)" if total else ""))
    for r, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"    {r:15s} {n}")
    print(f"{len(scored)} people to score in {len({r[0] for r in scored})} images, "
          f"{total - len(scored)} more masked only -> {a.out}")
    print(f"all detections -> {review_csv}; contact sheets -> {review}/")
    if total and counts["flagged"] / total > 0.3:
        print("note: >30% flagged (mostly small or distant people); they are still masked out of other rings")


if __name__ == "__main__":
    main()
