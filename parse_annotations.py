import csv
from pathlib import Path

PROJECT_DIR = Path.cwd()
IMAGE_DIR = PROJECT_DIR / "images" / "people"
ANNOT_DIR = PROJECT_DIR / "images" / "people_annotated"
OUT_CSV = PROJECT_DIR / "images" / "boxes.csv"

CLASS_NAME = "People"
MIN_H = 40
MAX_H = 200
EDGE_MARGIN = 0
ONE_PER_IMAGE = False
SKIP_CROWDED = True
CROWD_DIST = 60

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size  # (w, h)
    except ImportError:
        import cv2
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return (im.shape[1], im.shape[0]) if im is not None else None
 
 
def parse_annotation(path):
    """Return list of (x, y, w, h) for CLASS_NAME in one annotation file."""
    boxes = []
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        if len(parts) < 5 or parts[0].lower() != CLASS_NAME.lower():
            continue
        try:
            x, y, w, h = (int(float(v)) for v in parts[1:5])
        except ValueError:
            continue
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes
 
 
def find_image(ann_path, images_by_lower):
    """Annotation 'foo.jpg.txt' -> image 'foo.jpg' (case-insensitive lookup)."""
    return images_by_lower.get(ann_path.name[:-4].lower())  # strip '.txt'
 
 
def near(a, b, d):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (bx > ax + aw + d or bx + bw < ax - d or
                by > ay + ah + d or by + bh < ay - d)
 
 
def main():
    if not IMAGE_DIR.is_dir() or not ANNOT_DIR.is_dir():
        raise SystemExit(f"Missing folder: {IMAGE_DIR} or {ANNOT_DIR}")
 
    images_by_lower = {p.name.lower(): p for p in IMAGE_DIR.iterdir()
                       if p.suffix.lower() in IMG_EXTS}
    rows, stats = [], dict(files=0, no_image=0, no_person=0,
                           size=0, edge=0, crowd=0, kept=0)
 
    for ann in sorted(ANNOT_DIR.glob("*.txt")):
        stats["files"] += 1
        img = find_image(ann, images_by_lower)
        if img is None:
            stats["no_image"] += 1
            continue
        boxes = parse_annotation(ann)
        if not boxes:
            stats["no_person"] += 1
            continue
        size = image_size(img)
        if size is None:
            stats["no_image"] += 1
            continue
        W, H = size
 
        kept = []
        for b in boxes:
            x, y, w, h = b
            if not (MIN_H <= h <= MAX_H):
                stats["size"] += 1
                continue
            if (x < EDGE_MARGIN or y < EDGE_MARGIN or
                    x + w > W - EDGE_MARGIN or y + h > H - EDGE_MARGIN):
                stats["edge"] += 1
                continue
            if SKIP_CROWDED and any(near(b, o, CROWD_DIST) for o in boxes if o is not b):
                stats["crowd"] += 1
                continue
            kept.append(b)
 
        if ONE_PER_IMAGE and kept:
            kept = [max(kept, key=lambda b: b[2] * b[3])]
        for x, y, w, h in kept:
            rows.append((img.name, x, y, w, h))
            stats["kept"] += 1
 
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x", "y", "w", "h"])
        wr.writerows(rows)
 
    print(f"Annotation files read : {stats['files']}")
    print(f"  no matching image   : {stats['no_image']}")
    print(f"  no '{CLASS_NAME}' box   : {stats['no_person']}")
    print(f"Boxes dropped (size)  : {stats['size']}")
    print(f"Boxes dropped (edge)  : {stats['edge']}")
    print(f"Boxes dropped (crowd) : {stats['crowd']}")
    print(f"Boxes written         : {stats['kept']} "
          f"({len({r[0] for r in rows})} images) -> {OUT_CSV}")
 
 
if __name__ == "__main__":
    main()