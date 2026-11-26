"""Turn phone photos (JPEG / HEIC / PNG) into camera-like frames for the C++ pipeline.

Each photo is:
  1. rotated upright from its EXIF orientation,
  2. converted to 8-bit grayscale (the Blackfly S BFS-U3-16S2M is a mono camera),
  3. resized to camera scale (see --mode),
  4. written as PNG.

So `latency` / `benchmark` see what the camera would give them, with no EXIF or HEIC
handling on the C++ side.

--mode fit  (default) long side = camera long side (1440), aspect kept, never upscaled.
            A 4:3 landscape photo becomes exactly 1440x1080; a portrait photo becomes
            1080x1440 (same pixel count, so CLAHE costs the same). Nothing is cut off.
--mode crop scale to cover 1440x1080 and center-crop. Matches the camera frame exactly, but
            a portrait photo keeps only the middle ~56% of its height (heads and feet lost).

Usage:
  python3 scripts/prepare_images.py [--src images/people] [--dst images/people_gray]
                                    [--size 1440x1080] [--mode fit|crop]

Needs: pillow, and pillow-heif for .heic/.heif files (pip install pillow pillow-heif).
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def register_heif():
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        return False
    register_heif_opener()
    return True


def to_frame(img, w, h, mode):
    img = img.convert("L")
    img.info.pop("icc_profile", None)  # an RGB colour profile is invalid in a gray PNG (libpng warns)
    if mode == "crop":
        return ImageOps.fit(img, (w, h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    long_side = max(w, h)
    s = min(1.0, long_side / max(img.size))
    size = (max(1, round(img.width * s)), max(1, round(img.height * s)))
    return img.resize(size, Image.Resampling.LANCZOS) if s < 1.0 else img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="images/people")
    ap.add_argument("--dst", default="images/people_gray")
    ap.add_argument("--size", default="1440x1080", help="camera frame size WxH")
    ap.add_argument("--mode", choices=["fit", "crop"], default="fit")
    a = ap.parse_args()

    w, h = (int(v) for v in a.size.lower().split("x"))
    src, dst = Path(a.src), Path(a.dst)
    if not src.is_dir():
        sys.exit(f"missing folder: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    have_heif = register_heif()

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    done = skipped = portrait = 0
    names = {}
    for p in files:
        if p.suffix.lower() in {".heic", ".heif"} and not have_heif:
            print(f"skip {p.name}: install pillow-heif to read HEIC")
            skipped += 1
            continue
        out = dst / (p.stem + ".png")
        if out.name in names:  # IMG_1.jpg and IMG_1.heic -> keep both
            out = dst / f"{p.stem}_{p.suffix.lower().lstrip('.')}.png"
        names[out.name] = p.name
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                portrait += im.height > im.width
                to_frame(im, w, h, a.mode).save(out)
        except Exception as e:  # corrupt file, unsupported codec...
            print(f"skip {p.name}: {e}")
            skipped += 1
            continue
        done += 1
    print(f"{done} frames written to {dst} (mode {a.mode}, gray; {portrait} portrait), {skipped} skipped")
    if a.mode == "crop" and portrait:
        print("note: portrait photos were center-cropped to landscape; use --mode fit to keep the whole photo")


if __name__ == "__main__":
    main()
