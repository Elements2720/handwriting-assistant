"""Export rendered notebook pages into compact, crisp PDF files (per-sheet and optional combined)."""

import argparse
import json
import os
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PAGES_DIR = os.path.join(BASE_DIR, "output_pages")
PDF_DIR = os.path.join(BASE_DIR, "output_pdfs")
CONFIG_PATH = os.path.join(BASE_DIR, "student_config.json")


def load_student_config():
    """Load optional student_config.json; otherwise fall back to clean generic defaults."""
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        student = cfg.get("default_student", "Student Name")
        sheets = [tuple(item) for item in cfg.get("sheets", [[f"{student} - Sheet 1.pdf", 1, 1]])]
        return student, sheets
    student = "Student Name"
    sheets = [(f"{student} - Sheet 1.pdf", 1, 1)]
    return student, sheets


DEFAULT_STUDENT, SHEETS = load_student_config()

TARGET_SIZE = (1350, 1800)  # 7.5 x 10.0 in @ 180 DPI (compact spiral notebook)
DPI = 180.0
JPEG_QUALITY = 72


def load_pages(p_start, p_end):
    imgs = []
    for num in range(p_start, p_end + 1):
        path = os.path.join(PAGES_DIR, f"page_{num:02d}.jpg")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Missing rendered page: {path}. Run your sheet builder script first."
            )
        im = Image.open(path).convert("RGB")
        if im.size != TARGET_SIZE:
            im = im.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
        imgs.append(im)
    return imgs


def save_pdf(imgs, out_path):
    imgs[0].save(
        out_path,
        "PDF",
        resolution=DPI,
        save_all=True,
        append_images=imgs[1:],
        quality=JPEG_QUALITY,
        optimize=True,
    )
    size_bytes = os.path.getsize(out_path)
    print(
        f"OK: {os.path.basename(out_path)} | {len(imgs)} page(s) | "
        f"{size_bytes / 1024:.1f} KB ({size_bytes / (1024 * 1024):.2f} MB)"
    )


def main():
    parser = argparse.ArgumentParser(description="Export rendered pages to PDF.")
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Also export a single combined PDF containing all configured pages.",
    )
    parser.add_argument(
        "--pages",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Export a custom inclusive page range (e.g. --pages 1 5).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output filename inside output_pdfs/ (used with --pages).",
    )
    args = parser.parse_args()

    os.makedirs(PDF_DIR, exist_ok=True)

    if args.pages:
        p_start, p_end = args.pages
        fname = args.out or f"{DEFAULT_STUDENT} - Pages {p_start}-{p_end}.pdf"
        save_pdf(load_pages(p_start, p_end), os.path.join(PDF_DIR, fname))
        return

    for fname, p_start, p_end in SHEETS:
        save_pdf(load_pages(p_start, p_end), os.path.join(PDF_DIR, fname))

    if args.combined and SHEETS:
        max_p = max(end for _, _, end in SHEETS)
        all_imgs = load_pages(1, max_p)
        combined_name = f"{DEFAULT_STUDENT} - All Sheets.pdf"
        save_pdf(all_imgs, os.path.join(PDF_DIR, combined_name))


if __name__ == "__main__":
    main()
