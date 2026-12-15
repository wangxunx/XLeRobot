"""Printable checkerboard for OpenCV camera calibration (wrist / head USB cameras).

Default: 10 x 7 squares of 25 mm (= 9 x 6 inner corners, cv2.findChessboardCorners(img, (9, 6))),
centred on an A4 landscape page as a vector PDF, so it prints at exact size with
"actual size / 100%" scaling.

  python make_checkerboard.py [--cols 10 --rows 7 --square-mm 25 --out checkerboard_9x6_25mm_A4.pdf]
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

MM = 1 / 25.4  # inch per mm
A4_LANDSCAPE_MM = (297.0, 210.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=10, help="squares per row (inner corners = cols - 1)")
    ap.add_argument("--rows", type=int, default=7, help="squares per column (inner corners = rows - 1)")
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--out", default="checkerboard_9x6_25mm_A4.pdf")
    args = ap.parse_args()

    pw, ph = A4_LANDSCAPE_MM
    bw, bh = args.cols * args.square_mm, args.rows * args.square_mm
    assert bw <= pw - 20 and bh <= ph - 25, "board does not fit on A4 with margins"
    fig = plt.figure(figsize=(pw * MM, ph * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, pw)
    ax.set_ylim(0, ph)
    ax.set_aspect("equal")
    ax.axis("off")
    x0, y0 = (pw - bw) / 2, (ph - bh) / 2 + 4
    for r in range(args.rows):
        for c in range(args.cols):
            if (r + c) % 2 == 0:
                ax.add_patch(Rectangle((x0 + c * args.square_mm, y0 + r * args.square_mm), args.square_mm,
                                       args.square_mm, facecolor="black", edgecolor="none"))
    # 100 mm scale bar to check the print scale with a ruler
    ax.add_patch(Rectangle((x0, y0 - 9), 100, 1.5, facecolor="black", edgecolor="none"))
    ax.text(x0 + 102, y0 - 8.25, "100 mm: check with a ruler", fontsize=7, va="center")
    ax.text(x0 + bw, y0 - 8.25,
            f"{args.cols}x{args.rows} squares, {args.square_mm:g} mm, inner corners {args.cols - 1}x{args.rows - 1}. "
            "Print at 100% / actual size.", fontsize=7, va="center", ha="right")
    fig.savefig(args.out)
    fig.savefig(args.out.replace(".pdf", ".png"), dpi=150)
    print(f"wrote {args.out} (+ .png preview)")


if __name__ == "__main__":
    main()
