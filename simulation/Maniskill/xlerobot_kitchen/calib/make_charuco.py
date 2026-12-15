"""Printable ChArUco board for hand-eye / joint-zero calibration of the XLeRobot arms.

7 x 5 squares of 35 mm, ArUco 4x4_50 markers of 26 mm (cv2.aruco.CharucoBoard((7, 5), 0.035, 0.026,
DICT_4X4_50)), centred on A4 landscape as a vector-exact PDF. Unlike a plain checkerboard every corner is
identified by its markers, so partial views (fingers in front, board cut by the image edge) still give
unambiguous poses.

  ~/project/xle_kitchen_env/cadvenv/bin/python make_charuco.py   (needs opencv + matplotlib)
"""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SQ, MK, NX, NY = 0.035, 0.026, 7, 5
MM = 1 / 25.4


def main(out="charuco_7x5_35mm_A4.pdf"):
    board = cv2.aruco.CharucoBoard((NX, NY), SQ, MK, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    img = board.generateImage((NX * 400, NY * 400), marginSize=0, borderBits=1)  # 400 px per square
    pw, ph = 297.0, 210.0
    bw, bh = NX * SQ * 1000, NY * SQ * 1000
    fig = plt.figure(figsize=(pw * MM, ph * MM))
    ax = fig.add_axes([(pw - bw) / 2 / pw, (ph - bh) / 2 / ph, bw / pw, bh / ph])
    ax.imshow(img, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax.axis("off")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=100)
    print("wrote", out)


if __name__ == "__main__":
    main()
