"""Preview a converted kitchen LeRobot dataset: contact sheets + side-by-side videos.

For each chosen episode writes to --out:
  ep<idx>_sheet.jpg   rows = head / left wrist / right wrist, columns = 6 moments in time
  ep<idx>.mp4         the three cameras side by side, prompt + frame + gripper values overlaid

  python preview_dataset.py --root .../xle_kitchen_pnp_v2 --out .../preview --episodes 0 4000 9000
  python preview_dataset.py --root ... --out ... --pick bread,apple,coffee_cup   # first episode per category
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

CAMS = ["head", "left_wrist", "right_wrist"]


def load_video(path):
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def compose(frames, i, H=360):
    """head (H x 4/3 H) | stacked wrists, each scaled to H/2 height."""
    head = Image.fromarray(frames["head"][i]).resize((H * 4 // 3, H))
    w = H // 2 * 4 // 3
    lw = Image.fromarray(frames["left_wrist"][i]).resize((w, H // 2))
    rw = Image.fromarray(frames["right_wrist"][i]).resize((w, H // 2))
    canvas = Image.new("RGB", (head.width + w, H))
    canvas.paste(head, (0, 0))
    canvas.paste(lw, (head.width, 0))
    canvas.paste(rw, (head.width, H // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, nargs="*", default=[])
    ap.add_argument("--pick", default="", help="comma list of pick categories: first episode of each")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    src = [json.loads(l) for l in (root / "meta/sim_sources.jsonl").read_text().splitlines()]
    eps = list(args.episodes)
    for cat in filter(None, args.pick.split(",")):
        eps.append(next(s["episode_index"] for s in src if s["objects"]["pick"]["category"] == cat))
    f_big, f_small = font(22), font(16)
    for ep in eps:
        meta = src[ep]
        chunk = ep // info["chunks_size"]
        tbl = pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=ep)).to_pydict()
        st, ac = np.array(tbl["observation.state"]), np.array(tbl["action"])
        frames = {c: load_video(root / info["video_path"].format(episode_chunk=chunk, video_key=f"observation.images.{c}",
                                                                 episode_index=ep)) for c in CAMS}
        T = len(st)
        g_i = names.index(f"{meta['arm']}_arm_gripper.pos")
        title = f"ep {ep} | \"{meta['instruction']}\" | {meta['arm']} arm | pick {meta['objects']['pick']['model'].split('/')[-1]}"

        # contact sheet
        cols = np.linspace(0, T - 1, 6).astype(int)
        rows = []
        for c in CAMS:
            ims = [Image.fromarray(frames[c][t]).resize((320, 240)) for t in cols]
            row = Image.new("RGB", (320 * 6, 240))
            for k, im in enumerate(ims):
                row.paste(im, (320 * k, 0))
                ImageDraw.Draw(row).text((320 * k + 6, 4), f"{c}  t={cols[k] / 30:.1f}s", fill="yellow", font=f_small)
            rows.append(row)
        sheet = Image.new("RGB", (320 * 6, 240 * 3 + 36), "black")
        ImageDraw.Draw(sheet).text((8, 6), title, fill="white", font=f_big)
        for r, row in enumerate(rows):
            sheet.paste(row, (0, 36 + 240 * r))
        sheet.save(out / f"ep{ep:05d}_sheet.jpg", quality=88)

        # side-by-side video with overlay
        first = compose(frames, 0)
        W, H = first.width, first.height + 60
        with av.open(str(out / f"ep{ep:05d}.mp4"), "w") as c:
            s = c.add_stream("libx264", rate=30)
            s.width, s.height, s.pix_fmt = W - W % 2, H - H % 2, "yuv420p"
            s.options = {"crf": "23"}
            for t in range(T):
                img = Image.new("RGB", (W, H), "black")
                img.paste(compose(frames, t), (0, 60))
                d = ImageDraw.Draw(img)
                d.text((8, 4), f"\"{meta['instruction']}\"   ({meta['arm']} arm)", fill="white", font=f_big)
                d.text((8, 34), f"frame {t}/{T - 1}  t={t / 30:4.1f}s   gripper state {st[t, g_i]:5.1f}  action {ac[t, g_i]:5.1f}  (0=closed, 100=open)",
                       fill="yellow", font=f_small)
                vf = av.VideoFrame.from_ndarray(np.asarray(img)[: s.height, : s.width], format="rgb24")
                for pkt in s.encode(vf):
                    c.mux(pkt)
            for pkt in s.encode():
                c.mux(pkt)
        print(f"ep {ep}: {T} frames, {title} -> {out}/ep{ep:05d}_sheet.jpg / .mp4")


if __name__ == "__main__":
    main()
