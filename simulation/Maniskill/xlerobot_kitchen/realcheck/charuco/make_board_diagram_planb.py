"""Draw board_placement_planB.png: board placement for the plan-B hand-eye capture (yaw from two distances)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
# needs a CJK font (Noto Sans CJK)
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
fig, (a, b) = plt.subplots(1, 2, figsize=(17, 8.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
def arrow(ax, p, q, col="crimson", lw=2.2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<->", mutation_scale=18, color=col, lw=lw))
# ---------------- top view (cm): x = forward (up in the figure), y = left
a.set_title("俯视图（从上往下看）", fontsize=16)
cart_front = 0.0
a.add_patch(Rectangle((-22, -40), 44, 40, fc="#d9d9d9", ec="k", lw=1.5))            # robot base / cart
a.text(0, -22, "机器人底座 / 小车", ha="center", fontsize=13)
a.plot([-30, 30], [cart_front, cart_front], color="navy", lw=4)
a.text(31, 0.4, "底座前表面", color="navy", fontsize=13, va="center")
for y in (-13.5, 13.5):
    a.add_patch(Circle((y, -4), 1.3, color="k")); 
a.text(-13.5, -8, "左臂转轴", ha="center", fontsize=10); a.text(13.5, -8, "右臂转轴", ha="center", fontsize=10)
a.add_patch(Circle((0, -10.6), 1.3, color="purple")); a.text(0, -14.2, "头部相机", ha="center", fontsize=10, color="purple")
a.add_patch(Rectangle((-45, 1.5), 90, 55, fc="#f2e6cc", ec="#a08060", lw=1.2)); a.text(-43, 52, "桌面", fontsize=12, color="#806040")
d = 15.0; pw, ph = 24.5, 17.5   # pattern 7x5 squares of 3.5 cm
px0 = -pw / 2                   # centred on the robot centre line
a.add_patch(Rectangle((px0 - 2.5, d - 2.0), pw + 5, ph + 4, fc="white", ec="gray", lw=1))   # paper
for i in range(7):
    for j in range(5):
        if (i + j) % 2 == 0: a.add_patch(Rectangle((px0 + i * 3.5, d + j * 3.5), 3.5, 3.5, fc="k"))
        else: a.add_patch(Rectangle((px0 + i * 3.5 + 0.7, d + j * 3.5 + 0.7), 2.1, 2.1, fc="none", ec="k", lw=0.8))
a.add_patch(Rectangle((px0, d), pw, ph, fc="none", ec="red", lw=2.5, ls="--"))
a.text(px0 + pw + 5, d + ph - 1, "图案区域（黑白格的外边框，\n不含白纸边）", color="red", fontsize=11, va="top")
arrow(a, (px0 + 1, cart_front), (px0 + 1, d)); arrow(a, (px0 + pw - 1, cart_front), (px0 + pw - 1, d))
a.text(px0 - 12, d / 2, "① 左端 d左", color="crimson", fontsize=13, va="center"); a.text(px0 + pw + 1, d / 2, "① 右端 d右", color="crimson", fontsize=13, va="center")
a.text(-46, -50, "① 板子尽量摆正：近边左右两端到底座前表面的距离 d左、d右 大致相等，±3–5 mm 即可\n   ②③ 只用于检查，量到 ±1 cm 即可。关键是：板贴在硬平板上、两条臂拍完前不能动", color="crimson", fontsize=12)
a.plot([0, 0], [-40, 50], "k:", lw=1); a.text(0.5, 47, "机器人中线", fontsize=10)
a.plot([px0 + pw / 2] * 2, [d, d + ph], color="darkgreen", lw=1, ls=":")
arrow(a, (0, d + ph + 3), (px0 + pw / 2, d + ph + 3), col="darkgreen"); a.text(px0 + pw / 2 + 0.5, d + ph + 4.5, "② 左右偏移（图案中心相对机器人中线，\n往机器人左侧为正）", color="darkgreen", fontsize=11)
a.annotate("", xy=(-40, 30), xytext=(-40, 10), arrowprops=dict(arrowstyle="->", lw=2)); a.text(-39, 31, "机器人前方", fontsize=11)
a.text(-46, -36, "← 机器人左侧", fontsize=11); a.text(30, -36, "机器人右侧 →", fontsize=11)
a.text(px0 + pw / 2, d + ph / 2, "7 格（长边）左右放", color="white", ha="center", va="center", fontsize=11, bbox=dict(fc="k", alpha=0.6))
a.set_xlim(-48, 58); a.set_ylim(-56, 58); a.set_aspect("equal"); a.axis("off")
# ---------------- side view (cm): x = forward, z = up
b.set_title("侧视图（从机器人侧面看）", fontsize=16)
b.add_patch(Rectangle((-40, 0), 40, 76.5, fc="#d9d9d9", ec="k")); b.text(-20, 40, "机器人底座", ha="center", fontsize=13)
b.plot([0, 0], [0, 80], color="navy", lw=4); b.text(-1, 82, "底座前表面", color="navy", ha="right", fontsize=12)
b.add_patch(Rectangle((1.5, 70), 60, 3, fc="#c8a878", ec="k")); b.plot([10, 10], [0, 70], color="#806040", lw=3); b.plot([55, 55], [0, 70], color="#806040", lw=3)
b.text(58, 66, "桌面", fontsize=12, color="#806040")
b.add_patch(Rectangle((d - 2, 73), ph + 4, 4.5, fc="#ffc0cb", ec="k")); b.text(d + ph / 2, 75, "硬平板", ha="center", fontsize=9)
b.add_patch(Rectangle((d - 2, 77.5), ph + 4, 0.6, fc="white", ec="gray")); b.plot([d, d + ph], [78.1, 78.1], color="red", lw=4)
b.text(d + ph + 3, 79, "标定板（图案面朝上）", color="red", fontsize=11)
arrow(b, (0, 81), (d, 81)); b.text(d / 2, 83, "① d", color="crimson", ha="center", fontsize=13)
arrow(b, (d + ph + 10, 0), (d + ph + 10, 78.1), col="darkorange"); b.text(d + ph + 12, 40, "③ 板面离地高度\n（图案表面到地面）", color="darkorange", fontsize=12)
b.plot([-45, 70], [0, 0], "k", lw=2); b.text(-44, 1, "地面", fontsize=11)
b.set_xlim(-46, 75); b.set_ylim(-3, 92); b.set_aspect("equal"); b.axis("off")
fig.suptitle("方案 B 标定板放置：板贴在硬平板上、四角用胶带固定，两条臂拍完前不能动", fontsize=17)
import os; fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "board_placement_planB.png"), dpi=80)
