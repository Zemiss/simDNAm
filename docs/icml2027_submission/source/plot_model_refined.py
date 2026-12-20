"""以可编辑矢量图重绘 simDNAm 的拟合与生成过程。"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent / "build" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, GRAY, RULE = "#17191a", "#555c60", "#d7dcde"
BLUE, ORANGE, GREEN = "#007c98", "#db801e", "#21835e"
W, H = 1800, 714
PT = 6.75 * 72 / W
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "simDNAm",
        "lines.scale_dashes": False,
    }
)
fig = plt.figure(figsize=(W * PT / 72, H * PT / 72), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0), frameon=False)
ax.axis("off")


class Formula(Text):
    """SVG 公式转为轮廓，普通标签仍可编辑，无需在读者机器上安装 STIX。"""

    def draw(self, renderer):
        with mpl.rc_context({"svg.fonttype": "path"}):
            super().draw(renderer)


def text(x, y, label, size=22, *, align="center", color=INK, bold=False):
    style = dict(
        fontsize=size * PT, va="center", ha=align, color=color, weight="bold" if bold else "normal"
    )
    if "$" in label:
        ax.add_artist(Formula(x, y, label, **style))
    else:
        ax.text(x, y, label, **style)


def line(points, color=INK, dashed=False, width=1.8):
    stroke = (0, (6.5 * PT, 6.5 * PT)) if dashed else "-"
    ax.plot(
        *zip(*points),
        color=color,
        lw=width * PT,
        ls=stroke,
        solid_capstyle="butt",
        solid_joinstyle="miter",
    )


def arrow(*points, dashed=False):
    # 直角路径，三角箭头只跟随最后一段。
    x, y = points[-1]
    x0, y0 = points[-2]
    dx, dy = (x > x0) - (x < x0), (y > y0) - (y < y0)
    u, v = x - 11 * dx, y - 11 * dy
    line([*points[:-1], (u, v)], dashed=dashed)
    ax.add_patch(
        Polygon(
            [(x, y), (u + 5.6 * dy, v - 5.6 * dx), (u - 5.6 * dy, v + 5.6 * dx)], color=INK, lw=0
        )
    )


def box(x, y, w, h):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=5", fc="white", ec=INK, lw=1.7 * PT
        )
    )


def dot(x, y, color=BLUE, radius=8):
    ax.add_patch(Circle((x, y), radius, fc=color, ec=INK, lw=1.2 * PT))


def heading(x, y, panel, label):
    text(x, y, panel, 26, bold=True, align="left")
    text(x + 31, y, label, 25, bold=True, align="left")


heading(37, 38, "a", "simDNAm: fitting and generation")
text(1764, 38, "Subclass-conditional Gaussian prior", 21, align="right", color=GRAY)
for left, right, label in [
    (45, 660, "Variational posterior"),
    (692, 1053, "Latent distribution"),
    (1085, 1758, "Generative model"),
]:
    text((left + right) / 2, 92, label, 25, bold=True)
    line([(left, 113), (right, 113)], RULE)

# 编码器分别投影观测数值与掩码，亚类信息进入查询。
heading(48, 157, "b", "Perceiver encoder")
text(48, 265, "Real methylome", 22, color=GRAY, align="left")
for y, color in [(329, ORANGE), (419, ORANGE), (503, GREEN)]:
    dot(99, y, color)
text(122, 329, r"$Y=1-X$", 28, align="left")
text(122, 419, r"$M$", 28, align="left")
text(153, 419, "observed", 20, color=GRAY, align="left")
text(122, 503, r"$s$", 28, align="left")
text(150, 503, "subclass", 20, color=GRAY, align="left")
line([(249, 329), (275, 329), (275, 419), (249, 419)])
arrow((275, 373), (299, 373))
box(308, 337, 111, 74)
text(363, 359, "Block", 22)
text(363, 389, "projections", 20)
arrow((419, 373), (454, 373))
text(440, 349, "K, V", 17, color=GRAY)
box(463, 328, 116, 90)
text(521, 355, "Cross-attn", 21)
text(521, 385, "Self-attn", 21)
text(362, 442, "256 windows · separate projections", 18.5, color=GRAY)
arrow((232, 503), (521, 503), (521, 430))
text(391, 527, "Q: learned queries + subclass", 20, color=GRAY)
arrow((579, 373), (616, 373))
dot(627, 373)
text(640, 417, r"$\mu_i,\,\log\sigma_i^2$", 27)
text(640, 458, "8 × 64 each", 19, color=GRAY)

# 训练后按亚类匹配聚合后验的两个矩。
heading(713, 157, "c", "Subclass prior")
arrow((627, 354), (627, 224), (701, 224), dashed=True)
box(711, 193, 278, 88)
text(850, 220, r"$m_s=\mathrm{E}_s[\mu_i]$", 26)
text(850, 253, r"$\Sigma_s=\mathrm{Cov}_s(\mu_i)+\mathrm{diag}\,\mathrm{E}_s[\sigma_i^2]$", 22.5)
text(850, 317, "Match moments within subclass", 19, color=GRAY)
arrow((989, 237), (1007, 237), (1007, 373), (1025, 373))
dot(1037, 373, radius=9.5)
text(1037, 409, r"$z$", 30)
text(910, 411, "Draw by subclass", 20, color=GRAY)
text(910, 442, r"$z\sim\mathcal{N}(m_s,\Sigma_s)$", 26)
arrow((1051, 373), (1091, 373))

# 同一个 z 影响两个分支，相关噪声仅进入条件数值分支。
heading(1102, 157, "d", "Four-state decoder")
text(1182, 286, "Window queries + s", 20, color=GRAY)
arrow((1182, 300), (1182, 319))
box(1101, 329, 164, 89)
text(1183, 356, "Cross-attention", 21)
text(1183, 387, "+ window head", 20)
text(1191, 443, "4 state logits + α, β", 20, color=GRAY)
arrow((1265, 373), (1298, 373))
dot(1309, 373)
line([(1318, 373), (1339, 373)])
heading(1364, 195, "e", "Observation mask")
arrow((1339, 373), (1339, 258), (1368, 258))
box(1377, 231, 186, 53)
text(1470, 257, r"$\mathrm{Bernoulli}(1-p_j)$", 24)
text(1585, 230, r"$\widetilde{M}_j$", 24)
arrow((1563, 257), (1593, 257), (1593, 362))
arrow((1339, 373), (1339, 464), (1368, 464))
text(1351, 403, r"$F_j\ (Y_j\mid M_j=1)$", 22, align="left", color=GRAY)
text(1351, 432, "0, 1, Beta(α, β)", 19, align="left", color=GRAY)
box(1377, 453, 190, 93)
text(1472, 479, r"$\widetilde{Y}_j=F_j^{-1}(\Phi(g_j))$", 25.5)
text(1472, 515, "Inverse CDF", 20, color=GRAY)
text(1584, 524, r"$\widetilde{Y}_j$", 24)
arrow((1567, 499), (1593, 499), (1593, 387))
heading(1102, 502, "f", "Rank-32 copula")
dot(1114, 564, radius=7.5)
text(1235, 562, r"$g_j=\dfrac{\gamma v_j^\top\eta+\xi_j}{\sqrt{1+\gamma^2\Vert v_j\Vert^2}}$", 24.5)
arrow((1342, 565), (1396, 565), (1396, 548))
text(
    1102,
    619,
    r"Shared factors $\eta$; independent window noise $\xi_j$.",
    19.5,
    color=GRAY,
    align="left",
)
dot(1593, 374, color="white", radius=11)
arrow((1607, 374), (1634, 374))

# 示意矩阵，叉号为未观测窗口。
palette = ["#e9eeee", "#adcbd3", "#68aabc", "#337a91", "#e5b77a"]
for i, row in enumerate(
    [[3, 0, 4, 1, 0, 2, 1], [1, 1, 4, 4, 2, 2, 2], [4, 0, 1, 0, 1, 2, 1], [2, 4, 1, 3, 0, 0, 2]]
):
    for j, state in enumerate(row):
        x, y = 1642 + 17 * j, 333 + 17 * i
        ax.add_patch(Rectangle((x, y), 15.5, 15.5, color=palette[state], lw=0))
        if state == 0:
            for a, b in [(3, 12.5), (12.5, 3)]:
                line([(x + a, y + 3), (x + b, y + 12.5)], GRAY, width=1.4)
text(1701, 424, "Synthetic " + r"$\widetilde{X}$", 21.5, bold=True)
text(1701, 455, r"$1-\widetilde{Y}_j$ if $\widetilde{M}_j=1$", 18, color=GRAY)
line([(45, 650), (1758, 650)], RULE)
arrow((47, 680), (89, 680), dashed=True)
text(101, 681, "Prior fitting", 18.5, align="left", color=GRAY)
arrow((244, 680), (287, 680))
text(299, 681, "Model flow / sampling", 18.5, align="left", color=GRAY)
text(
    1758,
    681,
    "Layout reference: Lopez et al., Nat. Methods 15, 1053–1058 (2018), Fig. 1a.",
    18,
    align="right",
    color=GRAY,
)

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"fig_model_refined.{ext}", dpi=300)
plt.close(fig)
