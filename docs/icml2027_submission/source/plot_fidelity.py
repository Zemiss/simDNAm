"""使用 fidelity_data.csv 重绘相同掩码下的比较图。

表中保留 Independent ZOIB 的原始结果，图中仅比较使用相同掩码的两种方法。
安装 Inkscape 后，PDF 中的文字会转为轮廓。
"""

import csv
from math import isclose
from pathlib import Path
from shutil import which
from subprocess import run
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties, findfont

HERE = Path(__file__).resolve().parent
OUT = HERE / "build" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = {
    "Liu2023-cell": "Liu2023 cells",
    "Liu2023-10C_190411": "Liu2023 10C",
    "Liu2023-12B_190314": "Liu2023 12B",
    "Liu2021": "Liu2021",
    "Tian2023": "Tian2023",
}
Z, S = "ZOIB + simDNAm mask", "simDNAm"
with (HERE / "fidelity_data.csv").open(encoding="utf-8-sig", newline="") as stream:
    all_rows = list(csv.DictReader(stream))
rows = {(r["split"], r["method"]): r for r in all_rows}
assert len(all_rows) == len(rows) == 15
assert set(rows) == {(k, m) for k in SPLITS for m in [Z, S, "Independent ZOIB"]}
for k in SPLITS:
    a, b = rows[k, Z], rows[k, S]
    for key in (
        "n_cells",
        "n_windows",
        "heldout_observed",
        "heldout_zero",
        "heldout_one",
        "observed",
        "common_subclass_windows",
    ):
        assert a[key] == b[key]
    for r in (a, b):
        for key, prefix in (("endpoint_abs_pp", ""), ("window_endpoints_abs_pp", "window_")):
            assert isclose(
                float(r[key]), sum(float(r[prefix + f"exact{i}_abs_pp"]) for i in (0, 1))
            )
p = rows["Liu2023-cell", S]
n, m, obs, zero, one = [
    int(p[x]) for x in ("n_cells", "n_windows", "heldout_observed", "heldout_zero", "heldout_one")
]
counts = [n * m - obs, zero, obs - zero - one, one]
assert n * m == 318603936 and min(counts) > 0 and sum(counts) == n * m
pct = [100 * x / (n * m) for x in counts]
assert [round(x, 2) for x in pct] == [20.09, 2.21, 34.59, 43.11]
# Within-pair discrepancies are averaged over eligible windows and then
# weighted by held-out subclass sizes, as in the source table. Do not use
# observed_W1_native, which compares over method-specific support.
metrics = ["endpoint_abs_pp", "window_endpoints_abs_pp", "observed_W1_common"]
assert [
    [k for k in SPLITS if float(rows[k, S][key]) > float(rows[k, Z][key])] for key in metrics
] == [["Liu2023-10C_190411"], [], ["Liu2021", "Tian2023"]]
font = FontProperties(
    fname=findfont(FontProperties(family=["Liberation Sans", "DejaVu Sans"]))
).get_name()
ink, mid, grid, blue, rust = "#25323b", "#53616b", "#dce2e5", "#2d7693", "#c1623a"
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 8,
        "text.color": ink,
        "svg.fonttype": "none",
        "svg.hashsalt": "matched-fractions",
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
    }
)
# Layout in typographic points, from the top left at final two-column size.
W, H = 486, 166
fig = plt.figure(figsize=(W / 72, H / 72))


def txt(x, y, t, size=8, bold=False, align="left", color=ink):
    fig.text(
        x / W,
        1 - y / H,
        t,
        fontsize=size,
        fontweight="bold" if bold else "normal",
        ha=align,
        va="center",
        color=color,
    )


def line(x1, y1, x2, y2, c=grid, lw=0.55, z=1):
    fig.add_artist(
        Line2D(
            [x1 / W, x2 / W],
            [1 - y1 / H, 1 - y2 / H],
            transform=fig.transFigure,
            lw=lw,
            color=c,
            solid_capstyle="butt",
            zorder=z,
        )
    )


def marker(x, y, method):
    old = method == Z
    col = blue if old else rust
    fig.add_artist(
        Line2D(
            [x / W],
            [1 - y / H],
            transform=fig.transFigure,
            marker="s" if old else "D",
            markersize=4.05 if old else 4.2,
            markerfacecolor="white" if old else col,
            markeredgecolor=col,
            markeredgewidth=1.05 if old else 0.45,
            linestyle="none",
            zorder=5,
        )
    )


# Composition of all cell-by-window entries, not percentages among observed values.
txt(1, 8, "a", 11, True)
txt(14, 8, "Liu2023 cell holdout", 8.7, True)
txt(14, 23, f"{n:,} cells × {m:,} windows", 7.85, color=mid)
x0, x1 = 130, 482
bar_width = x1 - x0
labels = ["Missing", "X = 0", "0 < X < 1", "X = 1"]
colors = ["#cdd3d8", "#314c69", "#95bbbc", "#436d79"]
label_x = [x0 + 26, x0 + 86, x0 + 151, x0 + 276]
for label, frac, c, lx in zip(labels, pct, colors, label_x):
    dx = bar_width * frac / 100
    fig.add_artist(
        Rectangle(
            (x0 / W, 1 - 28 / H),
            dx / W,
            11 / H,
            facecolor=c,
            edgecolor="white",
            linewidth=0.55,
            transform=fig.transFigure,
        )
    )
    txt(lx, 6.8, f"{label}   {frac:.2f}%", 8.05, align="center")
    line(lx, 12.5, min(max(x0 + 2, lx), x0 + dx - 2), 16.7, mid, 0.6)
    x0 += dx
line(1, 35, 485, 35, "#bcc7cd", 0.65)
# Each connection is one matched comparison. A small vertical offset keeps both
# symbols visible at close x coordinates; only the horizontal position is data.
marker(171, 45, Z)
txt(178, 45, Z, 8.25)
marker(284, 45, S)
txt(291, 45, S, 8.25)
panel_info = [
    ("b", "Pooled endpoint error (pp)", 67, 119, 0, 6, [0, 2, 4, 6]),
    ("c", "Window endpoint error (pp)", 209, 119, 8, 18, [8, 10, 12, 14, 16, 18]),
    ("d", "Observed-value W₁", 353, 123, 0.04, 0.08, [0.04, 0.05, 0.06, 0.07, 0.08]),
]
ys = [76, 92, 108, 124, 140]
for y, label in zip(ys, SPLITS.values()):
    txt(58, y, label, 8.35, align="right")
for j, (letter, title, xleft, width, lo, hi, ticks) in enumerate(panel_info):
    txt(xleft - 1, 59, letter, 11, True)
    txt(xleft + width / 2 + 7, 59, title, 8.05, True, align="center")

    def xpos(v):
        assert lo <= v <= hi
        return xleft + width * (v - lo) / (hi - lo)

    for t in ticks:
        x = xpos(t)
        line(x, 68, x, 148, grid, 0.5)
        line(x, 148, x, 151, mid, 0.6)
        txt(x, 158, f"{t:.2f}" if j == 2 else f"{t}", 7.8, align="center")
    line(xleft, 148, xleft + width, 148, mid, 0.65)
    for y, k in zip(ys, SPLITS):
        xz, xs = [xpos(float(rows[k, method][metrics[j]])) for method in (Z, S)]
        line(xz, y - 2.0, xs, y + 2.0, "#919da5", 1.08, 2)
        marker(xz, y - 2.0, Z)
        marker(xs, y + 2.0, S)
fig.savefig(
    OUT / "fig_fidelity.svg", format="svg", metadata={"Date": None, "Creator": "Matplotlib"}
)
if which("inkscape"):
    run(
        [
            "inkscape",
            "fig_fidelity.svg",
            "--export-type=pdf",
            "--export-text-to-path",
            "--export-filename=fig_fidelity.pdf",
        ],
        cwd=OUT,
        check=True,
    )
else:
    with mpl.rc_context({"pdf.fonttype": 42}):
        fig.savefig(OUT / "fig_fidelity.pdf")
fig.savefig(OUT / "fig_fidelity.png", dpi=240)
plt.close(fig)
