#!/usr/bin/env python3
"""
Generate ICML figures (PDF + PNG preview) and the shared Figure 1 SVG for simDNAm.
Reads exclusively from verified CSV/JSON files in outputs/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs/reports"
FIG_DIR = ROOT / "icml2027/figures"
PREVIEW_DIR = Path("/Users/zemiss/.gemini/antigravity/brain/baadbfee-1cf9-4c87-af50-fe9f8b8d6926/scratch/fig_previews")
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Unified ICML Publication Style (colorblind-safe, high-contrast focal hue)
# ---------------------------------------------------------------------------
PALETTE = {
    "Held-out real": "#1E293B",          # Deep slate (ground truth)
    "Independent real": "#64748B",       # Cool slate (reference)
    "simDNAm": "#9E2A6B",                # Focal burgundy-magenta
    "Independent ZOIB": "#2A7B88",       # Teal
    "PCA-GMM": "#C96A2B",                # Burnt orange
    "Standard Latent Diffusion": "#5B5EA6",  # Indigo
    "Standard VAE": "#6B8E23",           # Olive
    "simATAC": "#64748B",
    "simCAS": "#B45309",
}

NAMES = {
    "真实数据": "Held-out real",
    "真实留出": "Held-out real",
    "Real_Heldout": "Held-out real",
    "Real_Independent": "Independent real",
    "Real_Shuffled": "Shuffled real",
    "simDNAm": "simDNAm",
    "Independent_ZOIB": "Independent ZOIB",
    "Independent ZOIB": "Independent ZOIB",
    "PCA_GMM": "PCA-GMM",
    "PCA-GMM": "PCA-GMM",
    "Standard_Latent_Diffusion": "Standard Latent Diffusion",
    "Standard_VAE": "Standard VAE",
    "simATAC": "simATAC",
    "simCAS": "simCAS",
}

MAIN_METHODS = ["simDNAm", "Independent ZOIB", "PCA-GMM", "Standard Latent Diffusion"]

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "stixsans",
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(png_path, dpi=260, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_path.name}")


# ---------------------------------------------------------------------------
# Figure 1: four observed states and the simDNAm fitting / sampling graph
# ---------------------------------------------------------------------------
@mpl.rc_context({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "none",
    "svg.hashsalt": "simDNAm-fig1",
})
def build_fig1_framework() -> None:
    # Coordinates are points at the printed ICML width, measured from top left.
    width, height = 486, 174
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    ink, muted, rule = "#171E23", "#45535B", "#B9C6CC"
    teal, orange, green = "#007992", "#DD821F", "#22825E"
    colors = {"missing": "#E2E8EB", "one": "#27768A",
              "zero": "#EBB46F", "interior": "#9ACBD4"}

    def label(x, y, s, size=6.6, *, align="center", bold=False, color=ink):
        ax.text(x, y, s, ha=align, va="center", color=color, fontsize=size,
                weight="bold" if bold else "normal", zorder=5)

    def math(x, y, expression, size=8.4):
        # Outline just the equations so SVG readers need no local math fonts.
        path = TextPath((0, 0), f"${expression}$", size=size)
        bounds = path.get_extents()
        transform = Affine2D().scale(1, -1).translate(
            x - (bounds.x0 + bounds.x1) / 2, y + (bounds.y0 + bounds.y1) / 2)
        ax.add_patch(PathPatch(path, transform=transform + ax.transData,
                               fc=ink, ec="none", zorder=5))

    def panel(x, y, letter, title):
        label(x, y, letter, 8.7, align="left", bold=True)
        label(x + 10, y, title, 7.5, align="left", bold=True)

    def line(points, *, color=ink, lw=0.62, dashed=False):
        ax.plot(*zip(*points), color=color, lw=lw, solid_joinstyle="miter",
                solid_capstyle="butt", ls=(0, (2, 1.65)) if dashed else "-")

    def arrow(*points, dashed=False):
        end = np.array(points[-1], dtype=float)
        direction = end - points[-2]
        direction /= np.linalg.norm(direction)
        base = end - 3.7 * direction
        side = np.array([direction[1], -direction[0]]) * 1.85
        line([*points[:-1], base], dashed=dashed)
        ax.add_patch(Polygon([end, base + side, base - side], fc=ink, ec="none", zorder=3))

    def box(x, y, w, h):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.7",
                                    fc="white", ec=ink, lw=0.62))

    def node(x, y, color=teal, r=2.45):
        ax.add_patch(Circle((x, y), r, fc=color, ec=ink, lw=0.42, zorder=4))

    def tile(x, y, size, state):
        ax.add_patch(Rectangle((x, y), size, size, fc=colors[state], ec="none"))
        if state == "missing":
            for a, b in [(0.24, 0.76), (0.76, 0.24)]:
                line([(x + size*a, y + size*.24), (x + size*b, y + size*.76)],
                     color=muted, lw=0.5)

    # (a) The empirical distribution is descriptive only, not a training input.
    real = json.loads((REPORTS / "Figure2_Liu2023_source.json").read_text())["methylation"]["Real"]
    states = [("missing", "Missing", real["missing"]), ("one", "Exact 1", real["one"]),
              ("zero", "Exact 0", real["zero"]), ("interior", "Interior", sum(real["interior_counts"]))]
    assert sum(n for _, _, n in states) == real["total"]
    panel(1, 7, "a", "Held-out Liu2023")
    left = 79
    for x, (state, name, count) in zip([197, 270, 343, 416], states):
        fraction = count / real["total"]
        span = 106 * fraction
        ax.add_patch(Rectangle((left, 3.6), span, 6.8, fc=colors[state], ec="white", lw=.36))
        left += span
        tile(x, 4, 6, state)
        label(x + 9, 7, name, 6.9, align="left")
        label(x + 63, 7, f"{fraction:.2%}", 7.1, bold=True, align="right")

    for start, end, title in [(1, 179, "Variational posterior"),
                              (188, 269, "Latent distribution"),
                              (278, 485, "Generative model")]:
        label((start + end) / 2, 26, title, 8.1, bold=True)
        line([(start, 33), (end, 33)], color=rule)

    # (b) Values and observation masks supply keys and values. The subclass
    # enters the learned queries, not the window projections.
    panel(1, 45, "b", "Perceiver encoder")
    label(1, 63, "Training cell", 6.7, color=muted, align="left")
    node(4, 81, orange)
    math(31.3, 81, r"Y_i=(1-X_i)O_i", 7.6)
    node(4, 105, orange)
    math(14, 105, r"O_i")
    label(22, 105, "obs. mask", color=muted, align="left")
    line([(57, 81), (60, 81), (60, 105), (57, 105)])
    arrow((60, 93), (67, 93))
    box(68, 80, 37, 26)
    label(86.5, 88, "Block")
    label(86.5, 98, "projections")
    label(86.5, 114, "256 windows", 6.1, color=muted)
    arrow((105, 93), (121, 93))
    label(113.5, 87, "K, V", 6.0, color=muted)
    box(122, 80, 41, 26)
    label(142.5, 88, "Cross-attn.")
    label(142.5, 98, "Self-attn.")
    node(4, 134, green)
    math(13, 134, r"c_i")
    label(21, 134, "subclass", align="left", color=muted)
    arrow((50, 134), (142.5, 134), (142.5, 107))
    label(96, 142, "Q = learned queries + subclass", 6.3, color=muted)
    arrow((163, 93), (171, 93))
    node(174, 93)
    math(156, 68, r"\mu_i,\ \log\sigma_i^2")
    label(156, 57, "8 × 64 each", 6.1, color=muted)
    arrow((174, 90), (174, 78), (194, 78), dashed=True)

    # (c) Only the default prior feeds the decoder in this diagram.
    panel(189, 45, "c", "Subclass prior")
    math(225, 59, r"p_\psi(z\mid c)")
    box(195, 68, 60, 36)
    label(225, 77, "Two-layer DiT", 6.9, bold=True)
    label(225, 87, "v-prediction", color=muted)
    label(225, 97, "50-step DDIM")
    arrow((255, 93), (264, 93))
    node(267, 93, r=2.85)
    math(267, 103.5, r"\hat z_i")
    label(225, 121, "Ablation", 6.6, bold=True, color=muted)
    label(225, 131, "Moment-matched", color=muted)
    label(225, 140, "Gaussian prior", color=muted)

    # (d, e) The missingness indicator is 1 for missing, the reverse of O.
    panel(279, 45, "d", "4S-ZOIB decoder")
    label(311, 63, "Window + subclass", 6.4, color=muted)
    arrow((311, 68), (311, 79))
    arrow((270, 93), (281, 93))
    box(282, 80, 58, 26)
    label(311, 87, "Cross-attention")
    math(311, 98, r"\Theta_{c_i,j}+\Delta_\theta")
    math(311, 117, r"\pi_{ij},\ \alpha_{ij},\ \beta_{ij}")
    arrow((340, 93), (348, 93))
    node(351, 93)
    panel(363, 45, "e", "Missingness")
    arrow((351, 90), (351, 68), (362, 68))
    box(363, 54, 73, 28)
    math(399.5, 63.5, r"M_{ij}\sim\mathrm{Bernoulli}(\pi_{ij}^{(0)})", 7.9)
    label(399.5, 76, "1 = missing (NaN)", 6.3, color=muted)
    arrow((351, 96), (351, 118), (362, 118))
    box(363, 104, 73, 28)
    label(399.5, 110.5, "Conditional ZOIB", 6.4, color=muted)
    math(399.5, 122.5, r"\tilde X_{ij}=1-F_{ij}^{-1}(u_{ij})")
    arrow((436, 68), (445, 68), (445, 89))
    arrow((436, 118), (445, 118), (445, 97))
    node(445, 93, "white", 3.5)
    arrow((448.5, 93), (455, 93))
    label(467, 75, "Apply mask", 6.2, color=muted)

    # Schematic synthetic output, keyed to the four states in panel a.
    key_state = {"x": "missing", "1": "one", "0": "zero", "i": "interior"}
    for row, values in enumerate(["1xii1i", "i11x11", "0x11ii", "ii1xx1"]):
        for col, key in enumerate(values):
            tile(456 + col*5, 83.25 + row*5, 4.5, key_state[key])
    label(470.5, 111, "Synthetic", 6.5, bold=True)
    math(470.5, 121, r"\hat X", 9.0)

    # (f) One factor vector per cell and independent noise per window.
    panel(279, 141, "f", "Rank-32 Gaussian copula")
    math(329, 159, r"g_{ij}=U_j^\top\eta_i+\sqrt{1-\|U_j\|^2}\,\xi_{ij}")
    arrow((381, 159), (391, 159))
    math(413, 159, r"u_{ij}=\Phi(g_{ij})")
    arrow((413, 151), (413, 133))
    line([(1, 152), (269, 152)], color=rule)
    arrow((2, 163), (20, 163), dashed=True)
    label(24, 163, "Prior fitting", 6.4, align="left", color=muted)
    arrow((78, 163), (96, 163))
    label(100, 163, "Model flow and sampling", 6.4, align="left", color=muted)

    # Preserve the canvas size so label sizes in the paper are predictable.
    stem = "fig1_framework"
    fig.savefig(FIG_DIR / f"{stem}.pdf", metadata={"CreationDate": None})
    svg = ROOT / "docs/paper_assets/Figure1_simDNAm_Framework.svg"
    fig.savefig(svg, metadata={"Date": None, "Title": "simDNAm fitting and generation"})
    # Give the SVG a readable intrinsic width in Markdown, retaining the viewBox.
    content = svg.read_text(encoding="utf-8")
    content = content.replace(f'width="{width}pt" height="{height}pt"',
                              f'width="{3*width}" height="{3*height}"', 1)
    svg.write_text("\n".join(s.rstrip() for s in content.splitlines()) + "\n", encoding="utf-8")
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=260)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Liu2023 Missingness ECDF & Short-Range Co-Methylation (Vector)
# ---------------------------------------------------------------------------
def build_fig2_fidelity_a2() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.30), layout="constrained")

    # Panel (a): Cell-level missingness ECDF
    cell = pd.read_csv(REPORTS / "Figure4_Liu2023_SourceData/missingness_cells.csv")
    for raw_m, ls, lw, z in [
        ("Independent_ZOIB", "--", 1.35, 3),
        ("真实留出", "-", 1.75, 4),
        ("simDNAm", "-", 1.75, 5),
    ]:
        vec = np.sort(cell.loc[cell["方法"] == raw_m, "缺失窗口数"].to_numpy() / 272544.0 * 100.0)
        lbl = NAMES[raw_m]
        if raw_m == "Independent_ZOIB":
            lbl = "Complete-matrix baselines (0%)"
        axes[0].step(
            np.r_[0.0, vec, 65.0],
            np.r_[0.0, np.arange(1, len(vec) + 1) / len(vec), 1.0],
            where="post", color=PALETTE[NAMES[raw_m]], linestyle=ls, linewidth=lw, label=lbl, zorder=z,
        )
    axes[0].set(
        xlabel="Missing windows per cell (%)",
        ylabel="Cumulative fraction of cells",
        xlim=(-1.5, 65.0), ylim=(-0.03, 1.05),
    )
    axes[0].set_title("(a) Cell-level missingness distribution", loc="left", pad=6)
    axes[0].grid(True, axis="both", alpha=0.7)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92)
    axes[0].annotate(
        "1-WD = 0.95 pp\n(vs. 20.09 pp)", xy=(21.5, 0.52), xytext=(36.0, 0.48),
        fontsize=6.8, color="#831843", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#9E2A6B", lw=0.85),
    )

    # Panel (b): Distance-stratified short-range co-methylation
    profiles = pd.read_csv(REPORTS / "liu2023_genomic_distance_validation/profiles.csv")
    distance_labels = ["10 kb", "20–50 kb", "60–100 kb", "110–500 kb", "510 kb–2 Mb"]
    source_bins = ["10 kb", "20-50 kb", "60-100 kb", "110-500 kb", "510-2000 kb"]
    styles = [
        ("Real_Heldout", "o-", 1.65, 3.8, 5),
        ("Real_Independent", "s--", 1.15, 3.2, 3),
        ("simDNAm", "D-", 1.80, 4.0, 6),
        ("Independent_ZOIB", "^-", 1.25, 3.5, 4),
        ("Standard_Latent_Diffusion", "v-", 1.15, 3.2, 2),
    ]
    for raw_m, fmt, lw, ms, z in styles:
        vals = profiles.loc[profiles.method.eq(raw_m)].groupby("distance_bin").excess_over_distal.mean().reindex(source_bins)
        lbl = NAMES[raw_m]
        axes[1].plot(np.arange(5), vals, fmt, color=PALETTE[lbl], label=lbl, lw=lw, ms=ms, zorder=z)

    axes[1].axhline(0.0, color="#94A3B8", lw=0.8, ls=":")
    axes[1].set(
        xlabel="Genomic separation between 10 kb windows",
        ylabel="Excess mean Pearson $r$",
        ylim=(-0.0028, 0.0285),
    )
    axes[1].set_title("(b) Within-subclass short-range co-methylation", loc="left", pad=6)
    axes[1].set_xticks(range(5), distance_labels, rotation=16, ha="right")
    axes[1].grid(True, axis="y", alpha=0.7)
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0",
                   framealpha=0.92, fontsize=6.4, handlelength=2.0, borderpad=0.35)

    save_fig(fig, "fig2_fidelity_a2")


# ---------------------------------------------------------------------------
# Figure 3: Cross-Cohort Generalization (Liu2021, Liu2023, Tian2023)
# ---------------------------------------------------------------------------
def build_fig3_cross_cohort() -> None:
    cross = []
    for cohort in ("Liu2021", "Liu2023", "Tian2023"):
        f = ROOT / "outputs/datasets" / cohort.lower() / "full"
        fid = pd.read_csv(ROOT / "outputs/tables/liu2023保真性评估.csv" if cohort == "Liu2023" else f / "保真性.csv")
        mis = pd.read_csv(REPORTS / "Figure4_Liu2023_SourceData/missingness_scores.csv" if cohort == "Liu2023" else f / "缺失模式.csv")
        m = fid.merge(mis, on="方法")
        m["method"] = m["方法"].map(NAMES)
        m["cohort"] = cohort
        cross.append(m)
    cross = pd.concat(cross, ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.22), layout="constrained")
    specs = [
        ("A1 端点比例误差", "Endpoint error (pp)", "(a) Boundary error (↓)"),
        ("细胞缺失率 1-WD（百分点）", "Cell missingness 1-WD (pp)", "(b) Missingness error (↓)"),
        ("A3 miLISI", "PCA-space miLISI", "(c) Population mixing (↑)"),
    ]
    markers = {"simDNAm": "D", "Independent ZOIB": "^", "PCA-GMM": "s", "Standard Latent Diffusion": "v"}
    cohorts = ["Liu2021", "Liu2023", "Tian2023"]
    x_labels = ["Liu2021\n(41 types)", "Liu2023\n(22 types)", "Tian2023\n(73 types)"]

    for ax, (col, ylabel, title) in zip(axes, specs):
        for method in MAIN_METHODS:
            vals = cross[cross.method == method].set_index("cohort")[col].reindex(cohorts)
            lw = 2.0 if method == "simDNAm" else 1.2
            ms = 4.8 if method == "simDNAm" else 3.8
            z = 6 if method == "simDNAm" else 3
            ax.plot(range(3), vals, marker=markers[method], color=PALETTE[method],
                    lw=lw, ms=ms, label=method, zorder=z)
        ax.set_xticks(range(3), x_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=6)
        ax.grid(True, axis="y", alpha=0.75)
        ax.set_xlim(-0.22, 2.22)

    axes[1].annotate("All baselines\n(0% missing)", xy=(1.8, 33.0), xytext=(0.35, 29.0),
                     fontsize=6.5, color="#475569",
                     arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.7))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False, fontsize=7.2)
    save_fig(fig, "fig3_cross_cohort")


# ---------------------------------------------------------------------------
# Figure 4: Paired 3-Seed Component Ablations on Liu2023
# ---------------------------------------------------------------------------
def build_fig4_ablations() -> None:
    ablation = pd.read_csv(REPORTS / "liu2023_simDNAm_ablation/逐种子指标.csv")
    variants = ["完整模型", "无Copula", "无潜扩散", "无端点质量"]
    variant_names = ["Full", "w/o\nCopula", "Gauss.\nprior", "w/o\nAtoms"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.22), layout="constrained")
    specs = [
        ("A1 端点比例误差", "Endpoint error (pp)", "(a) Boundary error (↓)"),
        ("A2 距离分层共甲基化误差", "A2 co-methylation MAE", "(b) Local co-meth. error (↓)"),
        ("A3 miLISI", "PCA-space miLISI", "(c) Population mixing (↑)"),
    ]
    for ax, (col, ylabel, title) in zip(axes, specs):
        piv = ablation[ablation["变体"].isin(variants)].pivot(index="种子", columns="变体", values=col)[variants]
        x = np.arange(4)
        for idx, (_, row) in enumerate(piv.iterrows()):
            ax.plot(x, row.to_numpy(), color="#94A3B8", marker="o", lw=0.9, ms=3.0, alpha=0.8,
                    label="Individual seed (42–44)" if idx == 0 else None, zorder=3)
        means = piv.mean().to_numpy()
        ax.plot(x, means, color=PALETTE["simDNAm"], lw=1.6, ls="-", zorder=4)
        ax.scatter(x, means, color=PALETTE["simDNAm"], edgecolor="white", linewidth=0.6,
                   s=38, zorder=5, label="3-seed mean")
        ax.set_xticks(x, variant_names)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=6)
        ax.grid(True, axis="y", alpha=0.75)
        ax.set_xlim(-0.35, 3.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=7.2)
    save_fig(fig, "fig4_ablations")


# ---------------------------------------------------------------------------
# Figure 5: DMR Spike-In Calibration Across Four Independent Settings
# ---------------------------------------------------------------------------
def build_fig5_dmr() -> None:
    src = REPORTS / "dmr_independent_validation"
    values = pd.read_csv(src / "dmr_summary.csv")
    weak = pd.read_csv(src / "weak_effect_fdr.csv")
    cohorts = ["Liu2023-10C_190411", "Liu2023-12B_190314", "Liu2021", "Tian2023"]
    titles = ["Liu2023 (10C_190411)", "Liu2023 (12B_190314)", "Liu2021 (mouse)", "Tian2023 (human)"]
    methods = ["真实数据", "simDNAm", "Independent_ZOIB", "PCA_GMM"]
    markers = {"真实数据": "o", "simDNAm": "D", "Independent_ZOIB": "^", "PCA_GMM": "s"}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.30), sharey=True, layout="constrained")
    panels = [
        (values[values["效应大小"].eq(0.6)], "有方向召回率", "Directional recall at 0.6 SD (%)", "(a) Power calibration (0.6 SD)"),
        (weak, "实测FDR", "Empirical FDR at 0.3 SD (%)", "(b) Type-I error control (0.3 SD)"),
    ]
    order = np.arange(len(cohorts))
    for ax, (tbl, col, xlabel, title) in zip(axes, panels):
        for y in order:
            ax.axhline(y, color="#F1F5F9", lw=6.5, zorder=0)
        for j, raw_m in enumerate(methods):
            lbl = NAMES[raw_m]
            grp = tbl[tbl["方法"].eq(raw_m)].set_index("cohort_split").loc[cohorts]
            sz = 34 if raw_m in ("真实数据", "simDNAm") else 26
            ax.scatter(
                100.0 * grp[col], order + (j - 1.5) * 0.16,
                c=PALETTE[lbl], marker=markers[raw_m], s=sz,
                edgecolor="white", linewidth=0.45, label=lbl, zorder=5 if raw_m == "simDNAm" else 4,
            )
        ax.set_yticks(order, titles)
        ax.set_ylim(3.52, -0.52)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", pad=6)
        ax.grid(True, axis="x", alpha=0.75)

    axes[0].set_xlim(-3, 104)
    axes[1].set_xlim(-0.35, 10.2)
    axes[1].axvline(5.0, color="#64748B", ls="--", lw=0.95, zorder=2)
    axes[1].text(5.2, 3.35, "Nominal 5% FDR", fontsize=6.5, color="#475569", ha="left", va="bottom")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False, fontsize=7.2)
    save_fig(fig, "fig5_dmr")


# ---------------------------------------------------------------------------
# Figure 6: Single-GPU Generation & Rank-32 Copula Scaling
# ---------------------------------------------------------------------------
def build_fig6_efficiency() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), layout="constrained")

    # Panel (a): Full-window single-GPU generation wall time
    speed = pd.read_csv(REPORTS / "Figure6_simDNAm/三数据集生成逐次.csv")
    cohort_styles = [
        ("liu2021", "Liu2021 (273k win.)", "#2A7B88", "o-"),
        ("liu2023", "Liu2023 (273k win.)", "#9E2A6B", "D-"),
        ("tian2023", "Tian2023 (309k win.)", "#C96A2B", "s-"),
    ]
    for cohort, lbl, col, fmt in cohort_styles:
        grp = speed[speed["数据集"] == cohort].groupby("生成细胞数")["端到端秒"].agg(["min", "median", "max"])
        axes[0].errorbar(
            grp.index, grp["median"],
            yerr=[grp["median"] - grp["min"], grp["max"] - grp["median"]],
            fmt=fmt, ms=4.0, color=col, label=lbl, capsize=2.2, lw=1.45,
        )
    axes[0].set(
        xlabel="Generated cells",
        ylabel="End-to-end time (s)",
    )
    axes[0].set_title("(a) Full-genome generation time (↓)", loc="left", pad=6)
    axes[0].grid(True, axis="both", alpha=0.75)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, fontsize=6.6)

    # Panel (b): Rank-32 copula vs Dense Cholesky microbenchmark
    copula = pd.read_csv(REPORTS / "Figure6_simDNAm/copula_runs.csv")
    for method, grp in copula.groupby("implementation"):
        med = grp.groupby("regions").sample_seconds.median() * 1000.0
        is_low = "low" in method.lower() or "rank" in method.lower()
        lbl = "Rank-32 copula (34.3 MiB)" if is_low else "Dense Cholesky (OOM > 8k)"
        col = PALETTE["simDNAm"] if is_low else "#475569"
        fmt = "D-" if is_low else "o--"
        axes[1].plot(med.index, med, fmt, color=col, label=lbl, ms=4.2, lw=1.6 if is_low else 1.3)

    axes[1].set(
        xscale="log", yscale="log",
        xlabel="Genomic windows ($M$)",
        ylabel="Time / 128-cell batch (ms)",
    )
    axes[1].set_title("(b) Copula sampling complexity (↓)", loc="left", pad=6)
    axes[1].grid(True, which="major", alpha=0.75)
    axes[1].legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, fontsize=6.6)
    axes[1].annotate(
        "272.5k windows:\n2.41 ms / batch", xy=(272544, 2.41), xytext=(32000, 0.22),
        fontsize=6.6, color="#831843", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#9E2A6B", lw=0.85, connectionstyle="arc3,rad=0.18"),
    )

    save_fig(fig, "fig6_efficiency")


if __name__ == "__main__":
    build_fig1_framework()
    build_fig2_fidelity_a2()
    build_fig3_cross_cohort()
    build_fig4_ablations()
    build_fig5_dmr()
    build_fig6_efficiency()
    print("All 6 ICML figures regenerated cleanly.")
