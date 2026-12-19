# Genome-Scale Single-Cell DNA Methylation Simulation via Four-State Decoding and Low-Rank Gaussian Copulas

*ICML 2027 Anonymous Submission (Main Body $\le 8$ Pages; LaTeX package in [`icml2027/main.tex`](../icml2027/main.tex))*

---

## Abstract

Single-cell DNA methylation atlases profile each cell across roughly 300,000 genomic windows whose entries combine sparse coverage missingness, exact boundary masses at 0 and 1, and spatially correlated interior proportions. Existing single-cell simulators either assume count distributions, collapse boundary masses under continuous relaxations, or incur quadratic memory costs that preclude full-genome dependence modeling. We introduce **simDNAm**, a subclass-conditioned generative model that decouples four-state marginal decoding from low-rank cross-window dependence. simDNAm compresses native profiles and explicit observation masks into compact latent tokens via a Perceiver variational autoencoder with a four-state zero-and-one-inflated Beta decoder, then couples finite states through a rank-32 Gaussian copula trained by mixed continuous-discrete pairwise likelihood in linear memory. Across mouse and human brain atlases and whole-sample holdouts, simDNAm simultaneously preserves boundary masses, cell-level missingness, population geometry, and local mouse co-methylation, while paired ablations isolate four-state decoding and the copula as the drivers of fidelity. These properties yield well-calibrated differential methylation benchmarks and single-GPU generation in roughly one minute.

---

## 1. Introduction

Single-cell DNA methylation (scDNAm) profiling resolves cell-type-specific epigenomic regulation across dozens of neuronal and glial subclasses in mammalian brain atlases (Liu et al., 2021; Liu et al., 2023; Tian et al., 2023). In standard atlas workflows, each cell is summarized as a vector of methylation proportions across $M \approx 2.7 \times 10^5$ to $3.1 \times 10^5$ contiguous 10 kb genomic windows. Realistic, controllable synthetic methylomes over this native window axis are critical for benchmarking unsupervised clustering, cell-type annotation, and differential methylation region (DMR) detection under known ground truth (Cao et al., 2021; Crowell et al., 2023).

Modeling genome-scale scDNAm matrices poses two structural challenges that distinguish it from single-cell RNA or chromatin accessibility simulation. First, entries occupy a mixed four-state observation space rather than non-negative counts or unconstrained reals. In the held-out adult mouse brain cohort of Liu et al. (2023) (1,169 nuclei $\times$ 272,544 windows; **Figure 1a**), 20.09% of entries are unobserved (`NaN`) due to zero read coverage, 2.21% equal exact 0, 43.11% equal exact 1, and 34.59% lie strictly inside $(0, 1)$. Among observed windows, boundary values 0 and 1 account for 56.72% of all measurements. Imputing missing values as zero conflates technical dropout with biological hypomethylation, while continuous Gaussian or MSE-based neural decoders collapse the discrete boundary masses. Second, methylation states exhibit distance-dependent local co-methylation along chromosomes, yet forming a dense $M \times M$ dependence matrix at $M = 272{,}544$ requires 553.4 GiB in double precision (276.7 GiB in single precision) before factorization. Existing chromatin-accessibility simulators such as simATAC (Navidi et al., 2021) and simCAS (Li et al., 2023) target count or accessibility scales, whereas copula-based frameworks such as scDesign3 (Song et al., 2024) operate on selected feature subsets rather than native 300,000-window axes.

![Figure 1. Four observation states in held-out Liu2023 and the simDNAm fitting and generation workflow.](paper_assets/Figure1_simDNAm_Framework.svg)

**Figure 1. Four observation states and the simDNAm architecture.** **a**, State frequencies across 1,169 held-out Liu2023 cells and 272,544 native 10 kb windows. **b**, A Perceiver encodes inverted training profiles $Y=(1-X)O$, observation masks $O$ and subclass labels $c$ into eight 64-dimensional latent tokens per cell. **c**, A two-layer diffusion transformer learns the subclass-conditioned prior. Generation uses 50-step DDIM sampling. The moment-matched Gaussian prior is an ablation. **d**, The four-state decoder adds a cell-specific residual to a subclass-by-window table to predict four state probabilities and two Beta shape parameters. **e**, Given these predictions, missingness is sampled independently across windows. **f**, A rank-32 Gaussian copula couples finite values through the conditional quantile function of $Y$. The output matrix is schematic.

We present **simDNAm**, a genome-scale conditional generative framework tailored to this four-state, high-dimensional geometry. Rather than learning marginal boundaries, missingness, and $M$-dimensional correlations inside a single dense decoder, simDNAm factorizes the generative process into three modular components:

1. **Four-state Perceiver VAE.** A Perceiver encoder (Jaegle et al., 2021) processes inverted methylation values $Y = (1-X)O$ paired with binary observation masks $O$ into $8 \times 64$ subclass-conditioned latent tokens. A cross-attention decoder with an empirical-Bayes subclass-by-window residual table outputs four categorical state logits (missing, exact 1, exact 0, interior) and Beta shape parameters $(\alpha, \beta)$ for interior values.
2. **Rank-32 Gaussian copula.** To model cross-window co-methylation at $M \approx 3 \times 10^5$ without dense covariance matrices, simDNAm maps conditional finite residuals to latent normal scores, initializes rank-32 loadings via randomized block subspace iteration, and refines row-normalized loadings under a mixed continuous-discrete pairwise log-likelihood using truncated-normal expectations and 12-point Gauss-Legendre quadrature. This representation uses 34.3 MiB of storage and samples 128 cells across 272,544 windows in 2.41 ms.
3. **Multi-atlas validation.** Across three brain atlases (two mouse, one human) and two whole-sample holdouts, simDNAm simultaneously preserves boundary masses ($<0.71$ pp error), cell-level missingness (0.66–1.31 pp 1-WD), population mixing (miLISI 1.80–1.89), mouse short-range co-methylation, and moderate-effect DMR recall (within 0.6–2.8 pp of held-out real data). Paired ablations further reveal that four-state decoding and the low-rank copula drive fidelity, whereas a moment-matched Gaussian latent prior matches a 50-step diffusion transformer under discrete subclass conditioning.

Code will be released upon publication.

---

## 2. Method

### 2.1 Four-State Observation Geometry

Let $X \in ([0, 1] \cup \{\mathrm{NaN}\})^{N \times M}$ denote an scDNAm proportion matrix over $N$ cells and $M$ contiguous 10 kb genomic windows, accompanied by discrete subclass labels $c_i \in \{1, \dots, C\}$. For each entry $X_{ij}$, we define a binary observation mask $O_{ij} = \mathbb{I}(X_{ij} \neq \mathrm{NaN})$, an inverted proportion $Y_{ij} = (1 - X_{ij}) O_{ij}$ (so unobserved entries map cleanly to zero alongside $O_{ij} = 0$), and a four-state indicator $S_{ij} \in \{0, 1, 2, 3\}$:

$$
S_{ij} =
\begin{cases}
0 & \text{if } X_{ij} = \mathrm{NaN} \text{ (unobserved)}, \\
1 & \text{if } X_{ij} = 1 \text{ (i.e., } Y_{ij} = 0\text{)}, \\
2 & \text{if } X_{ij} = 0 \text{ (i.e., } Y_{ij} = 1\text{)}, \\
3 & \text{if } X_{ij} \in (0, 1) \text{ (interior continuous)}.
\end{cases}
$$

Given target subclass quotas $\{n_c\}_{c=1}^C$, our goal is to generate synthetic matrices $\hat{X}$ on the full native window axis that match held-out real cells in four-state marginal distributions, cell- and window-level missingness, within-subclass local co-methylation, and global population geometry.

### 2.2 Perceiver VAE and Four-State Mixed Likelihood

Standard dense encoders scale linearly in memory with $M$ per layer and lose mask structure when missing entries are imputed. simDNAm instead uses a Perceiver variational autoencoder (Kingma & Welling, 2014; Jaegle et al., 2021) that partitions $Y_i$ and $O_i$ into non-overlapping blocks of width $B = 256$, linearly projects each block's values and masks into width $d = 64$, adds learnable block positional embeddings, and applies one 4-head cross-attention layer from $L = 8$ learnable latent queries summed with a subclass embedding $e(c_i)$, followed by one 4-head latent self-attention block. A linear head predicts posterior token means $\mu_i \in \mathbb{R}^{8 \times 64}$ and log-variances clamped to $[-8, 3]$.

To decode any queried window subset $\mathcal{J} \subseteq \{1, \dots, M\}$ in bounded memory, the decoder forms window queries by summing learned window embeddings and subclass embeddings, cross-attends over projected latent tokens $z_i \in \mathbb{R}^{8 \times 64}$, and predicts a 6-dimensional cell-specific residual added to an empirical-Bayes-initialized subclass-by-window parameter table $\Theta \in \mathbb{R}^{C \times M \times 6}$. The resulting six outputs parameterize four categorical state logits $\ell_{ij} \in \mathbb{R}^4$ and two Beta shape parameters $\alpha_{ij}, \beta_{ij} = \mathrm{clip}(\mathrm{softplus}(\cdot), 0.06, 90.0)$.

The conditional marginal likelihood factorizes the discrete state decision from the interior density. We train the VAE by minimizing

$$
\mathcal{L}_{\mathrm{VAE}}
= \mathcal{L}_{\mathrm{CE}}(\ell, S)
+ \mathcal{L}_{\mathrm{Beta}}(\alpha, \beta, Y \mid S = 3)
+ w_{\mathrm{KL}} D_{\mathrm{KL}}\!\left(q(z \mid X, c) \,\|\, \mathcal{N}(0, I)\right),
$$

where $\mathcal{L}_{\mathrm{CE}}$ is the four-state cross-entropy over all queried entries, $\mathcal{L}_{\mathrm{Beta}}$ is the mean negative Beta log-likelihood evaluated exclusively on interior observations ($S_{ij} = 3$, with $Y_{ij}$ clamped to $[10^{-6}, 1 - 10^{-6}]$), and $w_{\mathrm{KL}}$ is annealed linearly to $0.012$ over the first 6 of 12 epochs. Each gradient step decodes 3,072 sampled windows per batch of 24 cells in `bfloat16` mixed precision, keeping training memory independent of $M$ in the attention layers.

### 2.3 Subclass-Conditioned Latent Prior

After training the VAE, we freeze its weights and extract standardized posterior token coordinates across training cells. Our default model fits a two-layer adaLN-Zero diffusion transformer (DiT; width 64, 4 heads, MLP ratio 3) (Peebles & Xie, 2023) conditioned on timestep and subclass embeddings under a 1,000-step cosine schedule (Nichol & Dhariwal, 2021) using velocity ($v$-prediction) MSE loss (Salimans & Ho, 2022):

$$
v_t = \sqrt{\bar{\alpha}_t}\,\epsilon - \sqrt{1 - \bar{\alpha}_t}\,z_0,
\qquad
z_t = \sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon.
$$

At inference, synthetic standardized tokens are sampled with 50-step deterministic DDIM (Song et al., 2021) and rescaled to the VAE latent space. In Section 3.3, we directly compare this DiT prior against a parameter-free, moment-matched per-subclass Gaussian prior over the same frozen latent space to isolate the effect of latent-prior expressivity.

### 2.4 Low-Rank Gaussian Copula via Mixed Pairwise Likelihood

Conditional on latent tokens $z_i$ and subclass $c_i$, the four-state decoder defines a conditional zero-and-one-inflated Beta (ZOIB) distribution over observed finite values ($S_{ij} \in \{1, 2, 3\}$) with normalized finite-state probabilities

$$
\tilde{\pi}_{ij}^{(k)} = \frac{\pi_{ij}^{(k)}}{1 - \pi_{ij}^{(0)}}, \qquad k \in \{1, 2, 3\},
$$

where $\pi_{ij} = \mathrm{softmax}(\ell_{ij})$ and $\pi_{ij}^{(0)}$ is the decoded missingness probability. Independent sampling across windows preserves marginal state frequencies and global cell-level covariation induced by $z_i$, but misses residual local co-methylation between nearby genomic windows.

To capture within-subclass cross-window dependence in $O(Mr)$ memory, we construct a rank-$r$ ($r = 32$) Gaussian copula over conditional marginal residuals. For each observed training entry, let $F_{ij}$ denote the conditional finite-value ZOIB CDF of $Y_{ij}$. Continuous interior observations ($S_{ij} = 3$) map exactly to latent normal scores $e_{ij} = \Phi^{-1}(F_{ij}(Y_{ij}))$. Boundary observations occupy probability intervals on the standard normal scale: $S_{ij} = 1$ ($Y_{ij} = 0$) maps to $(-\infty, \tau_{ij}^{(1)}]$ with $\tau_{ij}^{(1)} = \Phi^{-1}(\tilde{\pi}_{ij}^{(1)})$, and $S_{ij} = 2$ ($Y_{ij} = 1$) maps to $[\tau_{ij}^{(2)}, \infty)$ with $\tau_{ij}^{(2)} = \Phi^{-1}(1 - \tilde{\pi}_{ij}^{(2)})$. Replacing censored endpoints by their conditional truncated-normal expectations, centering within subclass, and rescaling yields a residual matrix from which randomized block subspace iteration ($r = 32$, oversampling 8, chunk size 8,192) produces initial loadings $W^{(0)} \in \mathbb{R}^{M \times r}$.

We parameterize the copula via row-normalized loadings

$$
U_j = \frac{W_j}{\sqrt{1 + \|W_j\|_2^2}}, \qquad \rho_{jk} = U_j^\top U_k \in (-1, 1),
$$

which guarantees unit marginal variance $U_j^\top U_j + (1 - \|U_j\|_2^2) = 1$ for every window without matrix inversion or Cholesky factorization. Starting from $W^{(0)}$, we refine $W$ for 480 Adam steps by minimizing the regularized negative mixed pairwise log-likelihood ratio over mini-batches $\mathcal{P}$ of 72 cells and 1,536 window pairs (600 genome-wide random pairs plus 312 intrachromosomal pairs each at 10 kb, 100 kb, and 1 Mb separations):

$$
\mathcal{L}_{\mathrm{cop}}(W)
= -\frac{1}{|\mathcal{P}|} \sum_{(i,j,k)\in\mathcal{P}} \log \frac{p_{\rho_{jk}}(e_{ij}, e_{ik})}{p_0(e_{ij}) p_0(e_{ik})}
+ \lambda \|W - W^{(0)}\|_2^2,
$$

with $\lambda = 0.08$. Depending on whether $(S_{ij}, S_{ik})$ are interior or boundary states, the ratio evaluates (i) the bivariate Gaussian copula density ratio for continuous-continuous pairs, (ii) conditional univariate normal tail probabilities for continuous-discrete pairs, or (iii) bivariate normal orthant probabilities via 12-point Gauss-Legendre quadrature for discrete-discrete pairs.

**Chunked four-state joint decoding and complexity.** At generation time, a scalar loading strength $\gamma \ge 0$ rescales $W \leftarrow \gamma W$ prior to row normalization, selected on the internal validation split against an internal fixed panel of 180 window pairs and internal miLISI ($\gamma = 1.5$ for Liu2023). For each cell $i$, we draw one shared factor vector $\eta_i \sim \mathcal{N}(0, I_r)$ and decode windows in memory-bounded chunks:

$$
g_{ij} = U_j^\top \eta_i + \sqrt{1 - \|U_j\|_2^2}\,\xi_{ij}, \qquad u_{ij} = \Phi(g_{ij}),
$$

with $\xi_{ij} \sim \mathcal{N}(0, 1)$. Inverting $u_{ij}$ through the conditional finite-value ZOIB CDF yields exact 1 if $u_{ij} \le \tilde{\pi}_{ij}^{(1)}$, exact 0 if $u_{ij} \ge 1 - \tilde{\pi}_{ij}^{(2)}$, and $1 - F_{\mathrm{Beta}}^{-1}((u_{ij} - \tilde{\pi}_{ij}^{(1)})/\tilde{\pi}_{ij}^{(3)}; \alpha_{ij}, \beta_{ij})$ otherwise. Finally, binary missingness masks are drawn independently as $M_{ij} \sim \mathrm{Bernoulli}(\pi_{ij}^{(0)})$ and applied to mask unobserved entries as `NaN`. Compared with dense Gaussian copulas that require $O(M^2)$ storage and $O(M^3)$ Cholesky factorization (553.4 GiB in double precision at $M = 272{,}544$), simDNAm stores $U$ in $O(Mr)$ memory (34.3 MiB at $r = 32$), encodes blocks in $O((M/B)Ld + L^2 d)$ time, and samples correlated full-genome profiles in $O(Mr)$ operations per cell.

---

## 3. Experiments

### 3.1 Experimental Setup

**Cohorts and splits.** We evaluate simDNAm on three public brain single-nucleus DNA methylation atlases spanning two mammalian species and five split configurations (Appendix A). **Liu2023** (Liu et al., 2023; adult mouse brain, 5 GEO datasets, $M = 272{,}544$ mm10 10 kb windows) provides a primary cell-level 80/20 stratified split (4,675 training and 1,169 held-out cells across 22 subclasses) and two strict whole-sample holdouts retrained from scratch after excluding complete biological samples: `10C_190411` (4,620/1,224 cells, 20 subclasses) and `12B_190314` (4,738/1,106 cells, 19 subclasses). **Liu2021** (Liu et al., 2021; mouse brain, 3 GEO datasets, $M = 272{,}544$) provides 2,092 training and 533 held-out cells across 41 subclasses. **Tian2023** (Tian et al., 2023; human brain, 3 GEO datasets, $M = 308{,}814$ hg38 10 kb windows) provides 6,054 training and 1,523 held-out cells across 73 subclasses. All preprocessing, model parameters, checkpoints, and copula strengths were selected strictly on internal training splits (90/10 fit/validation) without access to held-out cells or held-out samples. At generation time, every simulator receives only target subclass quotas and the native window axis.

**Baselines.** We compare against six full-window baselines fitted on identical training splits and subclass quotas: **Independent ZOIB** (per-subclass, per-window zero-and-one-inflated Beta without cross-window coupling), **PCA-GMM** (shared training PCA with per-subclass Gaussian mixtures), **Standard VAE** (subclass-conditioned dense 32-D VAE with MSE loss on median-imputed matrices), **Standard Latent Diffusion** (dense VAE plus latent denoiser), and two chromatin-accessibility simulators, **simATAC** (Navidi et al., 2021) and **simCAS** (Li et al., 2023), run via official implementations. Because dense copula methods cannot operate at $M \approx 3 \times 10^5$, we additionally evaluate **scDesign3** (Song et al., 2024) on nested 2,048–16,384 window subsets (Section 3.5 and Appendix D).

**Metrics.** We evaluate five complementary axes: (1) **Marginal fidelity**: subclass-weighted 1-Wasserstein distance (1-WD), window-mean Pearson correlation, and pooled **endpoint proportion error** $|\hat{p}_0 - p_0| + |\hat{p}_1 - p_1|$ (in percentage points, pp) over finite entries. (2) **Missingness fidelity**: cell-level missingness 1-WD (pp) and window-level missingness Spearman $\rho$. (3) **Short-range co-methylation (A2 error)**: within-subclass signed Pearson correlations across five intrachromosomal distance bins (10 kb to 2 Mb) after subtracting each method's 5–10 Mb background, scored by macro-MAE against held-out real cells over common unimputed pairs (excluding all 180 internal tuning pairs), with uncertainty from 3,000 paired autosome resamples. (4) **Population geometry**: equal-subclass median integration LISI (miLISI $\in [1, 2]$) (Korsunsky et al., 2019) in a shared 50-D PCA space fitted strictly on real training cells. (5) **Downstream utility**: ground-truth DMR spike-in directional recall and empirical FDR under two-sided Welch tests (Welch, 1947) with Benjamini-Hochberg correction ($q \le 0.05$) (Benjamini & Hochberg, 1995), unsupervised Leiden clustering ARI (Traag et al., 2019), and synthetic-to-real label transfer macro-F1.

### 3.2 Genome-Scale Multi-Axis Fidelity

**Table 1.** Full-window fidelity on the primary Liu2023 mouse brain holdout (1,169 held-out cells, 22 subclasses, 272,544 native 10 kb windows). Best value per column in **bold**.

| Method | 1-WD ($\downarrow$) | Pearson ($\uparrow$) | Endpoint Err. (pp, $\downarrow$) | Miss. 1-WD (pp, $\downarrow$) | A2 Co-Meth. ($\downarrow$) | miLISI ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| simATAC | 0.5949 | 0.3924 | 57.297 | 20.09 | 0.00496 | 1.162 |
| simCAS | 0.8625 | 0.6066 | 64.385 | 20.09 | 0.00617 | 1.576 |
| Standard VAE | 0.6968 | 0.3751 | 81.004 | 20.09 | 0.00792 | 1.000 |
| Standard Latent Diff. | 0.1404 | 0.8815 | 53.900 | 20.09 | 0.01095 | 1.245 |
| PCA-GMM | 0.1302 | **0.8900** | 52.628 | 20.09 | 0.10170 | **1.859** |
| Independent ZOIB | 0.0459 | 0.8733 | 6.420 | 20.09 | 0.00490 | 1.451 |
| **simDNAm (ours)** | **0.0438** | 0.8877 | **0.705** | **0.95** | **0.00282** | 1.803 |

![Figure 2. Cell-level missingness and short-range co-methylation on Liu2023.](paper_assets/Liu2023_Missingness_and_A2.png)

**Figure 2.** Cell-level missingness and distance-stratified short-range co-methylation on held-out Liu2023 nuclei. **Left:** Empirical CDF of missing window proportion per cell; simDNAm tracks held-out real nuclei (1-WD = 0.95 pp), whereas baselines output complete matrices (0% missingness). **Right:** Mean within-subclass Pearson correlation across five intrachromosomal distance strata after subtracting each method's 5–10 Mb background, averaged across the three largest subclasses ($n = 254, 216, 196$).

**Primary mouse brain benchmark.** Table 1 shows that simDNAm is the only generator achieving high fidelity across all four structural axes simultaneously on Liu2023. Continuous and neural baselines collapse exact methylation boundaries, incurring endpoint errors of 52.63–81.00 pp. Independent ZOIB reduces endpoint error to 6.42 pp but omits missingness (20.09 pp error) and loses cross-window structure (miLISI 1.451, A2 error 0.00490). Conversely, PCA-GMM achieves the highest PCA-space mixing (miLISI 1.859) and window-mean Pearson (0.8900), yet severely distorts marginals (52.63 pp endpoint error, 0.1302 1-WD) and over-correlates local windows (A2 error 0.10170).

By decoupling four-state decoding from low-rank dependence, simDNAm reduces endpoint error to 0.705 pp (a 9.1$\times$ reduction over Independent ZOIB and $>74\times$ over continuous models), achieves the lowest marginal 1-WD (0.0438), and matches both overall missingness (20.68% vs. 20.09% real) and single-cell missingness heterogeneity (cell-level 1-WD 0.95 pp, window-level Spearman $\rho = 0.979$; Figure 2 left). On short-range co-methylation (Figure 2 right), simDNAm lowers A2 error by 42.5% relative to Independent ZOIB (0.00282 vs. 0.00490; equal-sized independent real reference 0.00195; 95% paired 19-autosome bootstrap interval for Independent ZOIB minus simDNAm: $[-0.00002, 0.00357]$, with simDNAm lower in 97.4% of resamples), while reaching high global mixing (miLISI 1.803). Raw 5–10 Mb background correlation is 0.00608 in simDNAm versus 0.00223 in real cells, yielding background-subtracted 10 kb excess correlations of 0.00437 versus 0.00731.

![Figure 3. Cross-cohort fidelity across Liu2021, Liu2023, and Tian2023.](paper_assets/Cross_Cohort_Fidelity.png)

**Figure 3.** Multi-axis fidelity across three independently fitted brain atlases spanning mouse (Liu2021, 41 subclasses, 18.0% missingness; Liu2023, 22 subclasses, 20.1% missingness) and human (Tian2023, 73 subclasses, 36.4% missingness) genomes.

**Generalization across mouse and human cohorts.** Independently fitting all models on Liu2021 (mouse, 41 subclasses, 18.02% missingness) and Tian2023 (human, 73 subclasses, 308,814 windows, 36.36% missingness) confirms consistent multi-axis behavior across a 3.3$\times$ increase in subclass count and a doubling of missingness (Figure 3; full tables in Appendix C). Across all three cohorts, simDNAm keeps endpoint error below 1 pp (0.136 pp in Liu2021, 0.705 pp in Liu2023, 0.326 pp in Tian2023), compared with 5.940–8.271 pp for Independent ZOIB and 48.657–74.783 pp for PCA-GMM and Standard Latent Diffusion. simDNAm tracks cohort missingness (18.18% vs. 18.02% in Liu2021; 35.60% vs. 36.36% in Tian2023), cell-level missingness 1-WD (0.664, 0.950, and 1.308 pp), window-level missingness Spearman $\rho$ (0.936–0.987), and strong population mixing (miLISI 1.893, 1.803, and 1.831).

As expected for a parametric marginal estimator, Independent ZOIB attains slightly lower marginal 1-WD on Liu2021 (0.0714 vs. 0.0742) and Tian2023 (0.0616 vs. 0.0650), and PCA-GMM attains higher miLISI (1.919 and 1.888) at the cost of 48.7–69.6 pp endpoint error. On Liu2021 short-range co-methylation (one subclass with $\ge 100$ held-out cells, $n = 148$), simDNAm lowers A2 error by 67.4% relative to Independent ZOIB (0.00222 vs. 0.00679; 95% paired chromosome interval $[-0.00039, 0.00695]$). Because Tian2023 has no subclass with $\ge 100$ held-out cells, we also ran a sensitivity analysis at a 50-cell threshold (three subclasses, $n = 95, 95, 92$); under this higher-variance, 36% missingness regime, simDNAm and Independent ZOIB yield nearly identical A2 errors (0.00267 vs. 0.00264; 22-autosome 95% CI $[-0.00297, 0.00197]$), both below the independent-real noise floor (0.00380).

### 3.3 Component Ablations and Whole-Sample Generalization

![Figure 4. Paired component ablations on Liu2023.](paper_assets/Liu2023_Paired_Ablations.png)

**Figure 4.** Paired component ablations on the primary Liu2023 cell-level split across three matched generation seeds (42–44). Thin lines connect identical random seeds; large markers show 3-seed means.

**Table 2.** Component ablations on the Liu2023 cell-level split (3-seed mean $\pm$ SD) and two strict whole-sample holdouts retrained from scratch (`10C_190411`: 3-seed mean; `12B_190314`: seed 42).

| Split | Variant | 1-WD ($\downarrow$) | Endpoint Err. (pp, $\downarrow$) | A2 Co-Meth. ($\downarrow$) | miLISI ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Liu2023 cell holdout | Full simDNAm (DiT prior) | 0.0438 $\pm$ 0.0001 | 0.629 $\pm$ 0.085 | 0.00254 $\pm$ 0.00040 | 1.814 $\pm$ 0.004 |
| Liu2023 cell holdout | w/o Copula ($\gamma = 0$) | 0.0439 $\pm$ 0.0000 | 0.583 $\pm$ 0.117 | 0.00467 $\pm$ 0.00036 | 1.555 $\pm$ 0.002 |
| Liu2023 cell holdout | Gaussian latent prior | 0.0436 $\pm$ 0.0001 | 0.636 $\pm$ 0.117 | 0.00239 $\pm$ 0.00010 | 1.819 $\pm$ 0.006 |
| Liu2023 cell holdout | w/o Endpoint masses | 0.1707 $\pm$ 0.0006 | 56.716 $\pm$ 0.000 | 0.00229 $\pm$ 0.00036 | 1.043 $\pm$ 0.002 |
| `10C_190411` sample holdout | Full simDNAm | – | 2.942 | 0.00280 | 1.720 |
| `10C_190411` sample holdout | w/o Copula ($\gamma = 0$) | – | 2.977 | 0.00418 | 1.495 |
| `10C_190411` sample holdout | w/o Endpoint masses | – | 59.114 | 0.00298 | 1.039 |
| `12B_190314` sample holdout | Full simDNAm | – | 1.098 | 0.00246 | 1.789 |
| `12B_190314` sample holdout | w/o Copula ($\gamma = 0$) | – | 1.167 | 0.00291 | 1.616 |
| `12B_190314` sample holdout | w/o Endpoint masses | – | 58.034 | 0.00205 | 1.034 |

To attribute fidelity gains cleanly to individual architectural choices, we performed paired ablations across three matched generation seeds (42–44) on the Liu2023 checkpoint (Figure 4, Table 2). Three mechanisms emerge:

- **Endpoint masses.** Replacing four-state decoding with continuous Beta decoding (retaining missingness) inflates endpoint error from 0.629 to 56.716 pp, degrades marginal 1-WD nearly fourfold (0.0438 $\to$ 0.1707), and collapses PCA-space mixing (miLISI 1.814 $\to$ 1.043).
- **Low-rank copula.** Disabling the copula ($\gamma = 0$) leaves single-window marginals intact (0.0439 1-WD, 0.583 pp endpoint error) but increases A2 co-methylation error by 83.9% (0.00254 $\to$ 0.00467) and reduces miLISI from 1.814 to 1.555 across every seed.
- **Latent prior.** Replacing the 50-step DDIM DiT prior with a simple moment-matched per-subclass Gaussian latent prior achieves nearly identical scores across all axes: marginal 1-WD 0.0436 vs. 0.0438, endpoint error 0.636 vs. 0.629 pp, A2 error 0.00239 vs. 0.00254, and miLISI 1.819 vs. 1.814. Once the Perceiver VAE and empirical-Bayes residual table capture subclass-specific marginal structure, within-subclass latent tokens are well approximated by a unimodal Gaussian, allowing practitioners to omit iterative diffusion sampling when conditioning purely on discrete subclass labels.

**Generalization to unseen biological samples.** To test whether these gains persist beyond cell-level splitting, we retrained simDNAm from scratch on two strict whole-sample holdouts of Liu2023 (Table 2). On held-out sample `10C_190411` (1,224 cells, 20 subclasses; three paired seeds), disabling the copula degrades A2 error in every seed (mean 0.00280 $\to$ 0.00418) and drops miLISI from 1.720 to 1.495, while removing endpoint masses raises endpoint error from 2.942 to 59.114 pp (overall missingness 18.44%–18.75%, cell-level 1-WD 2.55–2.86 pp). On the second independent whole-sample retrain, `12B_190314` (1,106 cells, 19 subclasses; seed 42), disabling the copula again worsens A2 (0.00246 $\to$ 0.00291) and miLISI (1.789 $\to$ 1.616), removing endpoint masses inflates endpoint error from 1.098 to 58.034 pp, and simulated missingness tracks the held-out sample (19.90% vs. 21.56%). On `12B_190314`, Independent ZOIB achieves a similar A2 (0.00235) but exhibits 5$\times$ higher endpoint error (5.491 pp) and lower miLISI (1.458).

### 3.4 Downstream Statistical Calibration: DMR Power and Label Transfer

![Figure 5. Independent DMR spike-in calibration across four validation settings.](paper_assets/DMR_Independent_Validation.png)

**Figure 5.** Differential methylation region (DMR) spike-in calibration across two whole-sample holdouts (`10C_190411`, `12B_190314`) and two independent cohorts (Liu2021, Tian2023). Each point summarizes five randomized splits per eligible subclass under two-sided Welch tests with BH correction ($q \le 0.05$, dashed line).

**DMR power and FDR calibration.** A primary practical use of methylome simulators is benchmarking differential methylation callers under known effect sizes. We injected directional shifts of 0, 0.3, 0.6, and 1.0 pooled standard deviations into 5% of common testable windows across five randomized balanced splits per eligible subclass, evaluating directional recall and empirical FDR under two-sided Welch tests with Benjamini-Hochberg control ($q \le 0.05$).

On the primary Liu2023 split at 0.6 SD, simDNAm closely matches held-out real directional recall (0.813 vs. 0.811) and empirical FDR (0.037 vs. 0.031), whereas Independent ZOIB (0.907) and Standard Latent Diffusion (0.915) inflate recall by roughly 10 pp and PCA-GMM inflates FDR to 0.074. Extending the evaluation across four independent validation settings (`10C_190411`, `12B_190314`, Liu2021, and Tian2023; Figure 5), the calibration advantage grows substantially under higher missingness:

- At 0.6 SD, simDNAm matches real directional recall within 0.6–2.8 pp across all four settings (0.896 vs. 0.868 in `10C_190411`; 0.858 vs. 0.839 in `12B_190314`; 0.279 vs. 0.273 in Liu2021; 0.054 vs. 0.061 in Tian2023) and matches real empirical FDR within 0.48 pp. In high-missingness human Tian2023 data, omitting missingness causes Independent ZOIB (0.282) and PCA-GMM (0.269) to overestimate statistical power by more than 4$\times$ (+21–22 pp).
- Under the zero-effect null (0 SD), neither held-out real data nor simDNAm produces false discoveries in any cohort, whereas PCA-GMM yields discoveries in 6.7%–13.3% of splits across all five settings.
- At the weak 0.3 SD shift, where real discovery rates are sparse ($<4\%$), simDNAm maintains empirical FDR at or below the nominal 0.05 level in all four validation settings (0.046 vs. 0.015 real in `10C_190411`, 0.024 vs. 0.014 in `12B_190314`, 0.025 vs. 0.000 in Liu2021, and 0.000 vs. 0.000 with zero simulated discoveries in Tian2023; 0.056 vs. 0.003 on primary Liu2023).

Modeling realistic per-cell missingness directly determines effective per-window sample sizes, explaining why missingness-aware generation is essential for unbiased power curves.

**Clustering realism and label-transfer dispersion diagnostics.** Downstream classifiers and clustering algorithms can give misleading rankings when a simulator collapses within-subclass variance. On primary Liu2023 unsupervised Leiden clustering (10,000 high-variance windows, 3 seeds), simDNAm closely reproduces held-out real clustering difficulty (ARI 0.564 vs. 0.514 real), whereas Independent ZOIB (0.790) and Standard Latent Diffusion (0.855) produce artificially separable clusters.

The same under-dispersion mechanism governs synthetic-to-real label transfer. Training a distance-weighted 30-nearest-neighbor classifier on subclass-quota-matched cells and testing on 1,224 real `10C_190411` cells yields macro-F1 of 0.5221 for real training draws, 0.5844 for simDNAm, 0.5836 for PCA-GMM, and 0.6273 for Independent ZOIB (with an identical ordering on `12B_190314`: 0.5693 real, 0.6363 simDNAm, 0.6740 Independent ZOIB). Diagnostic analysis of the shared PCA space clarifies why Independent ZOIB exceeds even real training data: its mean within-subclass covariance trace is 34.9 (Fisher separation ratio 6.42), compared with 88.2 (2.72) for simDNAm and 187.1 (1.30) for real cells. Furthermore, overlaying real donor missingness masks onto Independent ZOIB lowers its kNN macro-F1 from 0.6273 to 0.5952, and switching to L2-regularized logistic regression reverses the top rank to PCA-GMM (0.7544 vs. 0.7489 for Independent ZOIB). Raw transfer accuracy therefore rewards variance collapse and complete-data artifacts rather than distributional fidelity (Table 4).

**Table 4.** Downstream Leiden clustering ARI (primary Liu2023) and synthetic-to-real label-transfer dispersion diagnostics on whole-sample holdout `10C_190411` (1,224 real test cells).

| Training Source | Leiden ARI | Within Trace | Fisher Ratio | 30-NN F1 | 30-NN F1 (+Mask) | Logistic F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Size-matched real | 0.514 | 187.1 | 1.30 | 0.5221 | 0.5221 | 0.7251 |
| **simDNAm (ours)** | 0.564 | 88.2 | 2.72 | 0.5844 | 0.5844 | 0.6966 |
| Independent ZOIB | 0.790 | 34.9 | 6.42 | 0.6273 | 0.5952 | 0.7489 |
| PCA-GMM | 0.641 | 35.2 | 6.35 | 0.5836 | 0.5519 | 0.7544 |

### 3.5 Computational Scalability

![Figure 6. Single-GPU generation time and copula microbenchmark.](paper_assets/Generation_and_Copula_Timing.png)

**Figure 6.** Single-GPU generation and low-rank copula scalability on one NVIDIA RTX PRO 5000 (8 CPU threads). **Left:** End-to-end wall-clock generation time across three cohorts (3-run medians and min–max bars). **Right:** Steady-state copula sampling time per 128-cell batch comparing rank-32 factorization against explicit dense Cholesky.

Following two-axis scaling protocols from single-cell simulation benchmarks (Cao et al., 2021; Crowell et al., 2023; Zhang et al., 2024), we benchmarked end-to-end training, generation, and copula microbenchmarks on a single NVIDIA RTX PRO 5000 GPU with 8 CPU threads (Figure 6).

**Single-GPU training and generation.** End-to-end training from scratch (VAE, DiT, copula fitting, and strength selection) finishes in 187.0 s on Liu2021 (4.3 GiB peak reserved GPU memory), 414.7 s on Liu2023 (9.8 GiB), and 458.2 s on Tian2023 (11.5 GiB). Generating full held-out cohorts across all native windows (50-step DDIM, rank-32 copula) requires median end-to-end wall times of 36.45 s for 533 cells (Liu2021), 67.13 s for 1,169 cells (Liu2023), and 71.07 s for 1,523 cells (Tian2023), achieving 14.6–21.4 cells/s while keeping peak reserved GPU memory under 1 GiB (588–976 MiB) and host RSS within 2.50–4.13 GiB. Joint four-state decoding accounts for 80.6%–85.5% of inference wall time; cutting DDIM from 50 to 10 steps reduces latent sampling from 2.68 to 0.67 s on 512 cells with nearly identical A2 error (0.00337–0.00350).

**Low-rank copula accuracy and scaling.** Under matched loadings, our rank-32 copula matches an explicit dense Cholesky implementation to a maximum absolute correlation difference of $8.51 \times 10^{-7}$. At 8,192 windows (128 cells/batch), dense Cholesky is 2.95$\times$ slower (0.590 vs. 0.200 ms) and uses 9.4$\times$ more peak GPU memory (547.3 vs. 58.0 MiB). Across all 272,544 native windows, rank-32 copula sampling takes 2.41 ms per 128-cell batch and stores 34.3 MiB of parameters, whereas a single dense single-precision factor requires 276.7 GiB. By comparison, on a 4,096-window CPU benchmark, scDesign3 (Gaussian proportion adapter) takes 234.5 s and 4.84 GiB RSS to fit and sample, with 49.0% of values falling outside $[0, 1]$; at 16,384 windows it hits our 900 s time limit at 27.30 GiB RSS. On a 2,048-window binarized panel (120.2 s CPU), scDesign3 achieves slightly lower binary pairwise Pearson MAE (0.0890 vs. 0.1005 for projected simDNAm) but lower PCA mixing (miLISI 1.050 vs. 1.909).

---

## 4. Related Work

**Single-cell omics simulators.** Single-cell simulation has largely focused on scRNA-seq count matrices (Cao et al., 2021; Crowell et al., 2023) and chromatin accessibility assays such as simATAC (Navidi et al., 2021) and simCAS (Li et al., 2023), which model discrete read counts or continuous accessibility scores without distinguishing missing coverage from observed zeros. scDesign3 (Song et al., 2024) unifies statistical simulation across multimodal and spatial omics using generalized additive marginals and Gaussian copulas, including a small-panel joint RNA and methylation demonstration, but dense covariance estimation limits its direct application to $M \approx 3 \times 10^5$ native genomic windows. simDNAm addresses both the four-state observation geometry and the $O(M^2)$ scalability bottleneck simultaneously.

**Deep generative models for structured biological data.** Variational autoencoders (Kingma & Welling, 2014) and diffusion transformers (Peebles & Xie, 2023; Song et al., 2021) are widely used for high-dimensional synthesis, while Perceiver architectures (Jaegle et al., 2021) compress long inputs into fixed-size latent token arrays with sub-quadratic encoder complexity. Applying dense VAEs or latent diffusion directly to median-imputed methylation matrices erases missingness and collapses boundary mass at 0 and 1, as our baselines confirm. Pairing Perceiver compression with an explicit four-state ZOIB likelihood and an empirical-Bayes residual decoder resolves this mismatch. Our paired ablation further shows that under discrete subclass conditioning, the four-state decoder and low-rank copula account for the fidelity gains without requiring iterative latent diffusion.

**Scalable Gaussian copulas.** Gaussian copulas separate flexible marginal distributions from joint correlation structure, making them natural for mixed discrete-continuous biological matrices. Standard implementations require $O(M^2)$ storage and $O(M^3)$ Cholesky factorization, preventing native genome-scale use. By combining randomized subspace initialization, row-normalized low-rank loadings, and mixed continuous-discrete pairwise likelihood with Gauss-Legendre quadrature, simDNAm retains exact unit-variance Gaussian copula marginals in $O(Mr)$ time and memory.

---

## 5. Scope, Limitations, and Conclusion

**Scope and limitations.** Four boundaries characterize our current formulation and point to concrete directions for future work. First, simDNAm operates on fixed 10 kb window matrices and is fitted independently per cohort. Cross-study generalization across unseen sequencing centers, donors, and variable-resolution genomic bins remains to be evaluated. Second, binary missingness masks are sampled independently across windows conditional on decoded probabilities, which reproduces marginal cell- and window-level missingness closely while understating spatial adjacency correlation of missingness (median adjacent-window within-cell correlation 0.217 in simDNAm vs. 0.310 in real Liu2023 nuclei). Incorporating a low-rank copula or Markov structure on observation masks is a direct extension. Third, while the rank-32 copula improves short-range mouse co-methylation, its global low-rank factors introduce elevated long-range background correlation at 5–10 Mb (0.00548 raw Pearson vs. 0.00035 with $\gamma = 0$, compared with 0.00223 real) while partially attenuating 10 kb excess correlation (0.00437 vs. 0.00731 real). Banded or spatially localized factor priors could sharpen this distance decay. Fourth, DMR calibration at weak effect sizes (0.3 SD) and for non-Welch differential callers warrants setting-specific evaluation, and higher-cell-count human subclasses are needed to resolve short-range copula gains in human methylomes.

**Conclusion.** We introduced simDNAm, a genome-scale conditional generative framework for single-cell DNA methylation that unifies mask-aware Perceiver encoding, four-state zero-and-one-inflated Beta decoding, and a linear-memory rank-32 Gaussian copula trained via mixed continuous-discrete pairwise likelihood. Across three mouse and human brain atlases and two whole-sample holdouts, simDNAm simultaneously preserves exact boundary masses, cell-level missingness, population mixing, local mouse co-methylation, and moderate-effect DMR power calibration while running on a single GPU in roughly one minute. More broadly, our ablations and dispersion diagnostics illustrate two general lessons for high-dimensional scientific generative modeling: matching the exact observation geometry and dependence structure matters far more than latent-prior complexity, and realistic missingness and within-class variance are essential for trustworthy downstream statistical benchmarks.

---

## Impact Statement

This paper presents a generative modeling framework for simulating single-cell DNA methylation matrices using publicly available, de-identified mouse and human brain epigenomic atlases. By enabling controlled synthetic benchmarking of clustering, annotation, and differential methylation methods without sharing raw individual-level sequencing reads, the work supports reproducible computational genomics. As with any synthetic biological data generator, generated profiles should be used for methodological benchmarking and power analysis rather than substituted for experimental measurements in clinical or diagnostic decisions.

*(Complete Appendices A–D, extended tables, and BibTeX references are included in [`icml2027/main.tex`](../icml2027/main.tex) and [`icml2027/references.bib`](../icml2027/references.bib).)*
