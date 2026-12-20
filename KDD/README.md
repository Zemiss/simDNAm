# simDNAm · KDD 2027 AI for Sciences 第二轮

[英文 PDF](main.pdf) · [LaTeX 入口](main.tex) · [实验复现](../experiments/kdd/README.md) · [原始结果](../experiments/kdd/results/) · [分析汇总](../experiments/kdd/summary/) · [实验记录](../experiments/kdd/进度.md) · [区域机制实验](../experiments/kdd/区域机制协议.md) · [独立评审](评审记录.md)

## 投稿状态

当前文件是内部稿，不能直接提交。两份旧稿均为匿名稿，作者顺序、单位和邮箱由作者后续提供。确认后在本目录添加 `authors.tex`，使用 ACM 的 `\author`、`\affiliation`、`\institution`、`\city`、`\country` 和 `\email` 命令。请完整列出实际贡献者，确认授权、数据使用和伦理陈述，按实际审核情况更新生成式 AI 披露。补署名后重新检查分页。稿件没有提交至 OpenReview。

核对依据为 [KDD 2027 AI for Sciences 第二轮官方 CFP](https://kdd2027.kdd.org/ai4sciences-track-call-for-papers/)。该轮采用单盲，作者和单位必须出现在 PDF，不能匿名提交。仅收长文，英文 ACM 双栏、最多 8 页正文，正文须包含局限与伦理，参考文献随后，附录可选且格式相同。摘要截止为 2027 年 1 月 18 日 AoE，全文截止为 1 月 25 日 AoE，摘要截止时作者名单和顺序锁定。作者需检查 OpenReview 档案、审稿人提名、并投与原创性、利益冲突以及域内专业贡献。官方鼓励领域合作，本稿未虚构合作或审批。

## 编译

在项目根目录运行下列命令。只需编译论文时可直接运行下列 latexmk 命令，依赖 TeX Live 的 acmart、TikZ、BibTeX 和 latexmk。

```bash
conda activate simscDNAm
python experiments/kdd/analysis.py
python experiments/kdd/plot.py
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error KDD/main.tex
python experiments/kdd/verify.py
```

表格由 CSV 自动生成。四张结果图使用矢量 PDF，方法流程图以 TikZ 编写。正文的模型、实验、应用和讨论分别在 main.tex、experiments.tex 与 mechanism.tex、application.tex 与 regional.tex、discussion.tex，补充材料在 appendix.tex。附录聚类和标签迁移是归档的旧模型结果。

## 交付与完整性

同目录的 `simDNAm-KDD-reproduction.zip` 包含本稿、模型入口、划分索引、脚本、逐次实验结果与汇总。解压后从根目录按上面的顺序运行。压缩包根目录的 SHA256SUMS 列出每个文件的 SHA-256。训练数据和大模型文件仍需原有授权访问，路径和依赖见实验复现说明。主文和附录共 14 页，正文 8 页，含 5 幅图和 13 张表。ACM 的 BibTeX 样式对少数会议缺出版地和出版社、文章号缺页数字段发出提示，未猜填缺失元数据。PDF 中 15 条文献均有对应的 DOI 或来源链接。

## 原稿和评审

- [根目录 ICML 原稿完整备份](icml2027-cd109b6.zip)保留 cd109b6 下 37 个文件，解压到项目根目录即可恢复原路径。另一个[本地条件高斯版本](../docs/icml2027_submission/source/main.tex)保持原样。
- [旧匿名 KDD 模板](template-original.zip)保留迁移前的模板。现稿采用 `sigconf,review`，没有开启匿名选项。
- [内部评审记录](评审记录.md)区分稿件评审与投稿资格。任何内部打分都不能预测或保证会议决定。