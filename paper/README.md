# WEU preprint

Weight Emission Unit: one operator in which an ANN side learns the FFN weight
blocks and an SNN side decides, in discrete time, whether each block is emitted
for the current token. The target firing ratio is pinned by a proportional
controller outside the gradient system, so the emission ratio acts as a runtime
bandwidth knob.

## Layout

- `en/main.tex`: English manuscript (the submission version).
- `weu_preprint_zh.md`: Chinese manuscript in Markdown.
- `zh/main.tex`, `zh/main.pdf`: Chinese LaTeX build generated from the Markdown
  by `md2tex_zh.py` (XeLaTeX, ctexart).
- `figs/en/`, `figs/zh/`: all 11 figures per language, rendered at 300 DPI.
  Both manuscripts reference these folders; there is no duplicate figure copy.
- `make_figs.py`: regenerates every figure from run artifacts and
  `data_1p5b.json`.
- `md2tex_zh.py`: Markdown-to-LaTeX converter for the Chinese build.
- `data_1p5b.json`: 1.5B three-arm curves used by figure 11 (small, tracked).

## Rebuilding the figures

```powershell
python make_figs.py
```

The script reads per-run `metrics.jsonl`, `report.json` and `summary.json`
files from `../runs/`. That tree holds about 22 GB of raw training artifacts
and is not included in the repository. The committed figures are the exact
outputs used in the paper; the small aggregate `data_1p5b.json` is tracked, and
the `summary.json` files needed for the batch-routing figure can be provided on
request.

## Building the PDFs

English: any standard LaTeX toolchain works; the project uses only standard
packages plus `amsmath`, `booktabs`, `graphicx` and `hyperref`.

Chinese (requires XeLaTeX with ctex/xeCJK and SimSun/SimHei fonts):

```powershell
python md2tex_zh.py
cd zh
.\build.bat
```

`build.bat` runs XeLaTeX twice to settle citations and cross-references and
requires `xelatex` on `PATH` (TeX Live or MiKTeX with ctex/xeCJK installed).

## arXiv submission package

`arxiv/` is a self-contained copy of the English manuscript ready to upload.
It contains `main.tex` and all 11 figures under `figs/`, with figure paths
rewritten from `../figs/en/` to `figs/` so the archive compiles on its own.
The only difference from `en/main.tex` is a short generative-AI use statement
in the Acknowledgments, added because arXiv requires authors to take explicit
responsibility for assisted content. The built `arxiv/main.pdf` is 19 pages.
Upload `arxiv/` as a `.tar.gz` (or select the files through the arXiv submit
form), not the whole `paper/` tree.

## License and citation

Code in this repository is MIT licensed (see `../LICENSE`). The manuscripts
and figures are released under CC BY 4.0. Cite the paper through `../CITATION.cff`;
fill in the arXiv ID and Zenodo DOI there after publication.

## Reproducibility map

The code paths listed in the paper's Reproducibility section all exist in the
parent repository:

- operator: `src/ganglion/weu.py`
- real-model training and evaluation: `scripts/train_weu_real.py`,
  `scripts/eval_weu_real.py`, `scripts/run_weu_*.py`
- speed benchmarks: `scripts/bench_weu_*.py`, `scripts/bench_weu_c/`
- native library: `weu-core/native/weu.c`, `weu-core/python/weu/`,
  `weu-core/tests/test_against_torch.py`

The C kernels are cross-validated against a torch reference with a relative
error of 4.2e-8.
