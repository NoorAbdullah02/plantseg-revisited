# Revisiting the PlantSeg Benchmark

A leakage-free protocol and a single-disease prior for in-the-wild multiclass plant disease segmentation,
built on [PlantSeg v7](https://zenodo.org/records/17719108) (7,774 field images, 115 diseases, 34 crops).

**Paper:** [`paper/latex/main.pdf`](paper/latex/main.pdf) (LaTeX source in [`paper/latex/`](paper/latex/), or the complete
bundle as a single download: [`paper/plantseg-paper-latex.zip`](paper/plantseg-paper-latex.zip)) — submission draft for
*Computers and Electronics in Agriculture*.

## Headline result

| | mIoU | mAcc |
|---|---:|---:|
| Published best (ConvNeXt-L, Wei et al. 2026) | 46.24 | 59.97 |
| Our reproduced baseline (3 seeds, no TTA) | 45.97 ± 0.16 | 59.97 ± 0.87 |
| **Our proposed model (3 seeds, + TTA)** | **48.42 ± 0.33** | **62.63 ± 1.24** |

Locked, single-pass test evaluation; full tables in [`results/tables/paper_tables.md`](results/tables/paper_tables.md).

## What this project does

1. **Audits the PlantSeg v7 benchmark** — the official training config validates on the test split, 230 of 1,561
   test images (14.7%) duplicate a train/val image (some with conflicting labels), and 17 images are misaligned
   with their masks under a loader that ignores EXIF rotation. See
   [`results/audit/dataset_audit.md`](results/audit/dataset_audit.md).
2. **Re-establishes a leakage-free protocol**: validation-only model selection under a rule fixed before any test
   result is seen, a single locked test evaluation, three training seeds, and a duplicate-free test score.
3. **Adds a single-disease prior**: every PlantSeg mask contains exactly one disease, so we add a small image-level
   disease classification head and a pixel-relabelling rule at inference. It improves both mIoU and mAcc with
   statistical support, transfers to a second backbone, and the gain decomposes mostly into correcting disease
   identity rather than lesion localisation.
4. **Reports a corrected leaderboard, ablations, robustness, cross-dataset transfer (RiceSeg-5932), and
   explainability** (Seg-Grad-CAM) — see `docs/gap_analysis.md` for how this addresses gaps in prior PlantSeg papers.
5. **Decomposes the remaining error exactly**: by merging disease labels that differ only in host (116 → 71 classes)
   and by giving each model an oracle image-level disease label while keeping its own lesion mask, the +2.19 mIoU gain
   splits into +0.41 from better masks and +1.78 from better naming, host attribution costs the baseline 5.5 mIoU, and
   the masks themselves cap any naming fix at about 64 mIoU. See `docs/novelty_gap_analysis.md`.

## Repository layout

```
src/                 training, evaluation, model, loss, and dataset code
scripts/             audit, figure/table generation, orchestration (chain_*.sh)
configs/              YAML configs for every training run (A0-A5 ablations, B1-B3 corrected leaderboard)
tests/               pytest unit tests (metrics, data loader, model, losses)
results/
  audit/             dataset audit outputs (CSV/JSON) + dataset_audit.md
  final/             locked test-set results (test_commands.sh, plan.json, per-run metrics)
  tables/            paper_tables.md and all analysis CSVs
  figures/           every figure in the paper (PDF + PNG)
  statistics/        bootstrap comparison results
docs/
  research_plan.md     stage-by-stage plan
  research_log.md      full chronological log of every decision and result
  novelty_search.md    honest novelty assessment against prior work
  gap_analysis.md      gap-by-gap comparison with prior PlantSeg papers
  novelty_gap_analysis.md  reviewer-lens audit of this paper, novelty verdicts, ranked upgrade roadmap
  P1_hierarchical_plan.md  host-aware hierarchical decoding (A6): design, pre-declared rule, commands, success criteria
  SUBMISSION_READINESS.md  P1 review, every run still needed, and the pre-submission checklist
  literature_table.md  verified published numbers
paper/latex/         the paper itself (main.tex, references.bib, figures/, main.pdf)
```

Raw data (`dataset/`, not included — see below) and trained checkpoints (`checkpoints/`, excluded from version
control, ~57 GB) stay local.

## Reproducing

```bash
conda env create -n plantseg-q1 -f environment.yml   # or see requirements.lock.txt
conda activate plantseg-q1
```

Download PlantSeg v7 from [Zenodo](https://zenodo.org/records/17719108) (MD5 `9358a66dff88cdd15c4fe009763c40a3`)
and point `PLANTSEG_ROOT` / `--data_root` at the extracted folder.

| Step | Command |
|---|---|
| Dataset audit | `python scripts/audit_dataset.py && python scripts/audit_report.py` |
| Unit tests | `python -m pytest -q` (23 tests) |
| Train one config | `python -m src.trainers.train --config configs/full/A0_baseline.yaml [--resume]` |
| Validation sweep (+TTA) | `scripts/post_eval.sh A0_baseline_s0` |
| Final test (locked, run once) | `python -m src.evaluation.evaluate --ckpt <ckpt> --split test --fusion single --i_confirm_final_test` |
| Robustness | add `--corruption <name> --severity 1..5` to the evaluate command |
| Cross-dataset (RiceSeg) | `python -m src.evaluation.cross_dataset --ckpt <ckpt> --dataset riceseg` |
| Paired bootstrap | `python scripts/bootstrap_compare.py results/eval/A results/eval/B` |
| Seg-Grad-CAM figure | `python -m src.visualization.explain --ckpt <ckpt> --split test --out results/figures/explain/x` |
| Rebuild all paper figures/tables | `python scripts/make_figures.py && python scripts/make_tables.py` |
| Identity ceiling + host-merged taxonomy (saved outputs only) | `python scripts/analysis_ceiling_taxonomy.py` |
| Host-aware hierarchical model (P1) | `python -m src.trainers.train --config configs/full/A6_hierarchical.yaml` |

The `scripts/chain_*.sh` files are the exact orchestration used to produce every result in the paper, in order
(`chain_best.sh` → `chain_master4.sh` → `chain_final.sh` → `chain_cross.sh` → `chain_figs.sh` → `chain_bench.sh`).

### Building the paper

```bash
cd paper/latex
tectonic main.tex   # or: pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Status

All experiments are complete (locked test results, corrected leaderboard, robustness, cross-dataset, figures, and
tables). The paper draft needs: final author list and affiliations, acknowledgements, and a venue decision. See
[`docs/research_log.md`](docs/research_log.md) for the complete, dated history of every decision made in this project.

## Data and licensing

- **PlantSeg v7**: see the [official release](https://zenodo.org/records/17719108) for its license; this repository
  does not redistribute the dataset, only the audit lists (duplicate/EXIF-affected image names) needed to reproduce
  our protocol.
- **RiceSeg-5932** and the underlying rice-leaf images (used for zero-shot cross-dataset transfer) are CC BY 4.0,
  from Mendeley Data.
- Code in this repository: see `LICENSE`.

## Citation

A citation entry will be added once the paper is published. In the meantime, please cite the repository URL and
commit hash.
