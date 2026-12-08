# Submission readiness: P1 review, every run still needed, and the pre-submission checklist

One file, three parts. Part A is the fresh-eyes review of the P1 change. Part B is **every command still worth
running** to make the paper as strong as it can be, in order, with cost and a stop/go rule for each. Part C is the
literal pre-submission checklist: the placeholders only you can fill, and what a reviewer will still flag.

## Next action (state as of 2026-12-08)

**COMPAG desk-rejected the manuscript** (no peer review; scope/novelty bar, not a technical objection) and offered
an Article Transfer Service transfer. The corresponding author accepted transfer to **Smart Agricultural
Technology** (ATECH-D-26-04817) — better scope fit than the other option offered, CiteScore 8.6 / IF 7.1, gold OA
only (APC USD 2,110 list price, but Bangladesh is Research4Life Group A, so the APC should be fully waived).
`main.tex`'s `\journal{}`, abstract, intro contributions, and conclusion were updated to foreground the three
deployment-facing checks (ATECH's scope is practical technology applications), and the keyword list was adjusted.

**Steps 1-5 (A6), 7, 8, and 9 are done.** A6 trained (3 seeds) and did not beat A1 on val (53.99 vs 54.69), so it is
a negative ablation per the pre-declared rule; the locked test set was never touched for it. The healthy-leaf
false-positive study, the calibration/selective-prediction study, and the severity-grading analysis are all done
(val/zero-shot/post-hoc-on-locked-predictions only, no new test-set inference) and written into the paper.

**Step 10 (ensemble distillation + 2 extra seeds) is IN PROGRESS**, launched as an unattended pipeline
(`paper/Step10_distill_extra_seeds_pipeline.ipynb`, same pattern as the earlier A6 pipeline): waits for the GPU,
precomputes TRAIN-split pseudo-labels from the existing 3-seed A1 ensemble, smoke-tests the new distillation
training path, then trains A0/A1 seed3+seed4 and the A1_distill student (~52 GPU-h total), evaluates once each on
the locked test set, and regenerates every table/figure. Not finished as of this writing — check
`logs/step10_pipeline.log` and `results/final/step10_pipeline_summary.json` for status.

**Part C placeholders remaining**: the `[TODO -- repository URL]` line (the corresponding author has said they
will provide this later, not now) and the account-level release actions below. CRediT, the generative-AI
declaration, and Acknowledgements are all filled in. A cover letter addressed to Smart Agricultural Technology's
editors is drafted at `paper/latex/cover_letter.txt`. Every number quoted in the abstract/intro/conclusion was
re-checked against `results/tables/paper_tables.md` and the underlying JSONs in this pass — all exact, no drift.

**ATECH Guide for Authors compliance pass (2026-12-08)**: the corresponding author supplied the official Guide for
Authors text directly (automated fetches of the ScienceDirect page were blocked). Three concrete gaps were found
and fixed: (1) the abstract was ~604 words against ATECH's hard 250-word limit — rewritten to 245 words, keeping
every previously fact-checked number and claim; (2) a required "Funding sources" declaration was entirely missing
— added with the guide's own no-funding boilerplate; (3) the AI-declaration section title was corrected to the
guide's exact required wording ("...in the manuscript preparation process", not "...in the writing process").
Two items are **not** fixable in `main.tex` and need the corresponding author's own portal action at submission:
the Declaration of Competing Interests must also be completed via Elsevier's separate online tool
(`declarations.elsevier.com`), which produces a Word document to upload; and a Graphical Abstract is "encouraged"
but not required — not created, since it wasn't requested.
PDF rebuilt (33 pages, 0 broken refs), pytest 31/31, humanize scan clean, zip rebuilt and MD5-verified against the
new PDF.

**Follow-up pass (2026-12-08, same day)**: the corresponding author confirmed no funding to report and that the
AI-declaration text (Claude used for writing help) is accurate as written. The Acknowledgements section was
**removed** — it only fit ATECH's narrow scope (individuals who helped with language/writing/proofreading), which
is already covered by the AI declaration, and there was no other individual to credit; PDF is now 32 pages, 0
broken refs, pytest still 31/31, zip rebuilt and MD5-verified again. The Competing Interests online-tool step
(`declarations.elsevier.com`) remains a portal action only the corresponding author can do — it needs their own
Elsevier EditorialManager login at submission time and produces a Word document to upload; it cannot be completed
from this repository.

Remaining:
- **Step 6** (loss-split sensitivity, 12 GPU-h): skipped for now. A6 already lost on the main go/no-go metric, so
  tuning a losing variant's hyperparameter is low expected value; only worth doing if a reviewer specifically asks
  about the 0.25/0.15 split.
- **Step 11** (release artifacts, no GPU, needed before submission): NOT done by the assistant. Making the
  repository public, hosting ~2.7 GB+ of model weights, and minting a Zenodo DOI snapshot are all account-level,
  public-facing actions that need the corresponding author's own action/credentials, not something to do
  autonomously.
- **ATECH portal submission**: the corresponding author needs to open the "Edit Submission" wizard on
  editorialmanager.com/ATECH and replace the carried-over (COMPAG-targeted) files with the current
  `paper/latex/main.pdf`/`main.tex`/`highlights.txt`/`cover_letter.txt`, and update the abstract text field if the
  portal stores it separately from the PDF. Also unconfirmed: ATECH's exact abstract word limit and whether a
  graphical abstract is required — the journal's own "Guide for authors" page returned a 403 to automated fetches
  in this pass, so this needs checking directly on the portal (logged-in access, unlike this assistant's tools).

---

# Part A — P1 review

## A1. Dead code removed / simplifications made

| What | Why |
|---|---|
| `flat_targets()` in `src/datasets/taxonomy.py` | Never called; the loss reads the `flat_to_name`/`flat_to_host` buffers directly |
| `FUSIONS` tuple in `src/evaluation/inference.py` | Never imported anywhere (only `HIER` is used); the module docstring is the real mode list |
| Duplicate pooled-feature computation in `Segmentor.forward` | `feats[-1].mean((2,3))` was computed once per head; now computed once when any image-level head exists |
| Batch-averaged pixel alignment in `decode_hier` | `pix_prob.log()[:, pair_flat[ok]-1].mean(0)` averaged over the batch, which is wrong for B>1 and needed a masked loop; replaced by one `index_select` + `view`, valid for any batch size |
| Lazy `import torch` / in-function `import decode_hier` | Torch is now imported once at module top in `taxonomy.py` and `decode_hier` is imported once in `inference.py`; `taxonomy.py` imports nothing from the model side, so there is no cycle |
| Convoluted asserts in `tests/test_taxonomy.py` | Two asserts that could not fail were replaced by one that can |

Behaviour is unchanged by the refactor: the same 30 tests pass, and `python scripts/analysis_ceiling_taxonomy.py`
still reproduces every stored `metrics.json` to <0.05 points.

## A2. Is A6 vs A1 a fair single-variable comparison? — Verdict: yes, with one control still owed

Measured, not assumed:

```
diff configs/full/A1_clshead.yaml configs/full/A6_hierarchical.yaml
  cls_head: true   -> cls_head: false + hier_head: true
  val_fusion [none single cls cls+pix] -> [none single hier hier+pix]
  cls_w: 0.4       -> name_w: 0.25 + host_w: 0.15
```

Everything else (backbone, pretraining, 40k iterations, batch 4 × accum 2, LR/wd/layer-decay, augmentation, aux-head
weight 0.4, label smoothing 0.1, dropout 0.2, LayerNorm placement, seed files) is byte-identical. Consequences:

- **Same total image-level supervision** (0.4), so the comparison is "one 115-way head" vs "70-way + 34-way heads at
  equal budget", not "with vs without auxiliary supervision".
- **No capacity advantage**: measured parameter counts are A1 235.143 M, A6 235.129 M (−13.8 k for A6; image head
  179,827 → 165,992). If A6 wins, it is not because it is bigger.
- **Same selection rule and same number of val configurations**, so the checkpoint-selection budget is equal. Same three
  seeds.
- **Not a bit-identical seed trajectory**: the two extra dropout calls consume RNG, so A1's and A6's exact
  augmentation/drop-path streams differ. That is fine for a 3-seed comparison (variance is reported), but it means
  "same seed" does not mean "same run", and the paper should not imply otherwise.

**The one confound a reviewer will find**, and it is not removable by wording: A6 differs from A1 in *two* things at
once — (i) the image-level target is decomposed into name × host, and (ii) an impossible pair is made impossible by the
legality mask. The clean control is **eval-only** (no training): decode the same A6 checkpoint with the legality mask
disabled (top-scoring pair over *all* 70×34 combinations, illegal ones included). If illegal pairs win often, the mask
is doing real work and must be reported as part of the contribution; if they never win, say so and the decomposition is
the whole story. Cost: ~1 GPU-hour, no training. Command and the 3-line patch are in Part B, step 5.

Secondary, optional (val-only, one run each, 12 GPU-h): the 0.25/0.15 split is a design choice, not a tuned constant.
If a reviewer asks, one val run at 0.20/0.20 answers it; do not tune on test.

## A3. Correctness bug found during this review

The name space has **70** names, not 71 (the earlier count included the background placeholder). The paper, README and
docs all said "116 → 72 merged labels / 115 → 71 names / 44 host-duplicates". Corrected everywhere to
**116 → 71 merged labels, 115 disease classes → 70 names, 45 host-duplicate classes**; `docs/*.md`, `README.md`, the
table generator and the analysis script were updated and the paper was rebuilt. No measured number changes — the
host-merged mIoU/mAcc, the tax and the ceiling are all computed from the confusion matrix and are unaffected; only the
label counts in the prose were wrong. This is exactly the class of error a copy-editing reviewer catches, so it was
worth the pass.

---

# Part B — Every run still needed (in order)

Free GPU memory is the gate for all of these (a convnext_large 40k run needs roughly 10 GB of the 12 GB card; stop
anything else on the GPU first). Environment: `/home/ice/miniforge3/envs/plantseg-q1/bin/python`, run from the
repository root. Expected times are from the A0/A1 runs already on this machine.

### Step 1 — A6, three seeds (~27 GPU-h, measured) — unlocks the only real novelty claim
```bash
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
$PY -m src.trainers.train --config configs/full/A6_hierarchical.yaml        # ~9 h
$PY -m src.trainers.train --config configs/full/A6_hierarchical_seed1.yaml  # ~9 h
$PY -m src.trainers.train --config configs/full/A6_hierarchical_seed2.yaml  # ~9 h
```
Run them one at a time (the card fits one run at ~10 GB). If a run dies with `CUDA error: the launch timed out`
(the display watchdog has done this before), restart the same command with `--resume`; results are never overwritten.
After each seed finishes, free the disk it no longer needs:
`rm -f checkpoints/A6_hierarchical_s{0,1,2}/last.pth` (keeps the eight `best_*.pth` used by the analyses).

Go/no-go: if the val score `(mIoU+mAcc)/2` of A6 does not beat A1's 54.69 on val, stop before any test evaluation and
report A6 as a negative ablation (the pre-declared rule in `docs/P1_hierarchical_plan.md` allows nothing else).

### Step 2 — val inference sweeps for the three A6 runs (~3 GPU-h, ~1 h each)
```bash
scripts/post_eval.sh A6_hierarchical_s0
scripts/post_eval.sh A6_hierarchical_seed1
scripts/post_eval.sh A6_hierarchical_seed2
```
This produces the `single / flip / multi-scale` val rows the selection rule needs.

### Step 3 — rank on VAL, regenerate the locked plan (minutes, CPU)
```bash
python scripts/select_final.py          # -> results/tables/val_ranking.csv (val only)
python scripts/final_plan.py            # -> results/final/plan.json + test_commands.sh (now hier-aware)
```
Read `plan.json` before continuing. If A6 was selected, the plan will contain `--fusion hier` entries; if A1 was
selected, A6 will appear under `ablation_runs`. Do not edit the rule after this point.

### Step 4 — the locked test evaluation, once (~1-2 GPU-h)
```bash
bash results/final/test_commands.sh     # appends every test access to results/test_eval_log.jsonl
python scripts/analysis_ceiling_taxonomy.py   # host-merged + ceiling columns for the new run
python scripts/make_tables.py && python scripts/make_figures.py
```
Go/no-go for the paper: A6 replaces A1 in the headline only if both mIoU **and** mAcc improve on test, per the rule
already in the paper. Otherwise A1 stays and A6 becomes a table row.

### Step 5 — legality-mask control, eval-only (~1 GPU-h) — required if A6 wins
The patch (3 lines, `src/datasets/taxonomy.py`): add a keyword `legal_only=True` to `decode_hier`, and when it is
`False` skip the `masked_fill(~legal...)` line (illegal pairs then compete normally). Then evaluate the same checkpoint
with a one-off script that calls `predict_labels` with a `hier`-style decode using `legal_only=False`.
Report: how often the unmasked argmax lands on an illegal pair, and the mIoU difference. This is the single most likely
reviewer objection to the hierarchy claim; answering it costs one hour.

### Step 6 — optional, val-only: loss-split sensitivity (12 GPU-h)
```bash
python -m src.trainers.train --config configs/full/A6_hierarchical.yaml \
  --name A6_balance --set loss.name_w=0.2 loss.host_w=0.2
```
Only if a reviewer asks why 0.25/0.15. Never on test.

### Step 7 — healthy-leaf false-positive study — DONE (2026-12-08)
Ran both A0 and A1 zero-shot on 15,084 PlantVillage healthy-leaf images (12 hosts overlapping PlantSeg's taxonomy;
CC-BY-SA-3.0, `mohanty/PlantVillage` on Hugging Face). Scripts: `scripts/extract_healthy_leaves.py` (download once,
extract the 12 healthy classes, delete the zip) and `scripts/healthy_leaf_study.py` (zero-shot inference + the
abstention curve). Results: `results/tables/healthy_leaf_summary_{A0,A1}.json`,
`results/tables/table_healthy_leaf_study.csv`, `results/figures/paper/fig_healthy_leaf_study.{png,pdf}`. Written into
the paper in `sec:discussion` (new paragraph + Fig.~\ref{fig:healthy-leaf} right after the single-disease-prior
limitation). Headline numbers: both models hallucinate a >1%-area lesion on ~7% of healthy images (A0 7.12%, A1
7.58%); Tomato is the outlier host (A1: 37.8%); the classifier's own confidence is NOT a usable abstention signal
(restricting to its most-confident 10% of predictions raises the false-positive rate to 44.8%, the wrong direction).

### Step 8 — calibration / selective prediction — DONE (2026-12-08)
Ran on VAL (not test: needs a per-pixel/per-image confidence value the locked test evaluation never recorded; see
the docstring in `scripts/calibration_study.py` for why that's deliberate, not an oversight). Script:
`scripts/calibration_study.py` (pixel-level reliability diagram + ECE + coverage curve for A0/A1; image-level
classifier calibration for A1 only, since A0 has no classification head). Results:
`results/tables/calibration_{A0,A1}.json`, `results/tables/table_calibration.csv`,
`results/figures/paper/fig_calibration.{png,pdf}`. Written into the paper in `sec:discussion`, right after the
healthy-leaf paragraph (new Fig.~\ref{fig:calibration}). Headline numbers: pixel ECE 5.9% (A0) / 5.3% (A1), both
plateau near 98.5% accuracy once the 60% least-confident pixels are dropped (the floor is set by background
pixels clustering near confidence 1.0); A1's image classifier is worse calibrated (ECE 10.8%) but, unlike the
healthy-leaf finding, its confidence IS a usable (if imperfect) signal here: the most-confident 20-30% of
validation images reach ~92-93% disease accuracy vs 81.6% overall.

### Step 9 — severity grading from the predicted mask — DONE (2026-12-08)
Done as a true post-hoc re-analysis of the already-locked test predictions (no new inference at all, 0 extra
GPU-hours): `scripts/severity_grading.py` reads `results/final/test/*/per_image.csv`'s existing `stats` column
(per-class [intersection, pred_count, gt_count], already saved by the single locked test evaluation), sums it into
per-image predicted/ground-truth lesion-area fractions, and bins both into the same four size categories already
used for the lesion-size distribution (tiny/small/medium/large). Results:
`results/tables/severity_grading_{A0,A1}.json`, `results/tables/severity_confusion_{A0,A1}.csv`,
`results/figures/paper/fig_severity_grading.{png,pdf}`. Written into the paper in `sec:discussion`, right after the
calibration paragraph. Headline numbers: exact bin agreement 85.6% (A0) / 86.6% (A1), within-1-bin 98.2%/98.3%,
quadratic-weighted Cohen's kappa 0.63/0.64 ("substantial" on the Landis-Koch scale); disagreement concentrates in
adjacent bins near the medium/large boundary, matching the dataset's own lesion-size skew.

### Step 10 — optional: ensemble distillation (12 GPU-h) and 5 seeds (40 GPU-h)
Only if the venue pushes on deployment cost or on variance. Distillation closes the 48.76 → 49.19 gap at single-model
latency; two extra seeds per family tighten the CIs that already exclude zero.

### Step 11 — release artifacts (no GPU), required before submission
```bash
# 1. audit lists + code (already in the repo) -> public repository, then paste the URL into main.tex:872
# 2. weights: checkpoints/A0_baseline_s0/best_single_mIoU.pth (~2.7 GB) and the A1 (and A6, if used) equivalents
# 3. a Zenodo/DOI snapshot of the repo at the submitted commit
```

---

# Part C — Submission checklist

## C1. Author metadata: filled on 2026-12-06; placeholders left

Filled from the details supplied by the corresponding author, and verified by reading the built PDF page 1:

- `\author[a]{Sheikh Noor Abdullah\corref{cor1}\fnref{fn1}}` with `\ead{sheikhnoorabdullah02@gmail.com}`,
- `\author[a]{A.B.M. Kabir Hossain}`,
- `\address[a]{Department of Information and Communication Engineering, Bangladesh Army University of Engineering &
  Technology (BAUET), Qadirabad Cantonment, Natore 6431, Bangladesh}`,
- `\cortext[cor1]{Corresponding author.}` and `\fntext[fn1]{ORCID: 0009-0002-7193-4284 (S.N. Abdullah).}`.

Rendered page-1 footnote block: `* Corresponding author. / Email address: sheikhnoorabdullah02@gmail.com (Sheikh Noor
Abdullah) / ORCID: 0009-0002-7193-4284 (S.N. Abdullah)`. The ORCID check digit was verified independently
(ISO 7064 mod 11-2) and is correct. `\ead[orcid]{...}` was tried first and rejected: elsarticle prints it as
"URL: ..." rather than an ORCID, which is why the `\fntext` form is used.

| Line | What is there now | What is needed |
|---|---|---|
| 861 | LaTeX comment above the CRediT statement | Confirm the drafted role split with both authors (default: S.N.A. conceptualisation → writing – original draft; A.B.M.K.H. supervision, review & editing, project administration) |
| 870 | `[TOOL NAME]` in the generative-AI declaration | Name the tool(s) used in preparing the manuscript, or delete the section; Elsevier requires this statement when such a tool was used |
| 882 | `[TODO -- repository URL]` in "Data and code availability" | Public repository URL (same URL as the release in Part B step 11) |
| 885 | `[TODO]` under Acknowledgements | Funding / compute acknowledgement, or "none" |

Nothing else in the manuscript is a placeholder. `grep -n 'TODO\|\[TOOL NAME\]' main.tex` must return only the two
LaTeX comments (lines 861 and 867) once the four items above are done.

## C2. What a reviewer will still flag, and the state of each

| # | Flag | Severity | Status |
|---|---|---|---|
| 1 | "The mIoU gain needs TTA; without it only mAcc is significant" | H | Reported openly, and the new Table 5 decomposition holds without TTA (+0.55 naming vs +0.10 mask). Answerable |
| 2 | "The image-level head is EncNet's SE-loss; where is the novelty?" | H | Only real fix is a validated new component — that is P1 (Part B, steps 1–5). Until then the paper's novelty is audit + protocol + measurement methodology, which it states itself |
| 3 | "A6 changes two things at once (decomposition + legality mask)" | H | Must be answered with the eval-only control in Part B step 5 if A6 is used |
| 4 | "One dataset for the main claim; cross-dataset is binary only" | M | Scope statement is honest; building a multiclass target is a separate paper |
| 5 | "235 M parameters, 659 ms with TTA — not deployable" | M | Stated with measured latency; could be softened by a distillation point (Part B step 10) |
| 6 | "Three seeds, one GPU, leaderboard rows are single-seed" | M | Table notes are correct; extend to 5 seeds only if asked |
| 7 | "No healthy images — what does it do on an asymptomatic plant?" | H (for a field journal) | **Answered** (Part B step 7, done 2026-12-08): ~7% false-positive rate on healthy leaves, Tomato the outlier, classifier confidence not a usable abstention signal |
| 8 | "Corruptions are synthetic" | L | Caveated in text |
| 9 | "Your audit implies the published 46.24 was inflated" | M | Keep the conditional wording ("what the shipped config would do if run as published"); do not strengthen it |
| 10 | "ConvNeXt-L is 121 M in the original paper, 235 M in yours" | M | Already discussed in the efficiency paragraph |
| 11 | "No model weights / no DOI" | M | **Open**; Part B step 11 |
| 13 | Editor: missing generative-AI declaration (Elsevier policy since 2023) | H | Section added; only `[TOOL NAME]` needs confirming |
| 12 | "Some numbers look copy-edited rather than computed" | L | This pass found and fixed one (70/71/45 label counts). Worth one more read of every count in the abstract against the tables before submitting |

## C3. Ten-minute pre-submission sequence

```bash
# 1. paper builds clean, no unresolved references, no undefined citations
cd paper/latex && tectonic main.tex && pdftotext main.pdf - | grep -c '??'      # expect 0
grep -n 'TODO\|\[TOOL NAME\]' main.tex     # expect only the 2 LaTeX comments (lines 861, 867) once Part C1 is done
# 2. code unchanged since the locked results: unit suite + reproduction of the stored tables
cd ../.. && python -m pytest -q                                                  # expect 30 passed
python scripts/make_tables.py && git diff --stat results/tables/paper_tables.md  # expect no change
# 3. every headline number traceable to a metrics.json
grep -n "48.42\|62.63\|46.23\|60.20" results/tables/paper_tables.md
```
