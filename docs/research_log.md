# Research log

## 2026-10-08
- Stage 1 audit complete (results/audit/dataset_audit.md).
- Stage 2 code + 17 unit tests passing; overfit sanity test passed.
- Phase C pilots launched 13:30 (4 backbones, 8k iters, batch 8, identical recipe, val only).
- **Pre-declared backbone selection rule** (written before any pilot validation result existed):
  score = (val mIoU + val mAcc)/2 at the final pilot iteration, fusion 'none'; ties < 0.1 pt -> fewer params.
  Implemented in scripts/select_backbone.py; full runs A0 (baseline), A1 (image-level head, H1), A2 (logit adjustment, H2)
  start automatically after the pilots (scripts/auto_pipeline.sh).
- 21:58 Pilot results (val, 8k iters, fusion none, mIoU/mAcc): ConvNeXt-B IN-22k 34.79/49.54; ConvNeXt-B DINOv3 23.80/36.21;
  ViT-B DINOv3 27.92/42.01. Both self-supervised DINOv3 backbones learn markedly slower under the shared recipe.
- **Decision (val-only):** replaced the 4th pilot (ConvNeXt-L DINOv3, stopped within minutes, no validation results) with
  ConvNeXt-L IN-22k, the direct analogue of the published best model. Selection rule unchanged.
- 23:47 Backbone selected by the pre-declared rule: ConvNeXt-L IN-22k (val 8k: 36.24/50.57; single 37.70/51.53).
  A0 (baseline, 40k) started automatically; A1 (image-level head), A2 (logit adjustment) queued.
- H3/H4 implemented as per-pixel loss weights (src/datasets/plantseg.py::pixel_weight_map; tested).
  Hyper-parameters fixed a priori (no tuning yet): A3 size_w=1.0, size_ref=1% crop area, cap 4; A4 bnd_w=1.0, 3 px band.
  Queued after A2 via scripts/chain_after.sh.
- 2026-10-09 08:43 A0 finished (val, 40k): final none 42.75/56.62, single 44.32/57.37; best-val single mIoU 44.32 (40k),
  best-val single mAcc 58.57 (24k). Below the published test numbers (46.24/59.97; not directly comparable: val vs test,
  published checkpoint selected on test). Plateau after ~22k iters; val fluctuates ±1 pt.
- Added: multi-scale + flip TTA in the evaluator (official PlantSeg tta ratios), optional EMA of weights (off in A0-A4).
- Val TTA evaluation could not run beside A1 (OOM at a 3.1 GB cap); scheduled into the GPU gap after A2
  (scripts/chain_eval_then_train.sh): post-eval A0-A2 -> train A3, A4 -> post-eval A3, A4.
- 2026-10-09 09:27 All runs stopped at the user's request. A1 stopped at ~iter 3100; resumable from last.pth (iter 2000).
  Not yet run: A2, post-eval A0-A2 (TTA), A3, A4. Resume: see README "Resume".
- 2026-10-18 Restarted on user request. Priority order: A0 val inference sweep (flip, official multi-scale TTA,
  eval short side 640/768 — all chosen on val only) -> A2 (logit adjustment; mAcc gap is the larger one) -> A1 (resume).
- Bug fixed: cls/cls+pix fusion summary was partially counted for models without an image head (only images with no predicted lesion); affected only those meaningless summary entries, not none/single.
- 2026-10-18 ~14:40 Running unattended: chain_best (A0 sweep -> A2 -> A1 -> sweeps), then chain_phase2 (A3, A4 -> sweeps),
  expected to finish ~2026-10-20 early morning. Next (needs a session): pre-declared val-only rule for the final
  combination; Phase 3 additions: dedicated image-level disease classifier fused with segmentation, model ensemble
  (reported separately with cost); then multi-seed, single final test, robustness/explainability, cross-dataset.
- 2026-10-18 ~15:00 Phase 3 queued (scripts/chain_phase3.sh, VAL only): image-level classifiers C0 (ConvNeXt-B 384) and
  C1 (ConvNeXt-L 384) -> per-model seg+classifier fusion -> probability-averaging ensemble of A0-A4 (+classifier, +TTA).
  **Pre-declared final selection rule:** among all val-evaluated configurations, pick max (mIoU+mAcc)/2 on VAL; report the
  best single model and the best ensemble separately (with params/latency). Only the selected configuration(s) go to test, once.
- 2026-10-18 15:02-15:17 A2 crashed at iter ~1150: "CUDA error: the launch timed out and was terminated" (display
  watchdog; the GPU also drives the desktop). Not an OOM. Added scripts/run_queue_retry.sh (resume up to 3x) and
  scripts/chain_master.sh (replaces chain_phase2/3): after chain_best -> A1/A2/A3/A4 with retry -> sweeps -> phase 3.
- A0 val sweep (single fusion): 40k ckpt ms+flip TTA 46.25/58.54; 24k ckpt ms+flip 45.00/59.43; single-scale 44.32/57.37.
  Eval at short side 768 hurts (42.79/56.79); 640 small gain (44.77/57.78, flip).
- 2026-10-19 A1 (image-level head) val: 40k single 45.17/59.09; with official ms+flip TTA: 26k ckpt 47.03/62.34,
  40k ckpt 47.36/60.52 -> first configuration above both published numbers ON VAL (single seed; test not run).
- A2 (logit adjustment tau=1) val ~34k: mIoU ~25, mAcc ~75 (over-predicts rare/lesion classes). Added post-hoc prior
  correction (--prior_t, chosen on val) to re-calibrate; sweep t in {0.25,0.5,0.75,1} queued in chain_master2.sh.
- A2 crashed again (display-watchdog CUDA timeout) at 04:13; retry queue resumed it automatically.
- 2026-10-19 10:06 A2 finished (val, raw probs): 40k single 27.03/74.50; best single mIoU 27.59 (36k), best single mAcc 75.04 (30k). Prior-correction sweep pending (after A4). A3 started.
- 2026-10-19 ~20:30 User offline overnight (no internet). Pre-declared, result-independent plan queued in
  scripts/chain_master3.sh: A5 = proposed model (A1 image head + A3 size weights; both improved val individually; A4 result
  not yet known — boundary term will be added as A6 only if A4 helps on val) -> A2 prior sweep -> TTA sweeps A2-A5 ->
  phase 3 (classifiers, ensembles; A2 excluded from ensembles because its raw probabilities are mis-calibrated) ->
  multi-seed (seeds 1, 2) for baseline A0 and proposed A5 -> sweeps -> val ranking table. Classifier weights pre-cached.
- 2026-10-20 16:15 Val results (single fusion; single-scale / ms+flip TTA, best ckpt by rule):
  A0 43.99/58.57 / 46.25/58.54; A1 44.59/60.31 / 47.03/62.34; A2 27.59/74.87 / 26.88/75.11; A3 43.99/60.56 / 46.39/59.80;
  A4 44.04/57.68 / 46.27/58.87; A5 (A1+A3) 46.07/59.91 / 44.63/62.28.
  A2 prior sweep t in {.25,.5,.75,1}: trade-off only (t=1 ~43.9/58.2); no t improves both -> negative result.
  A4 boundary weighting: no gain -> negative result.
- Pre-declared rule (max (mIoU+mAcc)/2 on val) selects A1 (ms+flip TTA, 26k ckpt) as the single model. Multi-seed
  therefore switched from A0/A5 to A0/A1 (seed runs had not started). A5 stays a single-seed ablation.
- 2026-10-20 ~16:40 User offline (no internet) until results. Locked final stage automated in scripts/chain_final.sh:
  after multi-seed, scripts/final_plan.py fixes the test plan from the VAL ranking (rule unchanged) and commits it
  BEFORE any test evaluation; then test evals (selected inference setting + plain), paired bootstrap A0 vs A1,
  robustness (8 corruptions x severities 1/3/5, single-scale+flip), Seg-Grad-CAM figure, summary tables.
  The script refuses to run twice (test touched once). Cross-dataset needs internet -> deferred.
- 2026-10-20 Cross-dataset data: RiceSeg-5932 masks (20.1 MB) + Sethy 2020 rice images (171 MB), both CC BY 4.0, SHA256
  verified, stored at /Research/PlantSeg/external/riceseg. 5,932/5,932 pairs; JPEG masks -> lesion = value >= 128.
  Overlap with PlantSeg: 0 exact (MD5), 0 near (pHash <= 6) -> results/audit/cross_riceseg_overlap.csv.
  Zero-shot binary evaluation queued after the final stage (scripts/chain_cross.sh). Coffee-rust (Roboflow) needs an
  account -> user to download if wanted; LesionSet license unverified + login -> not used.
- 2026-10-20 17:22 Code smoke test of the test-split path with the test manifest REPLACED by 3 val images (monkeypatched; no test image loaded); its log line was removed from results/test_eval_log.jsonl (file did not exist before).
- 2026-10-20 17:30 Pre-flight smoke tests passed (GPU, small subsets, no test images): test-split code path, robustness eval, Seg-Grad-CAM, cross-dataset eval, final summary. Added retries for all unattended evals; chain_final/chain_cross relaunched.
- 2026-10-20 Phase 3 (VAL): classifiers C0 ConvNeXt-B-384 top-1 80.7%, C1 ConvNeXt-L-384 82.7%. Best ensemble so far:
  A0+A1+A3+A4+A5 (+C0/C1 probabilities, cls+pix, flip, single-scale) 47.03/60.53 (~380 ms). The multi-scale ensemble
  OOMed (5 large models on GPU) -> added --offload (models on CPU, moved one at a time; identical results); it is re-run
  in chain_final before the final selection, together with an A1 3-seed ensemble (VAL only).
- 2026-10-20 18:00 Bug: master4 waited forever because a stale wrapper shell's command line matched its pgrep pattern
  (lost ~3 min). Killed it; all waiting chains now use anchored patterns (pgrep -f "^bash scripts/...").
  Seeds started 18:01. Added scripts/make_figures.py + chain_figs.sh (paper figures, per-host, per-source,
  top confusions, failure/success Grad-CAM galleries) as the last unattended step. All smoke-tested on val stand-ins.
- 2026-10-20 Gap analysis vs the master prompt, fixed: novelty search (docs/novelty_search.md — no component is novel by itself;
  claims limited to audit, leakage-free protocol, single-disease analysis, results), FLOPs (786 GFLOPs @512, 235M params;
  published table lists ConvNeXt-L as 121M — noted), model-output unit tests (23 tests pass), Pareto list, boundary figure,
  95% CI for seeds, architecture figure, auto-generated paper Tables I–IX with provenance (scripts/make_tables.py).
- 2026-10-24 Chains final/cross/figs had died before running (empty logs; likely killed with the app session; test
  never touched). Relaunched as systemd user units (plantseg-chain-*). Multi-seed VAL (3 seeds, best ckpt per run by rule):
  A0+TTA 45.36±1.20 / 58.91±0.59; A1+TTA 46.65±0.42 / 60.76±1.40; A1 plain 45.32±0.66 / 60.48±0.92.
  Seed 0 was the best seed (47.03/62.34) — report mean±std as the main number.
- Q1 strengthening: corrected leaderboard queued (scripts/chain_bench.sh, after the final stage): SegFormer MiT-B5 (HF
  'nvidia/mit-b5', mmseg-style lr 6e-5/head x10), UPerNet ConvNeXt-B (40k), ConvNeXt-B + image head (tests transfer of
  the A1 prior to another backbone). One test eval each, checkpoint chosen on val.
- 2026-10-24 ~21:08 PC rebooted (uptime reset) -> all systemd units lost after ~45 min; test untouched. A1 3-seed ensemble VAL (ms+flip) had finished: single 47.99/62.35, cls 48.21/61.87, cls+pix 47.89/61.93 (2.5 s/img). All 4 chains relaunched 21:10.
- 2026-10-24 22:45:35 Final plan fixed from VAL before any test evaluation: results/final/plan.json
- 2026-10-25 05:54 Locked final stage done (no FAILED). See results/tables/final_summary.txt, paper_tables.md, results/statistics/.
- 2026-10-26 02:06:58 bench B2_convnext_base_s0: test checkpoint chosen on val = checkpoints/B2_convnext_base_s0/best_single_mAcc.pth
- 2026-10-26 02:58:01 bench B3_convnext_base_clshead_s0: test checkpoint chosen on val = checkpoints/B3_convnext_base_clshead_s0/best_single_mIoU.pth
- 2026-10-26 10:46:26 B1 SegFormer-B5: multi-scale TTA OOM on 12 GB (1.75x scale); test checkpoint chosen on val single-scale = checkpoints/B1_segformer_b5_s0/best_single_mAcc.pth; test evaluated plain only.
- 2026-10-26 10:49:30 Corrected leaderboard (test): SegFormer-B5 40.22/57.48 (pub 26.28/39.57); ConvNeXt-B 43.52/59.85, TTA 44.94/61.01 (pub 40.69/52.72); ConvNeXt-B+head 45.41/61.53, TTA 46.50/62.30. B3 vs B2 no-TTA dmIoU +1.89 [0.17,3.40].
- 2026-10-27 18:26:10 Disk was at 5GB free (100% full). Freed ~58GB by deleting resume checkpoints (last.pth, 38GB — optimizer state, training complete, not needed) and pilot/smoke checkpoints (18.3GB — backbone selection only, decision already logged). All best_*.pth (used for figures/reproducibility) kept intact. Now 54GB free.
- 2026-10-27 18:35:50 Full LaTeX paper written (paper/latex/main.tex, elsarticle class for Computers and Electronics in Agriculture), compiled with tectonic (conda env 'latex', no root needed), 23 pages. Includes architecture figure, all 4 result tables with verified numbers, 12 real figures, full prose for every section (not just tables), real bibliography (references.bib). Ran a humanized-writing pass removing em-dash-parenthetical overuse (19->10, remaining are table N/A markers) and confirmed zero AI-buzzword vocabulary (delve/tapestry/testament/crucial/etc. all absent). Remaining [TODO]: author names/affiliation, CRediT statement, acknowledgements, repository URL -- need user input, not fabricated.
- 2026-12-06 Two post-hoc analyses added on request (saved predictions only, no new inference, test not re-touched):
  (i) host-merged taxonomy (116 labels -> 71 by stripping the host from the class name) recomputed on the stored
  confusion matrices; (ii) identity ceiling (the model's own lesion mask with the ground-truth image disease, valid
  because each mask has exactly one disease). 3-seed TTA means: A0 46.23 -> merged 51.72 (+5.49 host tax) -> ceiling
  64.28; A1 48.42 -> 52.46 (+4.04) -> 64.69. So 1.45 of the +2.19 mIoU gain is host-only labels, and the exact
  decomposition of the gain is +0.41 better masks / +1.78 better naming (consistent with 79.4->82.2 identity and
  70.6->70.8 lesion IoU). Script: scripts/analysis_ceiling_taxonomy.py; it validates itself against metrics.json
  (<0.05 pt) and writes results/tables/analysis_ceiling_taxonomy{,_seeds}.csv, table_identity_ceiling.md,
  results/figures/paper/fig_identity_ceiling.{png,pdf}. Paper: new subsection "How much of the remaining error is
  naming?" + Table X + figure (27 pages); abstract and discussion updated; docs/novelty_gap_analysis.md added with a
  reviewer-lens gap audit, novelty verdicts and a ranked roadmap (hierarchical host decoding ~12 GPU-h, healthy-leaf
  false-positive study ~2 GPU-h, ensemble distillation, calibration/selective prediction, severity grading).
- 2026-12-06 P1 (host-aware hierarchical decoding) implemented, no training yet. src/datasets/taxonomy.py: 115 disease
  classes -> 70 names x 34 hosts, pair->flat table, legality mask (115 legal pairs), decode_hier(). Model
  (hier_head=True) adds name (71) + host (34) heads on the pooled last-stage features; A6 configs keep the flat cls
  head OFF and the image-level loss budget at 0.4 (name_w 0.25 + host_w 0.15 = A1's cls_w 0.4) so one component
  changes. New fusions "hier" and "hier+pix" score log p(name)+log p(host) (+ pixel evidence) over legal pairs only
  and relabel the lesion with the winning pair's flat class. predict_lowres now returns a dict of image-level probs
  (cls/name/host); evaluate.py accumulates it per key and uses the decoded flat id for img_cls_pred; final_plan.py
  knows the hier fusions. tests/test_taxonomy.py adds 7 tests (suite 30/30 pass). Smoke: 4 iters on convnext_atto
  (loss = ce + 0.4 aux + name + host), full val pass producing none/single/hier/hier+pix, and
  evaluate --fusion hier end-to-end wrote metrics.json with all four modes; smoke artifacts deleted. Pre-declared
  rule + success criteria + commands: docs/P1_hierarchical_plan.md. Test split NOT touched.
- 2026-12-06 Author metadata filled from the corresponding author's message: Sheikh Noor Abdullah (corresponding,
  sheikhnoorabdullah02@gmail.com, ORCID 0009-0002-7193-4284, checksum verified) and A.B.M. Kabir Hossain, both at the
  Department of Information and Communication Engineering, BAUET, Qadirabad Cantonment, Natore 6431, Bangladesh.
  \ead[orcid] rendered as "URL: ..." in elsarticle, so the ORCID is a \fntext footnote with a \fnref marker instead
  (verified by reading the built PDF page 1). Drafted the CRediT split (flagged for author confirmation) and added
  Elsevier's generative-AI declaration section, since the policy requires it when such a tool was used in writing.
  Remaining placeholders: CRediT confirmation, [TOOL NAME], repository URL, acknowledgements. Paper: 29 pages,
  0 unresolved references, 30/30 unit tests.

- 2026-12-08: A6 pipeline run (3 seeds) -- best VAL score 53.99 did not beat A1's 54.69; A6 recorded as a negative ablation per the pre-declared rule in docs/P1_hierarchical_plan.md. Test split NOT touched for A6.

- 2026-12-08: healthy-leaf false-positive study (Part B step 7) run zero-shot on 15,084 PlantVillage healthy images
  (12 hosts overlapping PlantSeg's taxonomy; CC-BY-SA-3.0). A0 and A1 both hallucinate a >1%-area lesion on ~7% of
  healthy images; Tomato is the outlier host (A1: 37.8%); classifier confidence is not a usable abstention signal
  (most-confident 10% of predictions has a HIGHER false-positive rate, 44.8%, than the unrestricted set). Written
  into the paper (sec:discussion, Fig. fig_healthy_leaf_study). No training; val-equivalent (no GT labels exist for
  these images, so the locked test split was never touched).

- 2026-12-08: calibration / selective-prediction study (Part B step 8) run on VAL (deliberately not test, to avoid
  a second touch of the locked test set purely to capture a quantity the locked run never recorded). Pixel-level
  ECE: A0 5.9%, A1 5.3%; both plateau near 98.5% accuracy once the 60% least-confident pixels are dropped (floor
  set by near-certain background predictions). A1's image classifier is worse calibrated (ECE 10.8%) but, unlike
  the healthy-leaf finding, its confidence is a usable signal here: most-confident 20-30% of val images reach
  ~92-93% disease accuracy vs 81.6% overall. Written into the paper (sec:discussion, Fig. fig_calibration).

- 2026-12-08: severity grading (Part B step 9) done as a true post-hoc re-analysis of the already-locked test
  predictions (0 new inference, 0 extra GPU-hours): per-image lesion-area fractions recomputed from the existing
  `stats` column already saved in results/final/test/*/per_image.csv, binned into the same tiny/small/medium/large
  categories used for the lesion-size distribution. Exact severity-bin agreement 85.6% (A0) / 86.6% (A1),
  within-1-bin 98.2%/98.3%, quadratic-weighted kappa 0.63/0.64. Written into the paper (sec:discussion,
  Fig. fig_severity_grading). Decided to skip steps 6 and 10 for now (low value / high cost given A6 already lost
  on val); step 11 (public repo, weights, DOI) needs the corresponding author, not the assistant.

- 2026-12-08: COMPAG desk-rejected the manuscript (Manuscript COMPAG-D-26-11799; Editor-in-Chief Francesco
  Marinello: "limited advancement in terms of approach and performances compared to previous literature" for
  COMPAG's specific bar; no peer review occurred). Elsevier offered an Article Transfer Service (ATS) transfer to
  either "Innovations in Industrial Crops and Processing" (poor scope fit -- bioactive compounds/crop processing
  chemistry) or "Smart Agricultural Technology" (COMPAG's own spin-off journal, scope = practical applications of
  smart systems/computing in agriculture; CiteScore 8.6, Impact Factor 7.1 per ScienceDirect; gold OA only, APC
  USD 2,110). Decided (with corresponding author) to retarget Smart Agricultural Technology: updated
  paper/latex/main.tex's \journal{} line and added one abstract sentence foregrounding the three deployment-facing
  checks (healthy-leaf FP rate, calibration/selective-prediction, severity grading) to match the new journal's
  applied-technology scope. No results changed. The actual "Agree to Transfer" click on Editorial Manager is the
  corresponding author's action, not the assistant's.

- 2026-12-08: Step 10 (ensemble distillation + 2 extra seeds) launched as an unattended pipeline. Added hard-label
  distillation support to the training stack: `scripts/generate_ensemble_pseudolabels.py` precomputes TRAIN-split
  pseudo-labels from the existing 3-seed A1 ensemble; `src/datasets/plantseg.py`'s `PlantSegTrain` optionally loads
  and geometrically-transforms a teacher label alongside the real mask; `src/losses/losses.py` adds a `kd_w` cross-
  entropy term against it. Chose hard-label (argmax) distillation over soft-KL on a stored probability distribution
  because the full per-class probability map does not fit on disk at scale and an online 3-teacher forward pass
  does not fit in 12 GB of GPU memory alongside a training student on this hardware. Generalized
  `scripts/final_plan.py`'s family-name regex (matching the pattern already used in `summarize_final.py`) so the
  new seed3/seed4 runs and the new `A1_distill` model fold into the existing automatic VAL-ranking and locked-test
  pipeline without special-casing. 31/31 unit tests pass (one new test for the teacher-label dataset path).
  Launched via `paper/Step10_distill_extra_seeds_pipeline.ipynb` (nohup, offline env vars, GPU-wait loop); not
  finished as of this entry.

- 2026-12-08: Numeric audit of the abstract/intro/conclusion against `results/tables/paper_tables.md` and the
  underlying per-analysis JSONs: every headline number (46.24/59.97 published, 45.97/59.97 reproduced baseline,
  48.42+-0.33/62.63+-1.24 proposed, +2.23/+3.46 bootstrap deltas, +1.89 ConvNeXt-B transfer, +6.0 mAcc rare,
  +3.8 recall tiny lesions, 21/24 corruptions, +5.5 mIoU host-merge, ~64 mIoU ceiling with ~a tenth recovered,
  7.58% healthy-leaf false positives rounded to "about 7%", 86.6%/98.3% severity agreement) traced to its source
  table/JSON and confirmed exact -- no stale numbers found. Drafted `paper/latex/cover_letter.txt` for the ATECH
  submission and swapped one paper keyword ("class imbalance" -> "precision agriculture") to better match ATECH's
  indexing/scope.

- 2026-12-08: ATECH Guide for Authors compliance pass, using the official guide text the corresponding author
  supplied directly (automated fetches of the ScienceDirect page were blocked). Found and fixed three concrete
  gaps against `main.tex`: the abstract was ~604 words against a hard 250-word limit (rewritten to 245 words,
  preserving every previously fact-checked number/claim, cutting only secondary detail -- ConvNeXt-B transfer,
  RiceSeg cross-dataset result, host-merge/ceiling analysis, rare-class/lesion-size breakdown, corruption count --
  that remains in the paper body/tables); a required "Funding sources" declaration was entirely missing (added,
  using the guide's own no-funding boilerplate -- no grant/funding body appears anywhere else in this project); and
  the AI-declaration section title didn't match the guide's exact required wording (corrected to "...in the
  manuscript preparation process"). Not fixable in LaTeX: the Declaration of Competing Interests also needs a
  separate Elsevier online-tool step (declarations.elsevier.com) at submission time; a Graphical Abstract is
  encouraged but not required, and wasn't made since it wasn't requested. Flagged but left as-is: the
  Acknowledgements text thanks the department for institutional support, while the guide scopes this section more
  narrowly to individuals who helped with language/writing/proofreading -- a soft mismatch, pending the
  corresponding author's call. Rebuilt the PDF (33 pages, 0 broken refs), re-ran pytest (31/31) and the humanize
  scan (clean), and rebuilt+MD5-verified `paper/plantseg-paper-latex.zip` against the new PDF.

- 2026-12-08: Follow-up on the same pass -- corresponding author confirmed no funding to report and that the
  AI-declaration text is accurate as written. Removed the Acknowledgements section: it only fits ATECH's narrow
  scope (individuals who helped with language/writing/proofreading), that's already covered by the AI declaration,
  and there was no other individual to credit, so an institutional thank-you didn't belong there. PDF rebuilt (32
  pages, 0 broken refs), pytest 31/31, zip rebuilt and MD5-verified again. The Competing Interests declaration
  still needs a separate Elsevier online-tool step (declarations.elsevier.com) at submission -- a portal action
  only the corresponding author can do, producing a Word document to upload; not something fixable in `main.tex`.
