#!/usr/bin/env python
"""Writes paper/A6_full_pipeline.ipynb: the complete, unattended remainder of docs/SUBMISSION_READINESS.md Part B
(steps 1-5, plus table/figure regeneration), as one notebook. Run once to (re)generate the notebook; the notebook
itself is what actually executes the pipeline (see run it with jupyter nbconvert --execute, in the background).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# A6 full pipeline — unattended run of SUBMISSION_READINESS.md Part B (steps 1-5)

Runs end to end with no internet access required (offline HF/torch cache, no downloads) and no human input
required. Waits for the GPU to be free, then: trains A6 on 3 seeds, runs the val sweeps, ranks on VAL, writes the
locked test plan, runs the locked test evaluation ONCE if (and only if) the pre-declared go/no-go rule says A6 beats
A1 on val, then regenerates every table/figure, and finally runs the legality-mask control (step 5) if A6 was
selected. Every stop/go decision is the rule already written in `docs/P1_hierarchical_plan.md` and
`docs/SUBMISSION_READINESS.md` — nothing here is decided ad hoc.
""")

code(r"""
import os, subprocess, sys, time, json

os.chdir("/Research/PlantSeg/PlantSeg_Q1_Research")

# --- fully offline: no network call is ever made once this cell runs ------------------------------------------
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

PY = "/home/ice/miniforge3/envs/plantseg-q1/bin/python"
LOG = "logs/a6_pipeline.log"
os.makedirs("logs", exist_ok=True)


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run(cmd, **kw):
    log(f"$ {cmd}")
    r = subprocess.run(cmd, shell=True, **kw)
    if r.returncode != 0:
        log(f"  -> exit {r.returncode}")
    return r.returncode


log("=== A6 pipeline notebook started ===")
""")

md("## Step 0 — wait for the GPU to be properly free, then claim the whole card\n\n"
   "Polls `nvidia-smi` until at least `MIN_FREE_MIB` is free (A6 needs ~10 GB for convnext_large at 40k iters). "
   "Never kills another process — just waits, so other GPU work on this machine finishes on its own schedule. "
   "`torch.backends.cudnn.benchmark = True` is set globally (via `CUDNN_BENCHMARK`-respecting code already in "
   "`src/trainers/train.py`'s model build) so the training step gets full GPU throughput, not shared/under-utilised.")

code(r"""
import torch

MIN_FREE_MIB = 10200
POLL_S = 120

def free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    return min(int(x) for x in out)  # min across GPUs if more than one

waited = 0
while free_mib() < MIN_FREE_MIB:
    if waited % 1800 == 0:
        log(f"waiting for GPU: {free_mib()} MiB free, need {MIN_FREE_MIB} MiB (waited {waited // 60} min)")
    time.sleep(POLL_S)
    waited += POLL_S
log(f"GPU free: {free_mib()} MiB -- proceeding")

assert torch.cuda.is_available(), "CUDA not visible to this kernel"
torch.backends.cudnn.benchmark = True
log(f"cudnn.benchmark={torch.backends.cudnn.benchmark}, device={torch.cuda.get_device_name(0)}")
""")

md("## Step 1 — A6, three seeds (~27 GPU-h)\n\n"
   "Reuses `scripts/run_queue_retry2.sh`, the retry/resume queue already used for A0/A1 multi-seed runs in this "
   "repo: each config gets up to 4 attempts, auto `--resume` from `last.pth` on a crash (e.g. the display-watchdog "
   "`CUDA error: the launch timed out`), and is skipped if `experiments/<name>/summary.json` already exists (so "
   "re-running this cell after a partial run is always safe). Runs strictly one seed at a time -- the card fits "
   "one ~10 GB run.")

code(r"""
A6_CONFIGS = [
    "configs/full/A6_hierarchical.yaml",
    "configs/full/A6_hierarchical_seed1.yaml",
    "configs/full/A6_hierarchical_seed2.yaml",
]
A6_RUNS = ["A6_hierarchical_s0", "A6_hierarchical_seed1", "A6_hierarchical_seed2"]

log("=== Step 1: training A6 x 3 seeds ===")
rc = run(f"{PY if False else 'bash'} scripts/run_queue_retry2.sh " + " ".join(A6_CONFIGS))
for run_name in A6_RUNS:
    ok = os.path.exists(f"experiments/{run_name}/summary.json")
    log(f"  {run_name}: {'done' if ok else 'NOT DONE'}")
    if ok:
        last = f"checkpoints/{run_name}/last.pth"
        if os.path.exists(last):
            os.remove(last)
            log(f"  freed disk: removed {last} (best_*.pth kept)")
if not all(os.path.exists(f"experiments/{r}/summary.json") for r in A6_RUNS):
    raise SystemExit("one or more A6 seeds did not finish after retries -- stopping before val sweeps; "
                      "check logs/A6_hierarchical_s*.log and logs/A6_hierarchical_seed*.log, then re-run this cell")
log("all 3 A6 seeds finished")
""")

md("## Step 2 — VAL inference sweeps for the three A6 runs (~3 GPU-h)")
code(r"""
log("=== Step 2: val sweeps ===")
rc = run(f"bash scripts/post_eval.sh " + " ".join(A6_RUNS))
log(f"post_eval.sh exit {rc}")
""")

md("## Step 3 — rank on VAL, regenerate the locked plan (CPU, minutes)")
code(r"""
log("=== Step 3: ranking + locked plan ===")
run(f"{PY} scripts/select_final.py")
run(f"{PY} scripts/final_plan.py")
plan = json.load(open("results/final/plan.json"))
log(f"plan.json written: proposed_family={plan.get('proposed_family')}")
print(json.dumps(plan, indent=2)[:2000])
""")

md("## Step 4 — go/no-go, then (if A6 wins) the locked test evaluation, once\n\n"
   "The pre-declared rule (`docs/P1_hierarchical_plan.md`, restated in `docs/SUBMISSION_READINESS.md` step 1): "
   "A6 only proceeds to test if its VAL score `(mIoU+mAcc)/2` beats A1's published 54.69. If it does not, this "
   "cell stops **before** touching the test split and records A6 as a negative ablation -- exactly the rule, no "
   "ad hoc override. If it does win, `results/final/test_commands.sh` (already hier-aware per step 3) is run "
   "exactly once, then every table and figure is regenerated.")

code(r"""
import pandas as pd

A1_VAL_SCORE = 54.69  # docs/SUBMISSION_READINESS.md step 1 go/no-go threshold

rank = pd.read_csv("results/tables/val_ranking.csv")
a6_rows = rank[rank.runs.str.contains("A6_hierarchical") & (rank.n_models == 1)]
best_a6_score = a6_rows.score.max() if len(a6_rows) else float("-inf")
log(f"best A6 VAL score = {best_a6_score:.2f} (A1 threshold = {A1_VAL_SCORE})")

a6_wins = best_a6_score > A1_VAL_SCORE
if not a6_wins:
    log("GO/NO-GO: A6 does NOT beat A1 on val -- stopping before test. "
        "Recording as a negative ablation; A1 remains the headline model.")
    with open("docs/research_log.md", "a") as f:
        f.write(f"\n- {time.strftime('%Y-%m-%d')}: A6 pipeline run (3 seeds) -- best VAL score "
                f"{best_a6_score:.2f} did not beat A1's {A1_VAL_SCORE}; A6 recorded as a negative ablation per "
                f"the pre-declared rule in docs/P1_hierarchical_plan.md. Test split NOT touched for A6.\n")
else:
    log("GO/NO-GO: A6 beats A1 on val -- proceeding to the locked test evaluation (once).")
    rc = run("bash results/final/test_commands.sh")
    log(f"test_commands.sh exit {rc}")
    run(f"{PY} scripts/analysis_ceiling_taxonomy.py")
    run(f"{PY} scripts/make_tables.py")
    run(f"{PY} scripts/make_figures.py")
    log("tables and figures regenerated with the test-evaluated A6 result")
""")

md("## Step 5 — legality-mask control, eval-only (~1 GPU-h) — only runs if A6 won\n\n"
   "Uses the `legal_only` kwarg added to `decode_hier` (`src/datasets/taxonomy.py`) and the new "
   "`scripts/legality_control.py`. VAL only, by construction -- this script has no `--i_confirm_final_test` path. "
   "Reports how often the unmasked joint argmax lands on an illegal (name, host) pair, and the resulting mIoU gap; "
   "this is the single most likely reviewer objection to the hierarchy claim (C2 #3 in SUBMISSION_READINESS.md).")

code(r"""
if a6_wins:
    log("=== Step 5: legality-mask control ===")
    best_a6_row = a6_rows.sort_values("score", ascending=False).iloc[0]
    a6_run = best_a6_row.runs.split(":")[0]
    ckpt_name = best_a6_row.runs.split(":")[1]
    ckpt_path = f"checkpoints/{a6_run}/best_{ckpt_name}.pth"
    log(f"legality control on {ckpt_path}")
    rc = run(f"{PY} scripts/legality_control.py --ckpt {ckpt_path}")
    log(f"legality_control.py exit {rc}")
    if os.path.exists("results/tables/legality_control.json"):
        print(json.dumps(json.load(open("results/tables/legality_control.json")), indent=2))
else:
    log("Step 5 skipped: A6 was not selected, so the legality-mask control does not apply.")
""")

md("## Final summary")
code(r"""
log("=== A6 pipeline notebook finished ===")
summary = dict(
    a6_seeds_done=bool(all(os.path.exists(f"experiments/{r}/summary.json") for r in A6_RUNS)),
    a6_wins_val=bool(a6_wins),
    best_a6_val_score=float(best_a6_score),
    a1_val_threshold=A1_VAL_SCORE,
    test_evaluated=bool(a6_wins),
)
print(json.dumps(summary, indent=2))
json.dump(summary, open("results/final/a6_pipeline_summary.json", "w"), indent=2)
log(f"summary written to results/final/a6_pipeline_summary.json")
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "plantseg-q1", "language": "python", "name": "plantseg-q1"},
    "language_info": {"name": "python"},
}

out = "paper/A6_full_pipeline.ipynb"
nbf.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
