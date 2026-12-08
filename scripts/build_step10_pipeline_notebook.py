#!/usr/bin/env python
"""Writes paper/Step10_distill_extra_seeds_pipeline.ipynb: the optional Step 10 work from
docs/SUBMISSION_READINESS.md -- ensemble distillation + 2 extra seeds (A0/A1 seed3, seed4) -- as one unattended
notebook, run the same way as paper/A6_full_pipeline.ipynb (waits for GPU, offline, no human input needed).

Distillation is HARD-LABEL (pseudo-label CE from the existing 3-seed A1 ensemble's "single"-fusion argmax on
TRAIN only), not soft-KL on a stored probability distribution -- see src/losses/losses.py's kd_w docstring for why.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# Step 10 pipeline — ensemble distillation + 2 extra seeds (optional, docs/SUBMISSION_READINESS.md)

Unattended, offline, waits for the GPU to be free. Order: (1) precompute TRAIN-split pseudo-labels from the
existing 3-seed A1 ensemble, (2) a 2-iteration smoke test of the distillation config so a bug is caught in
seconds rather than after hours of real training, (3) train A0_baseline_seed{3,4}, A1_clshead_seed{3,4} and
A1_distill, (4) VAL sweeps, (5) re-rank on VAL and regenerate the locked test plan (now includes the 5 new runs
automatically), (6) run the locked test evaluation ONCE per new run (existing runs' already-locked results are
never re-touched), (7) regenerate every table and figure.
""")

code(r"""
import os, subprocess, sys, time, json

os.chdir("/Research/PlantSeg/PlantSeg_Q1_Research")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

PY = "/home/ice/miniforge3/envs/plantseg-q1/bin/python"
LOG = "logs/step10_pipeline.log"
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


log("=== Step 10 pipeline notebook started ===")
""")

md("## Step 0 — wait for the GPU to be free")
code(r"""
import torch

MIN_FREE_MIB = 10200
POLL_S = 120

def free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    return min(int(x) for x in out)

waited = 0
while free_mib() < MIN_FREE_MIB:
    if waited % 1800 == 0:
        log(f"waiting for GPU: {free_mib()} MiB free, need {MIN_FREE_MIB} MiB (waited {waited // 60} min)")
    time.sleep(POLL_S)
    waited += POLL_S
log(f"GPU free: {free_mib()} MiB -- proceeding")
assert torch.cuda.is_available()
torch.backends.cudnn.benchmark = True
log(f"device={torch.cuda.get_device_name(0)}")
""")

md("## Step 1 — ensemble pseudo-labels on TRAIN (one-time, ~20-30 min)\n\n"
   "Skips re-generation if `data/pseudolabels/ensemble_train` already has one PNG per train image (so re-running "
   "this cell after an interruption is safe). TRAIN split only -- never touches val or test.")
code(r"""
PSEUDO_DIR = "data/pseudolabels/ensemble_train"
import pandas as pd
n_train = len(pd.read_csv("/Research/PlantSeg/dataset/Metadata.csv", encoding="utf-8-sig").query("Split == 'Training'"))
have = len([f for f in os.listdir(PSEUDO_DIR) if f.endswith(".png")]) if os.path.isdir(PSEUDO_DIR) else 0
log(f"pseudo-labels present: {have}/{n_train}")
if have < n_train:
    rc = run(f"{PY} scripts/generate_ensemble_pseudolabels.py --out {PSEUDO_DIR} > logs/pseudolabels.log 2>&1")
    have = len([f for f in os.listdir(PSEUDO_DIR) if f.endswith(".png")])
    log(f"pseudo-labels after generation: {have}/{n_train}")
if have < n_train:
    raise SystemExit(f"pseudo-label generation incomplete ({have}/{n_train}) -- check logs/pseudolabels.log")
log("pseudo-labels complete")
""")

md("## Step 2 — smoke test the distillation config (2 iters, seconds) before committing real GPU-hours")
code(r"""
rc = run(f"{PY} -m src.trainers.train --config configs/full/A1_distill.yaml --smoke --smoke_iters 2 "
         f"> logs/smoke_A1_distill.log 2>&1")
ok = rc == 0 and os.path.exists("experiments/A1_distill_s0_smoke/summary.json")
log(f"A1_distill smoke test: {'OK' if ok else 'FAILED'} (see logs/smoke_A1_distill.log)")
if not ok:
    raise SystemExit("A1_distill smoke test failed -- stopping before the real run; check logs/smoke_A1_distill.log")
""")

md("## Step 3 — train the 5 new runs (~52 GPU-h total: ~9h x4 seeds + ~12h distillation)\n\n"
   "Reuses `scripts/run_queue_retry2.sh` (same retry/resume queue as every other multi-seed run in this repo). "
   "One run at a time; safe to re-run this cell after an interruption (already-finished runs are skipped).")
code(r"""
STEP10_CONFIGS = [
    "configs/full/A0_baseline_seed3.yaml",
    "configs/full/A0_baseline_seed4.yaml",
    "configs/full/A1_clshead_seed3.yaml",
    "configs/full/A1_clshead_seed4.yaml",
    "configs/full/A1_distill.yaml",
]
STEP10_RUNS = ["A0_baseline_seed3", "A0_baseline_seed4", "A1_clshead_seed3", "A1_clshead_seed4", "A1_distill_s0"]

log("=== Step 3: training 5 new runs ===")
rc = run("bash scripts/run_queue_retry2.sh " + " ".join(STEP10_CONFIGS))
for run_name in STEP10_RUNS:
    ok = os.path.exists(f"experiments/{run_name}/summary.json")
    log(f"  {run_name}: {'done' if ok else 'NOT DONE'}")
    if ok:
        last = f"checkpoints/{run_name}/last.pth"
        if os.path.exists(last):
            os.remove(last)
            log(f"  freed disk: removed {last} (best_*.pth kept)")
missing = [r for r in STEP10_RUNS if not os.path.exists(f"experiments/{r}/summary.json")]
if missing:
    raise SystemExit(f"these runs did not finish after retries: {missing} -- check logs/<run>.log, then re-run this cell")
log("all 5 new runs finished")
""")

md("## Step 4 — VAL sweeps for the 5 new runs (~5 GPU-h)")
code(r"""
log("=== Step 4: val sweeps ===")
rc = run("bash scripts/post_eval.sh " + " ".join(STEP10_RUNS))
log(f"post_eval.sh exit {rc}")
""")

md("## Step 5 — re-rank on VAL, regenerate the locked plan (CPU, minutes)\n\n"
   "`scripts/select_final.py` re-scans every `results/eval/*/metrics.json` (including the 5 new runs) and "
   "`scripts/final_plan.py` regenerates `results/final/plan.json` / `results/final/test_commands.sh`. The new "
   "seed3/seed4 runs fold into the existing A0_baseline/A1_clshead families (same pre-declared selection rule, "
   "just extended to 5 seeds); A1_distill is a new family, added as an ablation-style single-run entry.")
code(r"""
log("=== Step 5: ranking + locked plan ===")
run(f"{PY} scripts/select_final.py")
run(f"{PY} scripts/final_plan.py")
plan = json.load(open("results/final/plan.json"))
log(f"plan.json written: proposed_family={plan.get('proposed_family')}, "
    f"n_test_runs={len(plan.get('test_runs', []))}, n_ablation_runs={len(plan.get('ablation_runs', []))}")
""")

md("## Step 6 — locked test evaluation, ONCE per new run only\n\n"
   "`test_commands.sh` is regenerated for every run every time (that is how the existing pipeline already works), "
   "so this cell filters it down to just the lines mentioning the 5 new run names before executing -- the already "
   "-locked results for every pre-existing run (A0_baseline_s0, A1_clshead_s0, A6_hierarchical_*, etc.) are never "
   "re-run or re-touched.")
code(r"""
log("=== Step 6: locked test evaluation for the 5 new runs ===")
all_lines = open("results/final/test_commands.sh").read().splitlines()
new_lines = [l for l in all_lines if any(r in l for r in STEP10_RUNS)]
log(f"{len(new_lines)} of {len(all_lines)} test_commands.sh lines mention a new run; running only those")
script = "\n".join(["#!/usr/bin/env bash", 'cd "$(dirname "$0")/../.."',
                    "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"] + new_lines) + "\n"
open("results/final/test_commands_step10.sh", "w").write(script)
rc = run("bash results/final/test_commands_step10.sh")
log(f"test_commands_step10.sh exit {rc}")
for r in STEP10_RUNS:
    for tag in ("tta", "plain"):
        ok = os.path.exists(f"results/final/test/{r}_{tag}/metrics.json")
        log(f"  {r}_{tag}: {'done' if ok else 'missing'}")
""")

md("## Step 7 — regenerate every table and figure")
code(r"""
log("=== Step 7: regenerating tables and figures ===")
run(f"{PY} scripts/summarize_final.py")
run(f"{PY} scripts/make_tables.py")
run(f"{PY} scripts/make_figures.py")
log("tables and figures regenerated with the 5 new runs included")
""")

md("## Final summary")
code(r"""
log("=== Step 10 pipeline notebook finished ===")
s = __import__("pandas").read_csv("results/tables/test_seed_summary.csv")
summary = dict(
    runs_trained=STEP10_RUNS,
    all_test_evaluated=bool(all(os.path.exists(f"results/final/test/{r}_{t}/metrics.json")
                                for r in STEP10_RUNS for t in ("tta", "plain"))),
    seed_summary=s.to_dict(orient="records"),
    end=time.strftime("%Y-%m-%d %H:%M:%S"),
)
print(json.dumps(summary, indent=2, default=str))
json.dump(summary, open("results/final/step10_pipeline_summary.json", "w"), indent=2, default=str)
log("summary written to results/final/step10_pipeline_summary.json")
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "plantseg-q1", "language": "python", "name": "plantseg-q1"},
    "language_info": {"name": "python"},
}

out = "paper/Step10_distill_extra_seeds_pipeline.ipynb"
nbf.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
