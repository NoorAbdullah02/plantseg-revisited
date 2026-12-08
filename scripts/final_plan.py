#!/usr/bin/env python
"""Turn the VAL ranking into the locked final-test plan (pre-declared rule, written BEFORE any test evaluation).

Rule: score = (val mIoU + val mAcc)/2. The best single-model inference configuration (checkpoint, fusion, flip,
multi-scale, eval short side, external classifier) is selected for the proposed model (A1 family). The same rule picks
each comparison run's checkpoint/config among ITS OWN val rows, restricted to the selected inference setting so the
comparison is like-for-like. A no-TTA (single-scale, no flip) variant of every test run is also evaluated.
Writes results/final/plan.json and results/final/test_commands.sh.
"""
import json
import os

import pandas as pd

d = pd.read_csv("results/tables/val_ranking.csv")
d = d[(d.prior_t == 0)]
d["run"] = d.runs.str.split(":").str[0]
single = d[d.n_models == 1].copy()
best = single.sort_values("score", ascending=False).iloc[0]
setting = dict(fusion=best.fusion, flip=bool(best.flip), ms=bool(best.ms),
               short_side=None if pd.isna(best.short_side) else int(best.short_side), ext_cls=bool(best.ext_cls))
proposed_family = best.run.split("_s")[0].replace("_seed1", "").replace("_seed2", "")


def pick(run):
    """Checkpoint/fusion for `run` chosen on ITS val rows; constraints relaxed step by step if a run lacks rows for the
    exact selected setting (e.g. seed runs never evaluated with the external classifier). The TEST command always
    applies the selected inference setting."""
    base = single[single.run == run]
    cands = [base[(base.flip == setting["flip"]) & (base.ms == setting["ms"]) & (base.ext_cls == setting["ext_cls"])],
             base[(base.flip == setting["flip"]) & (base.ms == setting["ms"]) & (~base.ext_cls)],
             base[~base.ext_cls], base]
    g = next((c for c in cands if len(c)), base)
    if setting["short_side"] is not None and (g.short_side == setting["short_side"]).any():
        g = g[g.short_side == setting["short_side"]]
    elif setting["short_side"] is None and g.short_side.isna().any():
        g = g[g.short_side.isna()]
    g = g[g.fusion == setting["fusion"]] if setting["fusion"] in set(g.fusion) else g
    if not len(g):
        return None
    r = g.sort_values("score", ascending=False).iloc[0]
    return dict(run=run, ckpt=f"checkpoints/{run}/best_{r.runs.split(':')[1]}.pth", fusion=r.fusion,
                val_mIoU=r.mIoU, val_mAcc=r.mAcc, val_score=r.score)


runs = sorted(set(single.run))
fam = lambda r: r.replace("_s0", "").replace("_seed1", "").replace("_seed2", "")
targets = [r for r in runs if fam(r) in ("A1_clshead", "A0_baseline")]
plan = dict(rule="max (val mIoU + val mAcc)/2", selected=best[["runs", "fusion", "flip", "ms", "short_side", "ext_cls",
                                                                 "mIoU", "mAcc", "score"]].to_dict(),
            setting=setting, test_runs=[p for p in (pick(r) for r in targets) if p],
            ablation_runs=[p for p in (pick(r) for r in runs if fam(r) not in ("A1_clshead", "A0_baseline")) if p])
ens = d[d.n_models > 1]
if len(ens):
    e = ens.sort_values("score", ascending=False).iloc[0]
    plan["best_ensemble"] = e[["eval_dir", "runs", "fusion", "flip", "ms", "ext_cls", "mIoU", "mAcc", "score"]].to_dict()
os.makedirs("results/final", exist_ok=True)
json.dump(plan, open("results/final/plan.json", "w"), indent=2, default=str)

PY = "/home/ice/miniforge3/envs/plantseg-q1/bin/python -m src.evaluation.evaluate --split test --i_confirm_final_test"
MS = "--scales 0.5 0.75 1.0 1.25 1.5 1.75"
tta = (" --flip" if setting["flip"] else "") + (f" {MS}" if setting["ms"] else "") + \
      (f" --short_side {setting['short_side']}" if setting["short_side"] else "")
lines = ["#!/usr/bin/env bash", "cd \"$(dirname \"$0\")/../..\"", "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]
if setting["ext_cls"]:
    ext = []
    for c in ("C0_cnb384", "C1_cnl384"):
        if os.path.exists(f"experiments/{c}/val_probs.csv"):
            a = json.load(open(f"experiments/{c}/args.json"))
            lines.append(f"/home/ice/miniforge3/envs/plantseg-q1/bin/python -m src.trainers.train_cls --backbone {a['backbone']} "
                         f"--res {a['res']} --name {c} --predict_test > logs/test_{c}.log 2>&1 || echo FAILED {c}")
            ext.append(f"experiments/{c}/test_probs.csv")
    tta += " --ext_cls " + " ".join(ext)
for p in plan["test_runs"] + plan["ablation_runs"]:
    is_main = p in plan["test_runs"]
    nb = "" if is_main and fam(p["run"]) in ("A1_clshead", "A0_baseline") and p["run"].endswith("_s0") else " --no_boundary"
    out = f"results/final/test/{p['run']}"
    # fusion modes that need an image head fall back to 'single' for models without one (A0 etc.)
    has_hier = "hier" in p["run"]
    fu = p["fusion"] if (p["fusion"] in ("none", "single") or "clshead" in p["run"] or has_hier
                         or setting["ext_cls"]) else "single"
    fu = "single" if (p["fusion"] in ("hier", "hier+pix") and not has_hier) else fu
    fm = "none single hier hier+pix" if has_hier else "none single"
    for tag, args in (("tta", f"--fusions {fm}{tta}{nb}"), ("plain", f"--fusions {fm} --no_boundary")):
        cmd = f"{PY} --ckpt {p['ckpt']} --fusion {fu} {args} --out {out}_{tag} > logs/test_{p['run']}_{tag}.log 2>&1"
        # retry (display-watchdog CUDA timeouts); a retry recomputes the same locked configuration
        lines.append(f"for i in 1 2 3; do {cmd} && break; echo RETRY {p['run']} {tag} $i; sleep 30; done; "
                     f"[ -f {out}_{tag}/metrics.json ] || echo FAILED {p['run']} {tag}")
if "best_ensemble" in plan:
    e = plan["best_ensemble"]
    cks = [f"checkpoints/{x.split(':')[0]}/best_{x.split(':')[1]}.pth" for x in e["runs"].split("+")]
    if all(os.path.exists(c) for c in cks):
        etta = (" --flip" if e["flip"] else "") + (f" {MS}" if e["ms"] else "")
        if e["ext_cls"]:
            ext = []
            for c in ("C0_cnb384", "C1_cnl384"):
                if os.path.exists(f"experiments/{c}/val_probs.csv"):
                    a_ = json.load(open(f"experiments/{c}/args.json"))
                    line = (f"[ -f experiments/{c}/test_probs.csv ] || /home/ice/miniforge3/envs/plantseg-q1/bin/python -m "
                            f"src.trainers.train_cls --backbone {a_['backbone']} --res {a_['res']} --name {c} --predict_test "
                            f"> logs/test_{c}.log 2>&1 || echo FAILED {c}")
                    lines.append(line); ext.append(f"experiments/{c}/test_probs.csv")
            etta += " --ext_cls " + " ".join(ext)
        cmd = (f"{PY} --ckpt {' '.join(cks)} --fusion {e['fusion']} --fusions none single cls cls+pix{etta} --no_boundary --offload "
               f"--out results/final/test/ENSEMBLE_tta > logs/test_ensemble.log 2>&1")
        lines.append(f"for i in 1 2 3; do {cmd} && break; sleep 30; done; [ -f results/final/test/ENSEMBLE_tta/metrics.json ] || echo FAILED ensemble")
open("results/final/test_commands.sh", "w").write("\n".join(lines) + "\n")
print(json.dumps(plan, indent=1, default=str))
