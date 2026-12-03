"""Experiment launcher (resumable: finished jobs are skipped).

Examples
--------
python run.py --exp main --repeats 5 --jobs 10
python run.py --exp ablation --tasks grading hgg_n1 --repeats 5
python run.py --exp all --repeats 5 --jobs 10
python run.py --exp main --tasks grading --repeats 1 --folds 0 --smoke   # quick test
"""
import json
from pathlib import Path
import argparse
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from src.pipeline import run_job  # noqa: E402

ALL_TASKS = ["grading", "hgg_n1", "hgg_n2"]
BASELINES = ["pca", "rfecv", "lasso", "mi", "mgmc", "bfcga", "2sgpw",
             "enet", "relieff", "boruta", "lgbm_sel", "xgb_sel", "pls", "ae", "mtgpsa", "m6gp"]


def experiment_jobs(exp, tasks, repeats, folds, smoke=False):
    jobs = []

    def add(task, method, opts=None, reps=None, **flags):
        for r in (repeats if reps is None else [x for x in reps if x in repeats]):
            for f in folds:
                j = dict(exp=exp, task=task, method=method, repeat=r, fold=f, opts=dict(opts or {}))
                if smoke:
                    j["opts"].setdefault("gp_cfg", {})["ngen"] = 3
                j.update(flags)
                jobs.append(j)

    for t in tasks:
        surv = t.startswith("hgg")
        if exp == "main":          # main comparison, survival prediction, stability, cost
            add(t, "ours", subsets=True, survival=surv)
            for b in BASELINES:
                if smoke and b in ("mgmc", "2sgpw"):
                    continue
                opts = {}
                add(t, b, opts, survival=surv)
            add(t, "xgb_direct")
            add(t, "lgbm_direct")
            if t == "hgg_n1":
                add(t, "surv_baselines")
        elif exp == "ablation":
            add(t, "abl_no_coverage", dict(gp_cfg=dict(use_coverage=False)))
            add(t, "abl_no_cdriven", dict(gp_cfg=dict(use_cdriven=False)))
            add(t, "abl_fixed_prob", dict(gp_cfg=dict(adaptive=False)))
            add(t, "abl_no_partition", dict(partition=False))
            add(t, "abl_std_gp", dict(gp="std"))
            add(t, "abl_single_rank", dict(ranking="xgb", match_k_from=None))
            add(t, "abl_no_hyb", dict(ranking="xgb_bag"))          # bagged XGBoost ranking only
            add(t, "abl_single_run", dict(n_runs=1))               # one MEFC run, no ensemble
        elif exp == "theta":       # fixed theta values
            for th in [0.1, 0.3, 0.5, 0.7, 0.9]:
                add(t, f"theta_{th}", dict(theta=th))
        elif exp == "theta_surv":  # fixed theta values on the HGG tasks, with the survival-time prediction
            for th in [0.1, 0.3, 0.5, 0.7, 0.9]:
                add(t, f"theta_{th}", dict(theta=th), survival=surv)
        elif exp == "theta_local":  # local sensitivity around the theta chosen in each training fold
            for r in repeats:       # (needs the results of --exp main)
                for f in folds:
                    main_f = Path(__file__).resolve().parent / "results" / "main" / t / "ours" / f"r{r}_f{f}.json"
                    th0 = float(json.load(open(main_f))["info"]["theta"])
                    for d in (-0.08, -0.05, -0.02, 0.02, 0.05, 0.08):
                        th = round(min(0.98, max(0.02, th0 + d)), 3)
                        jobs.append(dict(exp=exp, task=t, method=f"theta_loc{d:+.2f}", repeat=r, fold=f,
                                         opts=dict(theta=th), theta_star=th0, survival=surv))
        elif exp == "ngroups":     # n = 3 (eight survival groups), our method only
            add(t, "ours", survival=True)
        elif exp == "survival":    # standard survival models and metrics
            add(t, "surv_ext")
        elif exp == "hparam":      # one-at-a-time sensitivity of the other MEFC settings
            add(t, "hp_mu0.8", dict(pop_mu=0.8))
            add(t, "hp_mu1.6", dict(pop_mu=1.6))
            add(t, "hp_ngen30", dict(gp_cfg=dict(ngen=30)))
            add(t, "hp_ngen100", dict(gp_cfg=dict(ngen=100)))
            add(t, "hp_h6", dict(gp_cfg=dict(max_height=6)))
            add(t, "hp_h10", dict(gp_cfg=dict(max_height=10)))
        elif exp == "robust":      # GP random initialization and input perturbation (repeat 0)
            for s_ in (1, 2, 3, 4):
                add(t, f"rob_seed{s_}", dict(gp_seed_offset=s_), reps=[0])
                add(t, f"rob_noise{s_}", dict(perturb=[s_, 0.1]), reps=[0])
        elif exp == "ranking":     # alternative ranking methods
            add(t, "rank_rf", dict(ranking="rf", match_k_from="xgb"))
            add(t, "rank_mi", dict(ranking="mi", match_k_from="xgb"))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="main", choices=["main", "ablation", "theta", "theta_surv", "theta_local", "ngroups", "ranking", "hparam",
                                                   "robust", "survival", "all"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--methods", nargs="+", default=None, help="only run these methods")
    a = ap.parse_args()
    exps = (["main", "ablation", "theta", "theta_surv", "theta_local", "ngroups", "ranking", "survival", "hparam",
             "robust"] if a.exp == "all" else [a.exp])
    default_tasks = {"main": ALL_TASKS, "ablation": ["grading", "hgg_n1"], "theta": ALL_TASKS,
                     "ranking": ["grading", "hgg_n1"], "hparam": ["grading", "hgg_n1"], "robust": ALL_TASKS,
                     "survival": ["hgg_n1", "hgg_n2"], "theta_surv": ["hgg_n1", "hgg_n2"],
                     "theta_local": ALL_TASKS, "ngroups": ["hgg_n3"]}
    jobs = []
    for e in exps:
        jobs += experiment_jobs(e if not a.smoke else e, a.tasks or default_tasks[e],
                                list(range(a.repeats)), a.folds, a.smoke)
    if a.methods:
        jobs = [j for j in jobs if j["method"] in a.methods]
    if a.smoke:
        for j in jobs:
            j["exp"] = "smoke_" + j["exp"]
    # GP-heavy jobs first so the pool stays busy
    heavy = ("boruta", "mgmc", "2sgpw", "abl_no_partition", "theta_0.9", "theta_0.7", "relieff", "ae")
    jobs.sort(key=lambda j: (j["method"] not in heavy, j["repeat"]))
    print(f"{len(jobs)} jobs, {a.jobs} workers", flush=True)
    t0 = time.time()
    done = 0
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
        for path, status in pool.imap_unordered(_safe, jobs):
            done += 1
            print(f"[{done}/{len(jobs)} {time.time() - t0:7.0f}s] {status} {path}", flush=True)


def _safe(job):
    try:
        return run_job(job)
    except Exception as e:  # keep the pool alive, log the failure
        import traceback
        msg = traceback.format_exc()
        print(msg, file=sys.stderr, flush=True)
        return f"{job['exp']}/{job['task']}/{job['method']}/r{job['repeat']}_f{job['fold']}", f"FAIL {e!r}"


if __name__ == "__main__":
    main()
