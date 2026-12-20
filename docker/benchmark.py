"""Small VEC vs point-based baseline benchmark built from the tutorial notebooks.

Erasing (paper Sec. V-C, Fig. 4): targets airplane, eifeltower, fire, heart, lock x tools
scissors, star, sword, thunder, trophy (trial i -> target i % 5, tool (i + i // 5) % 5,
so 25 trials visit all 25 pairs and 5 or 10 trials still use every target and tool),
randomized pivot point on the tool, double-integrator dynamics; task = erase every target point (coverage 1.0); budget 400 steps (the paper's fixed budget).
Ground search (paper Sec. V-D, Fig. 5): Gaussian mixture with fixed weights and randomized
means/covariances, 3 targets sampled from it, randomized initial pose, differential drive
with a forward LiDAR footprint; task = find all 3 targets; budget 200 steps (success is
also reported within the paper's 100-step budget).
The baseline uses the same notebook, dynamics and iLQR, with the point-based Fourier basis
at the pivot / robot position (the line the notebooks leave commented out).
"""
import argparse
import json
import os
import re
import warnings
import sys

import numpy as np

import nbtools

TARGETS = ["airplane", "eifeltower", "fire", "heart", "lock"]
TOOLS = ["scissors", "star", "sword", "thunder", "trophy"]
VOL_LINE = "    fk_traj = vmap(fks_x_footprint)(x_traj)"
PNT_LINE = "    fk_traj = vmap(fks_x)(x_traj)  # [benchmark] point-based baseline; was:"
VIS_CELLS = ["Plot the starting configuration", "Plot the ergodic metric", "Visualize the trajectory",
             "Plot the initial and final", "video_frames", "video_path", "Visualization helpers"]


def erasing_notebook(trial, method, budget, rng):
    nb = nbtools.localize(nbtools.load("erasing_mpc_samples.ipynb"))
    target, tool = TARGETS[trial % 5], TOOLS[(trial + trial // 5) % 5]
    n_tool = np.loadtxt(os.path.join(nbtools.TUTORIALS, "2d_agent", tool + ".txt")).shape[0]
    pivot = int(rng.integers(n_tool))
    nbtools.insert_after(nb, 'agent_name = "sword"',
                         f'agent_name = "{tool}"\ntarget_name = "{target}"')
    nbtools.insert_after(nb, "rel_pos = agent_xy - agent_pivot_xy",
                         f"agent_pivot_xy = agent_xy[{pivot}]\nrel_pos = agent_xy - agent_pivot_xy")
    nbtools.replace_in(nb, LOOP_TEXT, "max_mpc_timestep = 500", f"max_mpc_timestep = {budget}")
    if method == "baseline":
        nbtools.replace_in(nb, "def fourier_metric", VOL_LINE, PNT_LINE)
    nbtools.drop_cells(nb, VIS_CELLS)
    nbtools.add_timing(nb)
    return nb, f"{tool}->{target} pivot#{pivot}", r"Covered ([0-9.]+) of target at step (\d+)"


def ground_notebook(trial, method, budget, rng):
    del trial
    nb = nbtools.load("groundserach_mpc.ipynb")
    means = rng.uniform(0.2, 0.8, size=(3, 2))
    covs = []
    for _ in range(3):
        sx, sy = rng.uniform(0.003, 0.01, size=2)
        rho = rng.uniform(-0.5, 0.5)
        cxy = rho * np.sqrt(sx * sy)
        covs.append([[sx, cxy], [cxy, sy]])
    covs = np.array(covs)
    weights = np.array([0.5, 0.2, 0.3])
    comp = rng.choice(3, size=3, p=weights)
    targets = np.array([rng.multivariate_normal(means[k], covs[k]) for k in comp])
    targets = np.clip(targets, 0.05, 0.95)
    x0 = rng.uniform(0.1, 0.9, size=2)
    theta0 = rng.uniform(-np.pi, np.pi)
    nbtools.insert_after(nb, "_theta0 = 0.0",
                         f"_x0 = jnp.array({x0.tolist()})\n_theta0 = {theta0!r}")
    nbtools.insert_after(nb, "num_targets = int(targets.shape[0])", (
        f"_means = jnp.array({means.tolist()})\n"
        f"_covs = jnp.array({covs.tolist()})\n"
        "def gaussian(x):\n"
        "    return 0.5 * mvn.pdf(x, _means[0], _covs[0]) + 0.2 * mvn.pdf(x, _means[1], _covs[1])"
        " + 0.3 * mvn.pdf(x, _means[2], _covs[2])\n"
        f"targets = jnp.array({targets.tolist()})\n"
        "num_targets = int(targets.shape[0])"))
    nbtools.replace_in(nb, LOOP_TEXT, "max_mpc_timestep = 500", f"max_mpc_timestep = {budget}")
    if method == "baseline":
        nbtools.replace_in(nb, "def fourier_metric", VOL_LINE, PNT_LINE)
    nbtools.drop_cells(nb, VIS_CELLS)
    nbtools.add_timing(nb)
    desc = f"x0=({x0[0]:.2f},{x0[1]:.2f},{theta0:.2f}) targets={np.round(targets, 2).tolist()}"
    return nb, desc, r"All targets found at step (\d+)"


LOOP_TEXT = nbtools.LOOP_MARK


def run_trial(task, trial, method, budget, seed, out):
    rng = np.random.default_rng(seed + 1000 * trial)  # same draw for both methods
    build = erasing_notebook if task == "erasing" else ground_notebook
    nb, desc, pattern = build(trial, method, budget, rng)
    nbtools.execute(nb, out)
    text = nbtools.text_outputs(nb)
    vals = nbtools.parse_kv(text)
    match = re.search(pattern, text)
    steps = int(match.groups()[-1]) + 1 if match else None
    return {"task": task, "trial": trial, "method": method, "desc": desc, "steps": steps,
            "ms_per_step": vals.get("ms_per_step"), "erg_first": vals.get("erg_first"),
            "erg_last": vals.get("erg_last")}


def summarize(rows, task, budget, small_budget):
    lines = []
    stats = {}
    for method in ("vec", "baseline"):
        sel = [r for r in rows if r["task"] == task and r["method"] == method]
        done = [r["steps"] for r in sel if r["steps"] is not None]
        small = [s for s in done if s <= small_budget]
        mean = float(np.mean(done)) if done else float("nan")
        capped = float(np.mean([r["steps"] or budget for r in sel])) if sel else float("nan")
        ms = float(np.mean([r["ms_per_step"] for r in sel if r["ms_per_step"]])) if sel else float("nan")
        stats[method] = (len(done), len(small), len(sel), capped)
        lines.append(f"[bench] {task:8s} {method:8s} completed {len(done)}/{len(sel)} within {budget} steps, "
                     f"{len(small)}/{len(sel)} within {small_budget}; mean steps (completed) {mean:.1f}, "
                     f"mean steps (failures counted as {budget}) {capped:.1f}; {ms:.1f} ms/step")
    return lines, stats


def main():
    warnings.filterwarnings("ignore", message="Cell is missing an id field")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=5, help="trials per task (25 = paper)")
    ap.add_argument("--tasks", default="erasing,ground")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = nbtools.out_dir()
    budgets = {"erasing": (400, 400), "ground": (200, 100)}
    rows = []
    for task in args.tasks.split(","):
        for trial in range(args.trials):
            for method in ("vec", "baseline"):
                row = run_trial(task, trial, method, budgets[task][0], args.seed, out)
                rows.append(row)
                print(f"[bench] {task} trial {trial:2d} {method:8s} {row['desc']}: steps={row['steps']} "
                      f"ms/step={row['ms_per_step']} erg {row['erg_first']} -> {row['erg_last']}",
                      flush=True)
    with open(os.path.join(out, "benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    ok = True
    for task in args.tasks.split(","):
        lines, stats = summarize(rows, task, *budgets[task])
        print("\n".join(lines))
        vec, base = stats["vec"], stats["baseline"]
        # Paper's qualitative claim: VEC completes at least as many trials and faster.
        ok = ok and vec[1] >= base[1] and vec[3] < base[3]
    print(f"[bench] results in {os.path.join(out, 'benchmark.json')}")
    print(f"[bench] RESULT: {'PASS' if ok else 'FAIL'} (VEC completes at least as many trials as the "
          "point-based baseline within the small budget and needs fewer steps on average)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
