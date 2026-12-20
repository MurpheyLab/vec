---
venue: ICRA
year: 2026
repo: MurpheyLab__vec
url: https://github.com/MurpheyLab/vec
commit: 9f12b38
paper: Volumetric Ergodic Control
languages: Python (Jupyter notebooks, JAX, LQRax)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/nbtools.py, docker/run_tutorials.py, docker/benchmark.py
base_image: python:3.12-slim
gpu_required: optional
data: bundled (tutorials/2d_agent and tutorials/2d_target point clouds, 1000 points each)
demo: "the three tutorial notebooks executed headless with nbconvert (point-cloud erasing, Gaussian erasing, LiDAR ground search), task metrics checked against the authors' stored outputs; plus a 10+10-trial VEC vs point-based baseline benchmark built from the same notebooks (paper Fig. 4 and Fig. 5)"
run_command: "docker build -t osrr/murpheylab__vec:demo . && docker run --rm --cpus=3 --gpus all osrr/murpheylab__vec:demo && docker run --rm --cpus=3 --gpus all osrr/murpheylab__vec:demo python3 /opt/vec/docker/benchmark.py --trials 10"
result: partial
result_detail: "Tutorials, 3 GPU runs: sword->lock coverage 1.0 at step 330/195/135 (authors' notebook 217), fire on Gaussian 0.95 at 155/142/153 (124), ground search 3/3 targets at step 59/59/59 (59; found steps [59 6 19] in run 3, identical to the stored output; CPU 61); ergodic metric falls 7-14x (erasing) and about 2x (ground search); [demo] RESULT: PASS. Benchmark, 10 randomized trials per task: erasing VEC 10/10 within 400 steps (mean 232) vs baseline 1/10 (paper 25/25 vs 9/25); ground search VEC 10/10 within 200 and 9/10 within 100, mean 57 steps vs baseline 9/10, 4/10, mean 96 (paper 25/25 vs 22/25, 24/25 vs 14/25, about half the steps); 234/184 ms per step VEC vs 81/150 ms baseline (paper 132/240 vs 87/158). Aerial-search benchmark and the paper's benchmark scripts are not released; 10 instead of 25 trials, own randomization."
fixes: "notebooks read the bundled point clouds instead of raw.githubusercontent.com (patched in memory, upstream files untouched); headless execution with nbconvert and the inline Matplotlib backend; timing / result cells inserted after the MPC loop; benchmark: pivot, target/tool pair, Gaussian mixture, targets and start pose randomized by the replication (paper's randomization code not released); baseline = the notebooks' commented-out point-based line vmap(fks_x)"
image_size: 6.7 GB
build_minutes: 10
work_minutes: 120
date: "2026-12-20"
---

## Summary

Partial, close to success. The repository contains only the three tutorial notebooks of
the paper (JAX + LQRax, receding-horizon iLQR on the volumetric ergodic metric). All three
run headless in Docker on the RTX 3090 (and on CPU) and complete their tasks with numbers
close to the outputs stored in the authors' notebooks; the ground-search tutorial is
identical in all three GPU runs to the stored result (all targets at step 59; per-target steps [59 6 19] exactly in run 3). The paper's quantitative
results (Fig. 4 erasing and Fig. 5 ground-search benchmarks, 25 randomized trials each, and
Fig. 6 aerial search) come from benchmark code that is **not** in the repository. I built a
smaller benchmark from the tutorial code (10 trials per task, my own randomization, the
point-based baseline from the line the notebooks leave commented out). It reproduces the
paper's direction and rough size of effect: VEC completes every trial and needs far fewer
steps than the point-based baseline. It is partial because the paper's own benchmark
scripts, trial set and aerial-search task are not available, and I ran 10 trials, not 25.

## Repository

- `tutorials/erasing_mpc_samples.ipynb`: erase the `lock` point cloud with the `sword` tool
  (double integrator in x, y, theta; pivot = tool centroid), stop at coverage 1.0, max 500 steps.
- `tutorials/erasing_mpc_gaussian.ipynb`: erase a 3-component Gaussian mixture with the `fire`
  tool, stop at coverage 0.95.
- `tutorials/groundserach_mpc.ipynb`: second-order differential drive with a forward LiDAR fan
  (15 x 15 samples, 0.3 range, +-30 deg), find the 3 mixture means (detection radius 0.01).
- `tutorials/2d_agent/*.txt`, `tutorials/2d_target/*.txt`: 10 shapes, 1000 points each.
- Each notebook: `numk = 20` (400 Fourier coefficients), horizon 50 steps at dt 0.05, 30 iLQR
  iterations with a 20-step line search per MPC step. Dependencies (not pinned upstream):
  jax, lqrax, matplotlib, imageio, tqdm. The notebooks download the shape files from
  raw.githubusercontent.com and `%pip install lqrax` if it is missing.
- The paper (arXiv 2511.11533) also reports a 12-DOF
  quadcopter aerial-search benchmark and Franka erasing experiments: not in the repository.

## Steps

1. Read the README, the three notebooks (code and stored outputs) and the paper. The stored
   outputs give the targets for the tutorials: `Covered 1.0000 of target at step 217`
   (samples), `Covered 0.9505 of target at step 124` (Gaussian), `All targets found at step 59`,
   `Found steps: [59 6 19]` (ground search), all on `cuda:0`.
2. **Pass criteria, written before the first run.**
   - Tutorials (`docker/run_tutorials.py`): each notebook completes its own stop condition
     (coverage 1.0 / coverage >= 0.95 / 3 of 3 targets), in at most twice the authors' stored
     step count (217 / 124 / 59), and the volumetric ergodic metric at the end of the run is
     lower than at the start.
   - Benchmark (`docker/benchmark.py`): paper Fig. 4 and Fig. 5 claims, qualitatively: VEC
     completes at least as many trials as the point-based baseline within the small budget
     (400 steps erasing, 100 steps ground search) and needs fewer steps on average (failures
     counted at the budget). Paper numbers are listed next to ours for comparison only.
3. Image: `python:3.12-slim` with `jax[cuda12]==0.10.0` (released 2026-04-16, the repo's
   last commit is 2026-04-27), `lqrax==0.0.6`, nbconvert 7.16, Matplotlib 3.10, imageio +
   imageio-ffmpeg (for the notebooks' mp4 videos). A quick check showed that
   `jax.jit(..., device=...)`, which the notebooks use, still works in 0.10.0. Pip installs
   only, so `MAKEFLAGS=-j3` has nothing to compile; containers always ran with `--cpus=3`.
   Build: 10 min (mostly 3 GB of CUDA wheels), image 6.67 GB. Non-root user `vec`.
4. `docker/nbtools.py` loads each notebook, replaces
   `urllib.request.urlopen(f"https://raw.githubusercontent.com/.../tutorials/...")` by the
   bundled path, inserts a timing cell around the MPC loop cell that prints
   `[vec] loop_s=... steps=... ms_per_step=... erg_first=... erg_last=...`, and executes the
   notebook with nbconvert's `ExecutePreprocessor`. Executed notebooks and videos go to
   `$VEC_OUT` or a temporary directory. The upstream files are not modified.
5. First GPU run: all three PASS, but the executed notebooks had no figures because the image
   sets `MPLBACKEND=Agg`, which the kernel inherits. Fixed by giving the kernel the inline
   backend (`module://matplotlib_inline.backend_inline`) in `nbtools.execute`; the second run
   stores the figures (3 PNG outputs in the samples notebook). Also silenced nbformat's
   `MissingIDFieldWarning` (the upstream notebooks have no cell ids).
6. Benchmark script. First try failed with `KeyError` because the ground-search notebook's
   volumetric line has no trailing comment; the swap now matches
   `    fk_traj = vmap(fks_x_footprint)(x_traj)` in all notebooks and replaces it with
   `vmap(fks_x)` for the baseline (same dynamics, iLQR, barrier and task metric; only the
   planning metric uses the pivot / robot position instead of the volumetric samples).
   Randomization (seeded, identical for both methods):
   - erasing: trial i uses target `[airplane, eifeltower, fire, heart, lock][i % 5]` and tool
     `[scissors, star, sword, thunder, trophy][(i + i // 5) % 5]` (the paper's 5 x 5 sets), a
     random tool point as the pivot (paper: "we randomize the pivot point"), start at the
     notebook's (0.3, 0.3); budget 400 steps (the paper's fixed budget; the paper's
     completion-time axis goes to 1000 steps, which I did not run).
   - ground search: random mixture means in [0.2, 0.8]^2, variances in [0.003, 0.01] with
     correlation in [-0.5, 0.5], the paper's fixed weights 0.5 / 0.2 / 0.3 (as in the
     notebook), 3 targets sampled from the mixture, random start position and heading;
     budget 200 steps, success also counted within the paper's 100-step budget.
   One run of 10 + 10 trials per method took 29.5 min on the GPU (see the run logs).
7. Second GPU run of the tutorials (run-to-run variation, see Result), then a CPU-only run
   with `-e NVIDIA_VISIBLE_DEVICES=void`. On 3 CPUs the samples notebook had not finished
   after 13 min, so I stopped it and ran only the ground-search notebook on CPU:
   PASS, all targets at step 61, 10.1 s per MPC step (58x the GPU).
   A CPU-only path exists but the full tutorial set would take well over an hour.
8. Final image rebuilt (Dockerfile comment only) and the default demo run once more:
   PASS, 3/3.

## Result

### Tutorials (from the run logs)

```
[demo] erasing_mpc_samples.ipynb: PASS (task value 1.0, step 330, authors' step 217, ergodic metric 0.0804462 -> 0.00888668, 231.6 ms/step)
[demo] erasing_mpc_gaussian.ipynb: PASS (task value 0.9504, step 155, authors' step 124, ergodic metric 0.044571 -> 0.00359338, 236.6 ms/step)
    All targets found at step 59.
    Found steps: [59  6 20]
[demo] groundserach_mpc.ipynb: PASS (task value 1.0, step 59, authors' step 59, ergodic metric 0.119049 -> 0.0562479, 173.7 ms/step)
[demo] RESULT: PASS (3/3 tutorials met the criterion)
```

| Notebook | Authors' stored output | GPU run 1 | GPU run 2 | GPU run 3 (final image) | CPU run |
| --- | --- | --- | --- | --- | --- |
| erasing_mpc_samples (sword -> lock), coverage 1.0 at step | 217 | 330 | 195 | 135 | stopped after 13 min (not finished) |
| erasing_mpc_gaussian (fire), coverage 0.95 at step | 124 | 155 | 142 | 153 | not run |
| groundserach_mpc, all 3 targets at step (per-target steps) | 59 ([59 6 19]) | 59 ([59 6 20]) | 59 ([59 5 20]) | 59 ([59 6 19], same as stored) | 61 ([61 6 21]) |
| ergodic metric first -> last (samples / Gaussian / ground) | not printed | 0.080->0.0089 / 0.045->0.0036 / 0.119->0.056 | 0.080->0.0107 / 0.045->0.0031 / 0.119->0.063 | 0.080->0.0112 / 0.045->0.0041 / 0.119->0.071 | - / - / 0.118->0.064 |
| ms per MPC step (samples / Gaussian / ground) | not printed | 232 / 237 / 174 | 234 / 237 / 174 | 236 / 235 / 175 | - / - / 10127 |

The ground-search final figure is visually the same as the authors' stored one (same path,
same order of detections). The erasing runs differ in step count between two identical GPU
runs (330, 195 and 135 for the same notebook); the closed loop amplifies tiny floating-point
differences (non-deterministic GPU reductions). The authors' 217 lies inside the range of our three runs.

### Benchmark (from the run logs and `benchmark.json`)

```
[bench] erasing  vec      completed 10/10 within 400 steps, 10/10 within 400; mean steps (completed) 232.4, mean steps (failures counted as 400) 232.4; 233.9 ms/step
[bench] erasing  baseline completed 1/10 within 400 steps, 1/10 within 400; mean steps (completed) 256.0, mean steps (failures counted as 400) 385.6; 80.5 ms/step
[bench] ground   vec      completed 10/10 within 200 steps, 9/10 within 100; mean steps (completed) 57.4, mean steps (failures counted as 200) 57.4; 184.3 ms/step
[bench] ground   baseline completed 9/10 within 200 steps, 4/10 within 100; mean steps (completed) 96.2, mean steps (failures counted as 200) 106.6; 149.6 ms/step
[bench] RESULT: PASS (VEC completes at least as many trials as the point-based baseline within the small budget and needs fewer steps on average)
```

| Quantity | Paper (25 trials, its own benchmark) | Ours (10 trials, replication benchmark) |
| --- | --- | --- |
| Erasing: VEC success within 400 steps (Fig. 4 right) | 25/25 | 10/10 |
| Erasing: baseline success within 400 steps (Fig. 4 right) | 9/25 | 1/10 |
| Erasing: VEC completion time (Fig. 4 left) | < half of the baseline's | mean 232 steps (range 123-382); baseline 1 completion (256 steps), 9 not done by 400 |
| Erasing: ms per step VEC / baseline (Sec. V-C) | 132 / 87 | 234 / 81 |
| Ground search: success within 100 steps VEC / baseline (Fig. 5 right) | 24/25 / 14/25 | 9/10 / 4/10 |
| Ground search: completion VEC / baseline (Fig. 5 left) | 25/25 / 22/25 (budget not stated) | 10/10 / 9/10 within 200 |
| Ground search: mean steps VEC vs baseline | "on average half as many" | 57 vs 96 completed (0.60x), 57 vs 107 with the failure at 200 (0.54x) |
| Ground search: ms per step VEC / baseline (Sec. V-D) | 240 / 158 | 184 / 150 |
| Control frequency (Sec. V-B): double integrator / diff drive | 8.3 Hz / 9.5 Hz | 4.3 Hz / 5.7 Hz (GPU, tutorials) |
| Aerial search (Fig. 6) | 25/25 vs 19/25 | not released, not run |

The ergodic metric decreased in every VEC trial (e.g. erasing 0.17 -> 0.027,
ground search 0.14 -> 0.050; paper Fig. 3 shows the same decrease, over 1000 steps).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/MurpheyLab__vec.git
cd MurpheyLab__vec
docker build -t osrr/murpheylab__vec:demo .
# three tutorials (about 5 min on an RTX 3090); executed notebooks, figures and mp4 videos in ./out
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 --gpus all -e VEC_OUT=/out -v "$PWD/out:/out" osrr/murpheylab__vec:demo
# CPU only (works but slow: about 10 s per MPC step on 3 CPUs)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/murpheylab__vec:demo
# VEC vs point-based baseline benchmark (10 trials per task, about 30 min on the GPU; 25 = paper's count)
docker run --rm --cpus=3 --gpus all -e VEC_OUT=/out -v "$PWD/out:/out" osrr/murpheylab__vec:demo \
  python3 /opt/vec/docker/benchmark.py --trials 10
```

## Limitations / notes

- The paper's benchmark code (25 randomized trials, completion times up to 1000 steps) and
  the aerial-search quadcopter benchmark are not in the repository; the benchmark here is my
  reconstruction from the tutorial notebooks, with my own randomization ranges, start poses
  and budgets (erasing 400, ground search 200). Only 10 trials per task, one seed.
- The erasing baseline did worse here (1/10 within 400 steps) than in the paper (9/25).
  The protocols differ (10 vs 25 trials, our own randomization); the cause is not confirmed.
- Per-step times are about 1.8x the paper's for erasing (234 vs 132 ms) and below the paper's
  for ground search (184 vs 240 ms). The notebooks use 1000 tool points and the 225-point
  LiDAR fan; the paper says 1000 points for both. GPUs differ (authors' GPU not stated).
- Closed-loop runs on the GPU are not bit-reproducible: the same notebook took 330, 195 and 135
  steps in three runs. The authors' notebook values are single runs too.
- The baseline uses the point-based metric for planning but still erases with the full tool
  footprint (the notebooks' `covered_now`), as the paper describes.
- The Franka experiments need the robot; not attempted.

## Reviewer note (2026-12-20)
- **Checks:**
  - The three GPU tutorial runs in the run logs each print `[demo] RESULT: PASS (3/3 tutorials met the criterion)`.
  - The benchmark run log ends with `[bench] RESULT: PASS`.
  - The repository ships only tutorials/ (3 notebooks plus point clouds): no benchmark scripts and no aerial-search code.
- **Partial is right:** the paper's Fig. 4-6 statistics come from unreleased benchmark code, so our 10-trial benchmark is a re-implementation with our own randomization. It shows the same direction as the paper, but not the same protocol. The tutorial outputs match the authors' stored notebook outputs; ground search matches exactly.
- **Erasing baseline:** 1/10 here vs 9/25 in the paper. The cause is not confirmed.
