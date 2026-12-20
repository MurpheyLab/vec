"""Run the three VEC tutorial notebooks headless and check their task metrics.

Pass criterion per notebook (fixed before the first run), compared with the outputs stored
in the upstream notebooks (authors' run on a CUDA GPU):
  erasing_mpc_samples   coverage 1.0 of the lock point cloud (sword tool) within the
                        notebook's 500-step budget and in at most 2x the authors' 217 steps
  erasing_mpc_gaussian  coverage >= 0.95 of the Gaussian mixture (fire tool), at most 2x
                        the authors' 124 steps
  groundserach_mpc      3/3 targets found by the LiDAR footprint, at most 2x the authors'
                        59 steps
  all                   the volumetric ergodic metric at the end is lower than at the start
Prints one "[demo] RESULT: PASS|FAIL" line and exits 0|1.
"""
import os
import re
import sys
import warnings

import nbformat

import nbtools

CASES = [
    # notebook, regex on the notebook output giving (value, step), check, authors' step
    ("erasing_mpc_samples.ipynb", r"Covered ([0-9.]+) of target at step (\d+)",
     lambda v: v >= 1.0, 217),
    ("erasing_mpc_gaussian.ipynb", r"Covered ([0-9.]+) of target at step (\d+)",
     lambda v: v >= 0.95, 124),
    ("groundserach_mpc.ipynb", r"All targets found at step (\d+)",
     None, 59),
]


def run_case(name, pattern, check, ref_step, out):
    nb = nbtools.localize(nbtools.load(name))
    nbtools.add_timing(nb)
    print(f"[demo] running {name} ...", flush=True)
    try:
        nbtools.execute(nb, out)
    except Exception as err:  # report the failing cell and keep going
        print(f"[demo] {name}: execution error: {str(err).splitlines()[0]}")
        nbformat.write(nb, os.path.join(out, "executed_" + name))
        return False
    nbformat.write(nb, os.path.join(out, "executed_" + name))
    text = nbtools.text_outputs(nb)
    vals = nbtools.parse_kv(text)
    match = re.search(pattern, text)
    if match is None:
        print(f"[demo] {name}: task not completed within the step budget")
        ok_task, step, value = False, -1, None
    elif check is None:
        step, value = int(match.group(1)), 1.0
        ok_task = True
    else:
        value, step = float(match.group(1)), int(match.group(2))
        ok_task = check(value)
    ok_steps = 0 <= step <= 2 * ref_step
    ok_erg = vals.get("erg_last", 1e9) < vals.get("erg_first", 0.0)
    for line in text.splitlines():
        if line.startswith(("Covered", "Final coverage", "All targets", "Detected", "Found steps",
                            "Using device", nbtools.RESULT_PREFIX)):
            print(f"    {line}")
    ok = ok_task and ok_steps and ok_erg
    print(f"[demo] {name}: {'PASS' if ok else 'FAIL'} (task value {value}, step {step}, "
          f"authors' step {ref_step}, ergodic metric {vals.get('erg_first')} -> "
          f"{vals.get('erg_last')}, {vals.get('ms_per_step', float('nan')):.1f} ms/step)",
          flush=True)
    return ok


def main():
    warnings.filterwarnings("ignore", message="Cell is missing an id field")
    out = nbtools.out_dir()
    print(f"[demo] outputs (executed notebooks, mp4 videos) in {out}")
    results = [run_case(*case, out) for case in CASES]
    passed = sum(results)
    status = "PASS" if passed == len(results) else "FAIL"
    print(f"[demo] RESULT: {status} ({passed}/{len(results)} tutorials met the criterion)")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
