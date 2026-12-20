"""Helpers to run the VEC tutorial notebooks headless with local data and small overrides.

The upstream notebooks are never modified on disk: they are loaded, patched in memory
(local point clouds instead of raw.githubusercontent.com, optional parameter overrides)
and executed with nbconvert in an output directory.
"""
import os
import re
import tempfile

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

REPO = os.environ.get("VEC_REPO", "/opt/vec")
TUTORIALS = os.path.join(REPO, "tutorials")
RAW_URL = "https://raw.githubusercontent.com/MurpheyLab/vec/refs/heads/main/tutorials/"
LOOP_MARK = "Run the closed-loop MPC control loop"
RESULT_PREFIX = "[vec] "


def out_dir():
    """Output directory: $VEC_OUT if set, otherwise a fresh temporary directory."""
    path = os.environ.get("VEC_OUT") or tempfile.mkdtemp(prefix="vec_out_")
    os.makedirs(path, exist_ok=True)
    return path


def load(name):
    return nbformat.read(os.path.join(TUTORIALS, name), as_version=4)


def localize(nb):
    """Read the bundled point clouds instead of downloading them."""
    for cell in nb.cells:
        if cell.cell_type != "code" or RAW_URL not in cell.source:
            continue
        src = cell.source.replace(
            'urllib.request.urlopen(f"' + RAW_URL, '(f"' + TUTORIALS + "/")
        cell.source = src
    return nb


def find_cell(nb, text):
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and text in cell.source:
            return i
    raise KeyError(text)


def insert_after(nb, text, source):
    nb.cells.insert(find_cell(nb, text) + 1, nbformat.v4.new_code_cell(source))


def replace_in(nb, text, old, new):
    cell = nb.cells[find_cell(nb, text)]
    if old not in cell.source:
        raise KeyError(old)
    cell.source = cell.source.replace(old, new)


def drop_cells(nb, texts):
    nb.cells = [c for c in nb.cells
                if not (c.cell_type == "code" and any(t in c.source for t in texts))]


def add_timing(nb):
    """Time the closed-loop MPC cell and print a summary line after it."""
    i = find_cell(nb, LOOP_MARK)
    nb.cells.insert(i, nbformat.v4.new_code_cell("import time as _time\n_t_loop = _time.time()"))
    nb.cells.insert(i + 2, nbformat.v4.new_code_cell(
        "_t_loop = _time.time() - _t_loop\n"
        "print('" + RESULT_PREFIX + "loop_s=%.2f steps=%d ms_per_step=%.1f erg_first=%.6g erg_last=%.6g' % ("
        "_t_loop, num_timestep, 1000.0 * _t_loop / max(num_timestep, 1), erg_log[0], erg_log[-1]))"))


def execute(nb, workdir, timeout=7200):
    # The image sets MPLBACKEND=Agg for scripts; the kernel needs the inline backend so that
    # the notebooks' plt.show() figures are stored in the executed notebooks (still headless).
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    ep = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": workdir}})
    return nb


def text_outputs(nb):
    """All stream/text outputs of the code cells, joined."""
    chunks = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream" and out.get("name") == "stdout":
                chunks.append(out.get("text", ""))
    return "".join(chunks)


def parse_kv(text):
    """Parse the '[vec] k=v ...' lines into a dict of floats."""
    vals = {}
    for line in text.splitlines():
        if line.startswith(RESULT_PREFIX):
            for key, val in re.findall(r"(\w+)=([-+0-9.eE]+)", line):
                vals[key] = float(val)
    return vals
