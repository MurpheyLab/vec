# Headless replication image for "Volumetric Ergodic Control" (ICRA 2026), MurpheyLab/vec.
#
# The repository ships three Jupyter tutorials (JAX + LQRax). This image runs them headless
# with nbconvert, using the point clouds bundled in tutorials/2d_agent and tutorials/2d_target
# instead of downloading them from raw.githubusercontent.com, and checks the task metrics
# printed by each notebook. A second script runs a small VEC vs point-based baseline benchmark
# built from the same notebook code (the paper's Fig. 4 / Fig. 5 comparison, fewer trials).
#
# Build (from the repository root):
#   docker build -t osrr/murpheylab__vec:demo .
#
# Run the three tutorials on the GPU (prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --name osrr_vec --cpus=3 --gpus all osrr/murpheylab__vec:demo
# CPU-only (works, but about 10 s per MPC step on 3 CPUs instead of 0.2 s on the GPU):
#   docker run --rm --name osrr_vec --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/murpheylab__vec:demo
# Keep the executed notebooks, plots and videos:
#   docker run --rm --cpus=3 --gpus all -e VEC_OUT=/out -v "$PWD/out:/out" osrr/murpheylab__vec:demo
# VEC vs baseline benchmark (erasing: N random tool/target/pivot trials; ground search: N trials):
#   docker run --rm --cpus=3 --gpus all osrr/murpheylab__vec:demo \
#     python3 /opt/vec/docker/benchmark.py --trials 10
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MAKEFLAGS=-j3 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

# Versions of the paper's era (repository commit of 2026-04-27): JAX 0.10.0 (2026-04-16)
# with the CUDA 12 wheels (falls back to CPU when no GPU is visible), lqrax 0.0.6.
RUN pip install \
        "jax[cuda12]==0.10.0" \
        lqrax==0.0.6 \
        "numpy<2.4" \
        matplotlib==3.10.* \
        imageio==2.37.* \
        imageio-ffmpeg==0.6.* \
        tqdm \
        ipywidgets \
        nbformat \
        nbconvert==7.16.* \
        ipykernel

COPY . /opt/vec
RUN useradd -m -u 1000 vec && chown -R vec:vec /opt/vec
USER vec
WORKDIR /home/vec

CMD ["python3", "/opt/vec/docker/run_tutorials.py"]
