# Multi-notebook serving image for the AIF-controller traffic experiments.
#
# Builds the aif_traffic package + its dependencies (marimo, matplotlib,
# numpy, pandas, jax) into a slim Python 3.11 image. The default command
# serves every notebook under notebooks/ at http://0.0.0.0:2718 via
# `marimo run`, headless, no token.
#
#   docker build -t aif-controller .
#   docker run --rm -p 2718:2718 aif-controller
#
# For sharing with collaborators, point a cloudflared tunnel at port 2718
# on the host. Cloudflared lives outside this image.

FROM python:3.11-slim

# uv from the official astral-sh image, no extra apt deps needed.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# MARIMO_DEPLOY marks the served notebooks as deployed
# (aif_traffic.notebook_io.is_deployed): the gif renders are hidden and the
# live PI plan search runs on a capped grid.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    MARIMO_DEPLOY=1

# Liberation Sans has Arial's metrics: the charts ask for Arial first and lay
# out the same with it (the slim image ships no Arial).
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so that notebook-only edits don't bust the
# dep layer cache.
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

# Importing pyplot once builds matplotlib's font cache into the image, so the
# first chart a visitor opens does not wait for it.
RUN uv sync --frozen --no-dev \
    && uv run --no-sync python -c "import matplotlib.pyplot"

COPY notebooks/ ./notebooks/

# The benchmark notebook reads the settings tuned per demand level and rebuilds
# the paper's ten-seed tables from the committed run summaries; the information
# and benchmark notebooks show the paper's ten-seed results from the saved data.
COPY experiments/analysis.py experiments/lib.py experiments/paper_tables.py ./experiments/
COPY experiments/results/chosen.json experiments/results/summary.csv ./experiments/results/
COPY experiments/paper/communication_xyupd_data.pkl.gz \
     experiments/paper/controllers_xyupd_data.pkl.gz ./experiments/paper/

EXPOSE 2718

CMD ["uv", "run", "marimo", "run", "notebooks", \
     "--host", "0.0.0.0", "--port", "2718", "--headless"]
