# syntax=docker/dockerfile:1

# wepr, as deployed.
#
# The image carries the code and the two committed data artifacts (the elevation
# grid and the station CSVs). It does NOT carry the generated artifacts -- the 60
# models, the metrics, the processed series and the figures, about 32 MB -- which
# are mounted at runtime. See `deploy/README.md` for why and how.

FROM python:3.11-slim

# Fail fast and log straight through to the container runtime rather than
# buffering, so `docker logs` shows a crash as it happens.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, as their own layer: requirements.txt changes far less often
# than the source, so an edit to a template does not reinstall scikit-learn.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# `pip install -e .` rather than `pip install .`, and this is not a style choice.
# `wepr.paths.ROOT` is `Path(__file__).resolve().parents[2]`, so it is the
# directory three levels above the installed `paths.py`. Installed editable from
# /app, that is /app and every data path resolves correctly. Installed normally
# the package lands in site-packages and ROOT would point somewhere meaningless.
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e .

COPY app/ ./app/
COPY run.py ./
# Committed data: the elevation grid (the map's land mask and covariate) and the
# GHCN station exports. Small, static, and in version control, so they belong in
# the image rather than in a volume.
COPY data/grid/ ./data/grid/
COPY data/validation/ ./data/validation/

# Mount points for the generated artifacts. Created here so the container starts
# with the right ownership even when a volume is empty -- an empty `models/` is a
# supported state: the app boots and /api/status reports what is missing.
RUN mkdir -p models reports data/processed data/raw app/static/figures

# Run as a non-root user. The app writes nothing at runtime, so it needs no write
# access to any of it.
RUN useradd --create-home --uid 10001 wepr && chown -R wepr:wepr /app
USER wepr

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status==200 else 1)"

# --preload is the important flag. The factory loads 60 models and builds a
# feature row per city at startup: about 5 seconds and 156 MB. Preloading does
# that ONCE in the parent and forks, so the workers share it copy-on-write
# instead of each paying the 156 MB and the 5 seconds over again.
#
# Threads rather than more workers for the same reason: a request is a dict
# lookup and a `predict` call, so it is short and mostly not CPU-bound, and the
# expensive state is already resident.
CMD ["gunicorn", "run:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--threads", "4", \
     "--preload", \
     "--timeout", "60", \
     "--access-logfile", "-", \
     "--error-logfile", "-"]
