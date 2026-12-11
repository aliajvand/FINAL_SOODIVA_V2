FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    SANJEH_AIRGAPPED=true

WORKDIR /app

RUN groupadd --system sanjeh \
    && useradd --system --gid sanjeh --create-home --home-dir /home/sanjeh sanjeh

COPY apps/api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=sanjeh:sanjeh apps/api /app/apps/api
COPY --chown=sanjeh:sanjeh artifacts /app/artifacts
COPY --chown=sanjeh:sanjeh data/processed /app/data/processed
COPY --chown=sanjeh:sanjeh docs/prd_srs /app/docs/prd_srs
RUN mkdir -p /app/experiments && chown -R sanjeh:sanjeh /app/experiments

USER sanjeh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)" || exit 1

CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
