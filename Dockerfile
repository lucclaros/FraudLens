# One image for the API and the dashboard; compose.yaml chooses the command.
# It holds code and pinned dependencies only: no data, no model, no reports.
FROM python:3.12.0-slim-bookworm@sha256:19a6235339a74eca01227b03629f63b6f5020abc21142436eced6ec3a9839a76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt && pip check

COPY .streamlit/config.toml .streamlit/config.toml
COPY fraudlens/ fraudlens/

RUN useradd --create-home --uid 10001 fraudlens
USER fraudlens

CMD ["python", "-m", "fraudlens.api"]
