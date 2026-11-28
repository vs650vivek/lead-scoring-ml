FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_PATH=/app/artifacts/model.joblib

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Train at build time so the image ships with a ready model.
RUN python -m lead_scoring.train --rows 20000 --out /app/artifacts

EXPOSE 8000
CMD ["uvicorn", "lead_scoring.api:app", "--host", "0.0.0.0", "--port", "8000"]
