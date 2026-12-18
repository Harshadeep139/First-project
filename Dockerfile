FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY app/ ./app/
COPY src/ ./src/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY models/ ./models/
COPY prompts/ ./prompts/
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/help_center.json ./data/help_center.json

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
