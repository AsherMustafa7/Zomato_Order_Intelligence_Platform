FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=.

WORKDIR /app

# Install Python dependencies first so Docker caches the dependency layer.
# requirements.txt specifies --extra-index-url https://download.pytorch.org/whl/cpu
# so the lean CPU build of PyTorch is installed rather than multi-GB CUDA wheels.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, prompt templates, static metadata, and serialized models.
COPY src/ ./src/
COPY app/ ./app/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY prompts/ ./prompts/
COPY models/ ./models/
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/help_center.json ./data/help_center.json

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
