# Stage 1: Builder (install dependencies and train model)
FROM python:3.11.9-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

COPY src/ src/
COPY main.py config.py ./
COPY data/train_FD001.txt data/train_FD001.txt
RUN python main.py

# Stage 2: Runtime
FROM python:3.11.9-slim

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Copy installed dependencies from builder
COPY --from=builder /root/.local /home/appuser/.local

# Copy application code
COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser api.py config.py ./

# Copy trained model and feature schema from builder
COPY --from=builder --chown=appuser:appuser /build/predictive_maintenance_model.pkl /build/predictive_maintenance_model_features.json ./

# Make sure scripts in .local are usable
ENV PATH=/home/appuser/.local/bin:$PATH

USER appuser

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
