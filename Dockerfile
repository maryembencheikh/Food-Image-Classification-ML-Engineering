FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api/ ./api/
COPY src/ ./src/
COPY artifacts/ ./artifacts/

# Fail the build, not the first request, if the checkpoint is missing, corrupt
# or still a Git LFS pointer.
RUN python -c "from api.main import load_model; load_model()"

EXPOSE 8000

# Render injects PORT at runtime; fall back to 8000 for local use.
# "exec" makes uvicorn PID 1 so it receives SIGTERM and shuts down cleanly.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
