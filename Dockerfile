# Use Alpine Linux for minimal base image
FROM python:3.10-slim as builder

WORKDIR /app

# Copy only requirements
COPY requirements.txt ./

# Create minimal venv with only required packages
RUN python -m venv /app/.venv --copies \
    && . /app/.venv/bin/activate \
    && pip install -r requirements.txt

# Runtime stage with minimal image
FROM python:3.10-alpine

# Install only runtime dependencies
RUN apk add --no-cache \
    docker-cli \
    libstdc++ \
    && adduser -D -u 1000 agent

# Copy only necessary files from builder
COPY --from=builder /app/.venv /app/.venv
WORKDIR /app

# Copy only Python files
COPY *.py ./

# Set ownership of application files only
RUN chown -R agent:agent /app

# Switch to non-root user
USER agent

# Add virtual environment to path
ENV PATH="/app/.venv/bin:$PATH"

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "from orchestrator import Orchestrator; print('Health check passed')" || exit 1

# Environment variables
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MODEL_CACHE_DIR=/app/model_cache \
    WORKSPACE_DIR=/app/workspace

# Create necessary directories
RUN mkdir -p /app/model_cache /app/workspace /app/logs

# Default command
CMD ["python", "demo.py"]
