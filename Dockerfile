# ============================================================
# Dockerfile — Intelligent Document Assistant
# ============================================================
# Build:  docker build -t rag-assistant .
# Run:    docker run -p 8501:8501 --env-file .env rag-assistant
# ============================================================

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies needed by some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker layer cache — only reinstalls when
# requirements.txt changes, not on every code change)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create directories the app writes to at runtime
RUN mkdir -p sample_docs uploaded_docs eval chroma_db faiss_index classifier_model

# Expose Streamlit default port
EXPOSE 8501

# Healthcheck so Docker knows when the app is ready
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Streamlit config — disable browser auto-open, set server address
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Run the app
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
