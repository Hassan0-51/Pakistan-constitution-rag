FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (Docker cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the SentenceTransformer model into the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy project files
COPY app/       ./app/
COPY scripts/   ./scripts/
COPY frontend/  ./frontend/
COPY data/      ./data/

# Copy pre-built vector store (run pipeline first, then build image)
COPY chroma_db/ ./chroma_db/

# Environment (override at runtime with -e or docker-compose)
ENV OPENROUTER_API_KEY=""
ENV OPENROUTER_MODEL="mistralai/mistral-7b-instruct"
ENV GEMINI_API_KEY=""

# Expose API port
EXPOSE 8000

# Start the API server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
