FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies including Tesseract OCR for scanned PDFs
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libtesseract-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY backend/ ./
COPY sample_documents/ /app/sample_documents/

ENV SAMPLE_DOCS_DIR=/app/sample_documents \
    CHROMA_PERSIST_DIR=/app/data/chroma_db \
    UPLOAD_DIR=/app/data/uploads \
    DATABASE_URL=sqlite:///./data/novatech.db

RUN mkdir -p /app/data/chroma_db /app/data/uploads

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
