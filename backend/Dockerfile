FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/data/hf-cache
WORKDIR /app
# torch bản CPU để image nhỏ hơn
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app ./app
COPY eval ./eval
ENV DATA_DIR=/app/data
EXPOSE 8000
# 1 worker: index FAISS/BM25 nằm trong bộ nhớ của process
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
