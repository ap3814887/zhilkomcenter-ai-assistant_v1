FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV HF_HOME=/opt/models
ENV HF_HUB_OFFLINE=1
ENV TOKENIZERS_PARALLELISM=false
ENV OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

WORKDIR /app

# Ставим системные сертификаты. Они нужны и для обычного HTTPS, и для доверия к кастомным CA.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

# Torch CPU нужен для Transformers.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.1

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

# Если в проект положили .crt-сертификаты для GigaChat, добавляем их в системное trust store контейнера.
RUN mkdir -p /usr/local/share/ca-certificates/russian-trusted \
    && if find /app/certs -maxdepth 1 -type f -name "*.crt" | grep -q .; then \
         cp /app/certs/*.crt /usr/local/share/ca-certificates/russian-trusted/ && update-ca-certificates; \
       else \
         echo "No custom .crt certificates found in /app/certs"; \
       fi

RUN python -m spacy download ru_core_news_sm
RUN HF_HUB_OFFLINE=0 python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('cointegrated/rubert-tiny2', revision='e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae'); AutoModel.from_pretrained('cointegrated/rubert-tiny2', revision='e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae', use_safetensors=True)"

RUN useradd --create-home --uid 10001 assistant && chown -R assistant:assistant /app /opt/models
USER assistant

EXPOSE 8000
CMD ["sh", "scripts/start.sh"]
