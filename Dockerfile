
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

WORKDIR /app

# Torch CPU (нужно для Transformers). Для slim так стабильнее.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.1

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

# Предзагрузка моделей (если у сборки есть интернет)
RUN python -m spacy download ru_core_news_sm
RUN python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('cointegrated/rubert-tiny2'); AutoModel.from_pretrained('cointegrated/rubert-tiny2')"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
