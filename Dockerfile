FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoModelForCausalLM.from_pretrained('openai-community/gpt2'); AutoTokenizer.from_pretrained('openai-community/gpt2')"
ENV HF_HUB_OFFLINE=1
COPY app ./app
COPY training ./training
COPY scripts/model_parts.py ./scripts/model_parts.py
COPY models/servable ./models/servable
RUN python scripts/model_parts.py assemble
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
