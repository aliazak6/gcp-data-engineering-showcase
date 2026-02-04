FROM python:3.10-slim

WORKDIR /app

COPY prediction_worker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY gameco ./gameco
COPY level_move_count ./level_move_count
COPY prediction_worker ./prediction_worker

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["uvicorn"]
CMD ["prediction_worker.main:app", "--host", "0.0.0.0", "--port", "8080"]
