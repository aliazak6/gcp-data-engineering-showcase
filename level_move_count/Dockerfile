FROM python:3.10-slim

WORKDIR /app

COPY level_move_count/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY gameco ./gameco
COPY level_move_count ./level_move_count

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["uvicorn"]
CMD ["level_move_count.main:app", "--host", "0.0.0.0", "--port", "8080"]
