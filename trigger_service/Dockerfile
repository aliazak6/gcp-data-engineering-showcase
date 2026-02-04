FROM python:3.10-slim
WORKDIR /app
COPY trigger_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trigger_service/main.py .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
