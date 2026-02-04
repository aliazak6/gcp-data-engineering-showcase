FROM python:3.10-slim
WORKDIR /app
COPY sheet_manager/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sheet_manager/main.py .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
