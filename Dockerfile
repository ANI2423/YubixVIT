FROM python:3.12.3-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# default: run the full end-to-end demo + benchmark on the bundled sample data
CMD ["python", "-m", "bondengine", "--bench-n", "1000000"]
