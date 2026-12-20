FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
USER user
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
