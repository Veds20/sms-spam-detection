FROM python:3.13-slim
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY api.py predict.py dashboard_service.py history.py ./
COPY models ./models
COPY reports ./reports
COPY web ./web
RUN mkdir runtime && chown 65534:65534 runtime
USER 65534:65534
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
