FROM python:3.10-slim

RUN pip install --upgrade pip \
    && pip install mlflow psycopg2-binary boto3

EXPOSE 5000

CMD ["mlflow", "server", "--backend-store-uri", "postgresql://mlflow:mlflow@postgres:5432/mlflow", "--artifacts-destination", "s3://mlflow/", "--host", "0.0.0.0", "--port", "5000"]