# Final Project: YouTube Comments Remover with AI Powered Online Gambling Detection (MLOps)

## Stack:
1. Runtime:
   - Python 3.13
   - Jupyter Notebook
2. Machine Learning:
   - scikit-learn
   - joblib
   - mlflow integrated with PostgreSQL and MINIO
3. Google Integration:
   - google-genai
   - google-auth-oauthlib
   - google-api-python-client
4. Deployment:
   - Docker environment

## Prerequisites:
1. YouTube API key from: https://console.cloud.google.com/apis/
2. Gemini API key from: https://aistudio.google.com/

## Setup:
1. Clone repo: `git clone https://github.com/IdkWhyDev/final-project-mlops.git`
2. Change directory: `cd final-project-mlops`
3. Setup venv: `py -3.13 -m venv .venv` then activate it `.venv\Scripts\activate`
4. Install requirements: `pip install --upgrade pip` then `pip install -r requirements.txt`
5. Make .env file contains: YOUTUBE_API_KEY and GOOGLE_API_KEY.
6. Build Docker image: `docker build -t mlflow-custom:latest .` then `docker compose up --build`
7. Create MINIO bucket: `cd modules` then `python minio_bucket_creator.py`
8. Run data retriever (optional): `cd modules` then `python data_retriever.py`
3. Run data combiner (optional): `cd modules` then `python data_combiner.py`

## Run:
1. Run pipeline: `python main.py`
