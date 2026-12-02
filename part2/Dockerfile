
FROM python:3.12-slim

WORKDIR /app

# Install packages compatible with the saved model
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    scikit-learn==1.9.1 \
    pandas==3.0.5 \
    joblib==1.6.0

# Copy the API and trained model
COPY part2/api.py /app/part2/api.py
COPY part2/models/best_pm25_model.joblib /app/part2/models/best_pm25_model.joblib

# Start the prediction API
EXPOSE 8000

CMD ["uvicorn", "part2.api:app", "--host", "0.0.0.0", "--port", "8000"]
