# attritionguard inference service
# Build:  docker build -t attritionguard .
# Run:    docker run -p 8000:8000 attritionguard
FROM python:3.12-slim

WORKDIR /app

# Copy the full project (model artifacts must be present under artifacts/)
COPY pyproject.toml requirements.txt ./
COPY attritionguard ./attritionguard
COPY artifacts ./artifacts

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["uvicorn", "attritionguard.service:app", "--host", "0.0.0.0", "--port", "8000"]
