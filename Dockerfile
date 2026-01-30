FROM python:3.12-slim

WORKDIR /app

# Install build dependencies for some packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
COPY requirements-dev.txt .

# Install production dependencies by default
RUN pip install --no-cache-dir -r requirements.txt

# Set default command to run app
CMD ["python", "app.py"]