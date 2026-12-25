FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

# A user that isn't root runs the app.
RUN useradd --system --uid 10001 --no-create-home app

# Copy only what the app needs. Secrets and the dataset are never copied.
COPY pyproject.toml ./
COPY app ./app
COPY config ./config

# The app is read from /srv/app, because python -m looks in the working folder first.
RUN pip install --no-cache-dir .

EXPOSE 8080
USER 10001

CMD ["python", "-m", "app.server"]
