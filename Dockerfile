FROM python:3.11-slim

WORKDIR /code

COPY ./api/requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /code/requirements.txt

COPY ./api/app /code/app
COPY ./ml/artifacts /code/ml/artifacts

ENV PYTHONPATH=/code
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]