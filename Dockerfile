FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend

ENV CHECKPOINT_DIR=/app/checkpoints WAD_DIR=/app/wads PYTHONUNBUFFERED=1
EXPOSE 8000
# Don't run as root. Only the folder with the saved states belongs to the app;
# for the bind mount compose.yaml sets the owner (service "volumes").
# ViZDoom writes its settings to the working directory, so the app starts in its home folder.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p checkpoints wads && chown app:app checkpoints \
    && chmod -R a+rX backend frontend
USER app
WORKDIR /home/app
CMD ["uvicorn", "--app-dir", "/app/backend", "app:app", "--host", "0.0.0.0", "--port", "8000"]
