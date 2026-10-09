FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn
COPY --chown=user . .
RUN chown user:user /app && mkdir -p logs && chown user:user logs
USER user
ENV FLASK_ENV=production PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "gunicorn 'app:create_app()' --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120"]
