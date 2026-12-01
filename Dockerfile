FROM python:3.12-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml /app/
COPY rmldnet /app/rmldnet
COPY .streamlit /app/.streamlit
COPY configs /app/configs
RUN python -m pip install --no-cache-dir ".[app]" && useradd --create-home app && chown -R app:app /app
USER app
EXPOSE 8501
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"]
CMD ["rmldnet-app", "--server.address=0.0.0.0"]
