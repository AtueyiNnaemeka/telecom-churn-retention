FROM python:3.13-slim

# XGBoost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements-app.txt .
RUN pip install --no-cache-dir --user -r requirements-app.txt

COPY --chown=user . .
# Install the churn package, then train once at build time so the app starts fast.
# --fast uses the notebook's cut-offs; the data downloads from Kaggle (public, no key needed).
RUN pip install --no-cache-dir --user --no-deps . && python -m churn.train --data-dir data --out artifacts --fast

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
