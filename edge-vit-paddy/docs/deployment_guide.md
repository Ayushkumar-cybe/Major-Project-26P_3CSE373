# Edge Deployment Guide

## 1. Local Development Setup

```bash
# 1. Clone repository
cd edge-vit-paddy

# 2. Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify data pipeline & model
python scripts/verify_data_pipeline.py
python scripts/verify_model.py

# 5. Launch Streamlit UI
streamlit run app/main.py
```

## 2. Docker & Compose Deployment

```bash
# Build and run Streamlit app + PostgreSQL database
docker-compose up -d --build

# Inspect logs
docker-compose logs -f app
```

## 3. Raspberry Pi 4 (Edge Device) Deployment

1. Install Raspberry Pi OS (64-bit recommended) and Docker:
   ```bash
   curl -fsSL https://get.docker.com -o get-docker.sh
   sudo sh get-docker.sh
   sudo usermod -aG docker $USER
   ```
2. Clone repository or copy project folder onto SD card.
3. Run edge deployment script:
   ```bash
   chmod +x scripts/deploy_edge.sh
   ./scripts/deploy_edge.sh
   ```
4. Access dashboard in local browser: `http://<raspberrypi-ip>:8501`.
