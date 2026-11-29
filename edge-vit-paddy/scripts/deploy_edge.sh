#!/bin/bash
# scripts/deploy_edge.sh
# Deployment script for Edge ViT Paddy on Raspberry Pi / Linux edge devices.

set -e

echo "============================================================"
echo "🌾 Edge ViT Paddy Crop Disease Diagnostic Deployment"
echo "============================================================"

# Check Docker installation
if ! [ -x "$(command -v docker)" ]; then
  echo "Error: docker is not installed. Please install Docker and retry." >&2
  exit 1
fi

if ! [ -x "$(command -v docker-compose)" ]; then
  echo "Warning: docker-compose not found, checking for 'docker compose' plugin..."
  DOCKER_COMPOSE="docker compose"
else
  DOCKER_COMPOSE="docker-compose"
fi

echo "Building and launching containers..."
$DOCKER_COMPOSE down --remove-orphans || true
$DOCKER_COMPOSE up -d --build

echo "Waiting for services to initialize..."
sleep 5

echo "============================================================"
echo "✅ Deployment Successful!"
echo "Dashboard available at: http://localhost:8501"
echo "============================================================"
