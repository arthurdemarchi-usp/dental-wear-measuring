#!/bin/bash

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$SCRIPT_DIR/.."

# Input/output directories (arguments, with current values as defaults)
INPUT_DIR="${1:-$APP_DIR/data/input}"
OUTPUT_DIR="${2:-$APP_DIR/data/output}"

# Move to the script directory
cd "$SCRIPT_DIR"

echo "Building Docker image..."
docker build -t toothwear-gui "$APP_DIR"

# Run Container
docker run --rm -it \
  -v "$INPUT_DIR:/app/data/input" \
  -v "$OUTPUT_DIR:/app/data/output" \
  -v "$APP_DIR:/app" \
  toothwear-gui python height.py -vv

echo "Processo finalizado. Pressione ENTER para sair..."
read