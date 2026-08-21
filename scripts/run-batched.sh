#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Arguments:
#   $1 = input directory
#   $2 = output directory
#   $3 = max patients per batch
INPUT_DIR="${1:-$APP_DIR/data/input}"
OUTPUT_DIR="${2:-$APP_DIR/data/output}"
MAX_BATCH="${3:-1}"

CHECKPOINT="$OUTPUT_DIR/heights.checkpoint"

echo "Input directory:  $INPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Max batch:        $MAX_BATCH"
echo "Checkpoint file:  $CHECKPOINT"

echo "Building Docker image..."
docker build -t toothwear-gui "$APP_DIR"

while true; do
    before=$(wc -c <"$CHECKPOINT" 2>/dev/null || echo 0)

    docker run --rm -it \
        --user "$(id -u):$(id -g)" \
        -v "$APP_DIR:/app" \
        -v "$INPUT_DIR:/app/data/input" \
        -v "$OUTPUT_DIR:/app/data/output" \
        toothwear-gui \
        python height.py -vv --max-patients "$MAX_BATCH"

    after=$(wc -c <"$CHECKPOINT" 2>/dev/null || echo 0)

    if [ "$before" = "$after" ]; then
        echo "No new patients processed. All done!"
        break
    fi

    echo "Batch done. Restarting to free memory..."
    sleep 2
done