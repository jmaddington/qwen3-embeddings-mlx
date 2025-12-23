#!/bin/bash
#
# Production startup script for Qwen3 Embedding Server
# Uses Gunicorn with single Uvicorn worker for optimal GPU/MLX performance
# Supports automatic restarts on failure
#

# Configuration
PORT="${PORT:-8050}"
HOST="${HOST:-0.0.0.0}"
WORKERS="${WORKERS:-1}"
TIMEOUT="${TIMEOUT:-300}"
GRACEFUL_TIMEOUT="${GRACEFUL_TIMEOUT:-30}"
LOG_LEVEL="${LOG_LEVEL:-info}"

# Auto-restart configuration
AUTO_RESTART="${AUTO_RESTART:-true}"
MAX_RESTARTS="${MAX_RESTARTS:-10}"
RESTART_DELAY="${RESTART_DELAY:-5}"
HEALTH_CHECK_INTERVAL="${HEALTH_CHECK_INTERVAL:-30}"

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

restart_count=0
last_restart_time=0

print_banner() {
    echo "========================================"
    echo "Starting Qwen3 Embedding Server"
    echo "========================================"
    echo "Port: $PORT"
    echo "Host: $HOST"
    echo "Workers: $WORKERS"
    echo "Timeout: ${TIMEOUT}s"
    echo "Log Level: $LOG_LEVEL"
    echo "Auto-restart: $AUTO_RESTART (max: $MAX_RESTARTS)"
    echo "========================================"
    echo ""
}

# Check if gunicorn is installed
check_dependencies() {
    if ! command -v gunicorn &> /dev/null; then
        echo "ERROR: Gunicorn is not installed."
        echo "Install it with: pip install gunicorn"
        exit 1
    fi
}

# Clear Metal compiler cache (helps with MTLCompilerService issues)
clear_metal_cache() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Clearing Metal shader cache..."
    rm -rf ~/Library/Caches/com.apple.metal 2>/dev/null || true
}

# Start the server
start_server() {
    gunicorn server:app \
        --workers "$WORKERS" \
        --worker-class uvicorn.workers.UvicornWorker \
        --bind "${HOST}:${PORT}" \
        --timeout "$TIMEOUT" \
        --graceful-timeout "$GRACEFUL_TIMEOUT" \
        --log-level "$LOG_LEVEL" \
        --access-logfile - \
        --error-logfile - \
        --capture-output \
        --enable-stdio-inheritance
}

# Main loop with auto-restart
main() {
    print_banner
    check_dependencies

    if [ "$AUTO_RESTART" != "true" ]; then
        echo "Auto-restart disabled. Running server once..."
        exec $(start_server)
    fi

    while true; do
        current_time=$(date +%s)

        # Reset restart count if it's been more than 1 hour since last restart
        if [ $((current_time - last_restart_time)) -gt 3600 ]; then
            restart_count=0
        fi

        if [ $restart_count -ge $MAX_RESTARTS ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: Max restarts ($MAX_RESTARTS) reached. Exiting."
            echo "Check logs for persistent issues. You may need to:"
            echo "  1. Clear Metal cache: rm -rf ~/Library/Caches/com.apple.metal"
            echo "  2. Restart your Mac"
            echo "  3. Check for memory pressure"
            exit 1
        fi

        if [ $restart_count -gt 0 ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Restart attempt $restart_count/$MAX_RESTARTS"
            clear_metal_cache
            sleep $RESTART_DELAY
        fi

        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting server..."
        start_server
        exit_code=$?
        last_restart_time=$(date +%s)
        restart_count=$((restart_count + 1))

        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Server exited with code $exit_code"

        # Don't restart on clean shutdown (SIGTERM/SIGINT)
        if [ $exit_code -eq 0 ] || [ $exit_code -eq 130 ] || [ $exit_code -eq 143 ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Clean shutdown detected. Exiting."
            exit 0
        fi

        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Server crashed. Will restart in ${RESTART_DELAY}s..."
    done
}

# Handle signals for clean shutdown
trap 'echo "Received shutdown signal"; exit 0' SIGTERM SIGINT

main
