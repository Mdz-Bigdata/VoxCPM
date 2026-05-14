#!/bin/bash
PYTHON="/Users/mindezhi/miniconda3/envs/ai-assistant/bin/python"
export KMP_DUPLICATE_LIB_OK=TRUE
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
cd "$(dirname "$0")"
exec "$PYTHON" server.py "$@"
