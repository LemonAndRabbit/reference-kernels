#!/bin/bash
source /raid/zhifan/miniconda3/etc/profile.d/conda.sh
conda activate gmode
export POPCORN_FD=1
export CUDA_VISIBLE_DEVICES=7

# Clean cutedsl compilation cache
CACHE_DIR="/tmp/${USER}/cutlass_python_cache"
if [ -d "$CACHE_DIR" ]; then
    echo "Cleaning cutedsl compilation cache at $CACHE_DIR"
    rm -rf "$CACHE_DIR"/*
    # Also try the fallback path in case user detection failed
    rm -rf /tmp/cutlass_python_cache/* 2>/dev/null || true
else
    # Try the fallback path
    if [ -d "/tmp/cutlass_python_cache" ]; then
        echo "Cleaning cutedsl compilation cache at /tmp/cutlass_python_cache"
        rm -rf /tmp/cutlass_python_cache/*
    fi
fi

python ./eval_better_bench.py benchmark task
