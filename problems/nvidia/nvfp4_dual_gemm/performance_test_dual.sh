#!/bin/bash
source /raid/zhifan/miniconda3/etc/profile.d/conda.sh
conda activate gmode
export POPCORN_FD=1
python eval_better_bench.py benchmark task
