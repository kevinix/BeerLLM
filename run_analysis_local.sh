#!/bin/bash
# Run on your Mac: cd /Users/kevinix/Documents/Code/BeerLLM && bash run_analysis_local.sh
cd "$(dirname "$0")"
python3 run_me.py 2>&1
echo "Exit code: $?"
