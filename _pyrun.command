#!/bin/bash
cd /Users/kevinix/Documents/Code/BeerLLM
/usr/bin/python3 -c "
import sys
sys.path.insert(0, '.')
exec(open('_extract_and_analyze.py').read())
" 2>&1 | tee /Users/kevinix/Documents/Code/BeerLLM/_analysis_output.txt
