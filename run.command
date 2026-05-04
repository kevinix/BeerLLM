#!/bin/bash
cd /Users/kevinix/Documents/Code/BeerLLM
/usr/bin/python3 -m pip install --break-system-packages pypdf2 2>/dev/null
/usr/bin/python3 _extract_and_analyze.py > _analysis_output.txt 2>&1
