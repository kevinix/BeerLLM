#!/bin/bash
# Try to run Python on the host system and capture output
cd /Users/kevinix/Documents/Code/BeerLLM

# First install needed packages
/usr/bin/python3 -m pip install --break-system-packages pypdf2 2>/dev/null

# Run analysis
/usr/bin/python3 _extract_and_analyze.py > _analysis_output.txt 2>&1

echo "Exit code: $?"
echo "Output file: /Users/kevinix/Documents/Code/BeerLLM/_analysis_output.txt"
