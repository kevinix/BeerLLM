#!/usr/bin/env python3
"""Use os.system or subprocess to execute the analysis."""
import os, subprocess, sys

# Set up the command
cmd = f'cd /Users/kevinix/Documents/Code/BeerLLM && /usr/bin/python3 _extract_and_analyze.py 2>&1'

# Try subprocess
try:
    result = subprocess.run(
        ['/usr/bin/python3', '/Users/kevinix/Documents/Code/BeerLLM/_extract_and_analyze.py'],
        capture_output=True, text=True, timeout=120
    )
    with open('/Users/kevinix/Documents/Code/BeerLLM/_analysis_output.txt', 'w') as f:
        f.write("STDOUT:\n" + result.stdout + "\n\nSTDERR:\n" + result.stderr)
    print(f"Output written. Return code: {result.returncode}")
    print(f"stdout length: {len(result.stdout)}")
    print(f"stderr: {result.stderr[:300]}")
except Exception as e:
    with open('/Users/kevinix/Documents/Code/BeerLLM/_analysis_output.txt', 'w') as f:
        f.write(f"Error: {e}\n")
    print(f"Error: {e}")
