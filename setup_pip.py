#!/usr/bin/env python3
"""Install required packages."""
import subprocess
import sys

packages = ['openpyxl', 'pypdf2']
for pkg in packages:
    result = subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--break-system-packages', pkg],
        capture_output=True, text=True
    )
    print(f'Package {pkg}: {result.returncode}')
    if result.returncode != 0:
        print(f'  stdout: {result.stdout[-200:]}')
        print(f'  stderr: {result.stderr[-200:]}')

print('Done')
