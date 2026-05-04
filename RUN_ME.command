#!/bin/bash
# Double-click this file to parse the BeerLLM Excel files and generate _data_analysis.md
cd "$(dirname "$0")"
echo "========================================================"
echo "  BeerLLM Excel Data Analysis"
echo "========================================================"
echo ""
echo "Running: python3 parse_excel.py"
echo ""
python3 parse_excel.py 2>&1
echo ""
echo "========================================================"
echo "  Done! Check _data_analysis.md"
echo "========================================================"
echo ""
# Keep the Terminal window open
read -p "Press Enter to close this window..."
