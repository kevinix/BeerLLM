tell application "Terminal"
    activate
    do script "cd /Users/kevinix/Documents/Code/BeerLLM && python3 read_data.py > output_summary.txt 2>&1"
end tell
