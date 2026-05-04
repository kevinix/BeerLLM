tell application "Terminal"
    activate
    do script "cd /Users/kevinix/Documents/Code/BeerLLM && python3 analyze.py > analysis_result.txt 2>&1; echo 'DONE'"
end tell
