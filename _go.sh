#!/bin/bash
# Try to find and run Python
for py in /usr/bin/python3 /usr/local/bin/python3 /opt/homebrew/bin/python3 /opt/homebrew/opt/python@3*/bin/python3; do
    if [ -x "$py" ]; then
        echo "Found: $py"
        "$py" --version
    fi
done
# Also try which
python3_path=$(which python3 2>/dev/null || which python 2>/dev/null)
echo "which says: $python3_path"
