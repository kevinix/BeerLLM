#!/bin/bash
# Unpack xlsx files to read XML content
cd /Users/kevinix/Documents/Code/BeerLLM
for f in 01_啤酒配方.xlsx 02_酿造步骤.xlsx 03_原料清单.xlsx; do
    dir="${f%.xlsx}"
    mkdir -p "$dir"
    cd "$dir"
    unzip -o "../$f" > /dev/null 2>&1
    cd ..
    echo "Unpacked: $f -> $dir/"
done
echo "Done"
