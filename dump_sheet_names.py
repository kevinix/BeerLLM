#!/usr/bin/env python3
"""Just dump the XML structure of the xlsx files to understand their layout."""
import zipfile, xml.etree.ElementTree as ET, os

BASE = "/Users/kevinix/Documents/Code/BeerLLM"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

for fname in ["01_啤酒配方.xlsx", "02_酿造步骤.xlsx", "03_原料清单.xlsx"]:
    path = os.path.join(BASE, fname)
    print(f"\n{'='*60}")
    print(f"FILE: {fname}")
    print(f"{'='*60}")
    with zipfile.ZipFile(path) as z:
        print(f"  Files inside ZIP ({len(z.namelist())}):")
        for n in z.namelist():
            info = z.getinfo(n)
            print(f"    {n:50s} {info.file_size:>8d} bytes")
