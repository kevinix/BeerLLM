#!/bin/bash
# Run the Excel/PDF reader script
cd "$(dirname "$0")"
python3 -c "
import subprocess
subprocess.run(['pip3', 'install', '--break-system-packages', 'openpyxl', 'pypdf2'], capture_output=True)

import openpyxl
print('=== openpyxl version:', openpyxl.__version__)

for fname, label in [('01_啤酒配方.xlsx', 'Beer Recipes'), ('02_酿造步骤.xlsx', 'Brewing Steps'), ('03_原料清单.xlsx', 'Ingredient List')]:
    print()
    print('='*80)
    print('FILE:', fname, '('+label+')')
    print('='*80)

    wb = openpyxl.load_workbook(fname, read_only=True, data_only=True)
    print('Sheets:', len(wb.sheetnames), wb.sheetnames)

    for sname in wb.sheetnames:
        ws = wb[sname]
        print()
        print('--- Sheet:', sname, '---')
        print('  Rows:', ws.max_row, 'Cols:', ws.max_column)

        rows = list(ws.iter_rows(values_only=True))
        print('  Total rows:', len(rows))

        if rows:
            headers = rows[0]
            print('  Headers:', headers)
            print()
            print('  First 10 data rows:')
            for idx, row in enumerate(rows[1:min(11, len(rows))], 1):
                print('   ', idx, row)

            if len(rows) > 11:
                print('  Last 3 rows:')
                for idx, row in enumerate(rows[-3:], max(1, len(rows)-2)):
                    print('   ', idx, row)
    wb.close()

print()
print('='*80)
print('PDF:', 's41467-024-46346-0.pdf')
print('='*80)

from PyPDF2 import PdfReader
import os

reader = PdfReader('s41467-024-46346-0.pdf')
print('Pages:', len(reader.pages))
print('Metadata:', dict(reader.metadata) if reader.metadata else 'N/A')

# Read key pages
for pnum in [0, 1, 2, 3, len(reader.pages)-3, len(reader.pages)-2, len(reader.pages)-1]:
    if pnum < len(reader.pages):
        page = reader.pages[pnum]
        text = page.extract_text()
        print()
        print(f'--- Page {pnum+1} (first 1500 chars) ---')
        print(text[:1500])
" 2>&1
