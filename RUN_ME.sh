#!/bin/bash
# Run this on your Mac to analyze all BeerLLM data files
cd "$(dirname "$0")"
python3 read_data_native.py > excel_analysis_output.txt 2>&1
python3 -c "
import zipfile, xml.etree.ElementTree as ET, os, re
BASE = os.path.dirname(os.path.abspath('$0'))

# Also read the PDF
import subprocess, sys
# Try to install pypdf2
subprocess.run([sys.executable, '-m', 'pip', 'install', '--break-system-packages', 'pypdf2'], capture_output=True)

try:
    from PyPDF2 import PdfReader
    reader = PdfReader(os.path.join(BASE, 's41467-024-46346-0.pdf'))
    with open('pdf_analysis_output.txt', 'w') as f:
        f.write(f'Total pages: {len(reader.pages)}\n')
        f.write(f'Metadata: {dict(reader.metadata) if reader.metadata else \"N/A\"}\n\n')
        for pn in range(min(10, len(reader.pages))):
            text = reader.pages[pn].extract_text()
            f.write(f'--- Page {pn+1} ---\n{text[:3000]}\n\n')

        # Last pages
        for pn in [len(reader.pages)-3, len(reader.pages)-2, len(reader.pages)-1]:
            if pn >= 10:
                text = reader.pages[pn].extract_text()
                f.write(f'--- Page {pn+1} ---\n{text[:3000]}\n\n')

        # Keyword search
        f.write('\n--- KEYWORD SEARCH ---\n')
        keywords = ['abstract','introduct','method','result','discussion','conclusion',
                    'machine learning','deep learning','prediction','fermentation','yeast',
                    'beer','alcohol','flavor','aroma','brew','feature']
        for pn in range(len(reader.pages)):
            text = reader.pages[pn].extract_text().lower()
            found = [kw for kw in keywords if kw in text]
            if found:
                f.write(f'P{pn+1}: {found}\n')

    print('PDF analysis written to pdf_analysis_output.txt')

except Exception as e:
    with open('pdf_analysis_output.txt', 'w') as f:
        f.write(f'Error: {e}\n')
        import traceback
        traceback.print_exc(file=f)
    print(f'PDF Error: {e}')
" >> pdf_analysis_output.txt 2>&1
echo "Done. Check excel_analysis_output.txt and pdf_analysis_output.txt"
