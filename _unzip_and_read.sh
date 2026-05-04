#!/bin/bash
# Unzip xlsx files and read XML content
# Use Python on macOS
/usr/bin/python3 -c "
import zipfile, xml.etree.ElementTree as ET, os, re

BASE = '/Users/kevinix/Documents/Code/BeerLLM'
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
P_NS = 'http://schemas.openxmlformats.org/package/2006/relationships'

for fname, label in [('01_啤酒配方.xlsx', 'RECIPES'), ('02_酿造步骤.xlsx', 'STEPS'), ('03_原料清单.xlsx', 'INGREDIENTS')]:
    fpath = os.path.join(BASE, fname)
    print('='*80)
    print(f'FILE: {fname} ({label})')
    print('='*80)
    if not os.path.exists(fpath):
        print(f'  FILE NOT FOUND at {fpath}')
        continue

    with zipfile.ZipFile(fpath) as z:
        # Shared strings
        ss = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.parse(z.open('xl/sharedStrings.xml')).getroot()
            for si in root.findall(f'.//{{{NS}}}si'):
                t = si.find(f'.//{{{NS}}}t')
                ss.append(t.text if t is not None else '')
        print(f'  Shared strings: {len(ss)}')

        # Workbook
        wb_root = ET.parse(z.open('xl/workbook.xml')).getroot()
        sheets = [(sh.get('name'), sh.get(f'{{{R_NS}}}id')) for sh in wb_root.findall(f'.//{{{NS}}}sheet')]
        print(f'  Sheets: {len(sheets)}')
        for sname, _ in sheets:
            print(f'    - \"{sname}\"')

        # Relationships
        rels_root = ET.parse(z.open('xl/_rels/workbook.xml.rels')).getroot()
        rid_map = {rel.get('Id'): rel.get('Target') for rel in rels_root.findall(f'.//{{{P_NS}}}Relationship')}

        for sname, rid in sheets:
            target = rid_map.get(rid, '')
            spath = f'xl/{target}'
            if spath not in z.namelist():
                print(f'  Sheet file {spath} not found')
                continue

            sroot = ET.parse(z.open(spath)).getroot()
            dim = sroot.find(f'.//{{{NS}}}dimension')
            dim_ref = dim.get('ref') if dim is not None else 'unknown'
            print(f'\n  --- Sheet: \"{sname}\" ---')
            print(f'  Dimension: {dim_ref}')

            rows = {}
            for row in sroot.findall(f'.//{{{NS}}}row'):
                rn = int(row.get('r', 0))
                cells = {}
                for c in row.findall(f'{{{NS}}}c'):
                    ref = c.get('r', '')
                    m = re.match(r'([A-Z]+)', ref)
                    if not m: continue
                    cl = m.group(1)
                    ve = c.find(f'{{{NS}}}v')
                    val = ve.text if ve is not None else ''
                    if c.get('t') == 's' and val:
                        idx = int(float(val))
                        val = ss[idx] if idx < len(ss) else val
                    cells[cl] = val
                if cells: rows[rn] = cells

            cols = sorted(set(c for r in rows.values() for c in r.keys()),
                key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))

            ordered = [(rn, [rows[rn].get(c, '') for c in cols]) for rn in sorted(rows.keys())]
            print(f'  Columns ({len(cols)}): {cols}')
            print(f'  Data rows: {len(ordered)}')
            if ordered:
                print(f'  Row 1: {ordered[0][1]}')
                for i, (rn, rv) in enumerate(ordered[1:min(9, len(ordered))], 2):
                    print(f'  Row {rn}: {rv}')
                if len(ordered) > 9:
                    print(f'  ... ({len(ordered)-9} more rows)')
                    for rn, rv in ordered[-3:]:
                        print(f'  Row {rn}: {rv}')
    print()

# Also try the PDF
import os
pdf_path = os.path.join(BASE, 's41467-024-46346-0.pdf')
print('='*80)
print('PDF:', 's41467-024-46346-0.pdf')
print('='*80)
try:
    from PyPDF2 import PdfReader
    reader = PdfReader(pdf_path)
    print(f'Pages: {len(reader.pages)}')
    print(f'Metadata: {dict(reader.metadata) if reader.metadata else \"N/A\"}')
    for pn in range(min(5, len(reader.pages))):
        text = reader.pages[pn].extract_text()
        print(f'\n--- Page {pn+1} ---')
        print(text[:2000])
    # Find sections
    print('\n--- Section Analysis ---')
    for pn in range(len(reader.pages)):
        text = reader.pages[pn].extract_text().lower()
        found = [kw for kw in ['abstract','introduct','method','result','discussion','conclusion',
                'machine learning','deep learning','prediction','fermentation','yeast','beer',
                'alcohol','flavor','aroma','brew','feature','accuracy','dataset','model','training']
                if kw in text]
        if found: print(f'  P{pn+1}: {found}')
    # Last pages
    for pn in [max(0, len(reader.pages)-3), max(0, len(reader.pages)-2), max(0, len(reader.pages)-1)]:
        if pn >= 5:
            text = reader.pages[pn].extract_text()
            print(f'\n--- Page {pn+1} ---')
            print(text[:2000])
except ImportError:
    print('PyPDF2 not installed, trying to install...')
    import subprocess, sys
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--break-system-packages', 'pypdf2'],
                   capture_output=True)
    import PyPDF2
    reader = PyPDF2.PdfReader(pdf_path)
    print(f'Pages: {len(reader.pages)}')
    for pn in range(min(5, len(reader.pages))):
        text = reader.pages[pn].extract_text()
        print(f'\n--- Page {pn+1} ---')
        print(text[:2000])
    print('\n--- Section Analysis ---')
    for pn in range(len(reader.pages)):
        text = reader.pages[pn].extract_text().lower()
        found = [kw for kw in ['abstract','introduct','method','result','discussion','conclusion',
                'machine learning','deep learning','prediction','fermentation','yeast','beer',
                'alcohol','flavor','aroma','brew','feature','accuracy','dataset','model','training']
                if kw in text]
        if found: print(f'  P{pn+1}: {found}')

print('\\n=== DONE ===')
" 2>&1
