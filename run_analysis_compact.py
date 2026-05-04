#!/usr/bin/env python3
"""Compact analysis of BeerLLM data files."""
import zipfile, xml.etree.ElementTree as ET, os, re, sys

BASE = os.path.dirname(os.path.abspath(__file__))

def parse_xlsx(path):
    """Parse an xlsx file and return structured data."""
    with zipfile.ZipFile(path) as z:
        # Shared strings
        ss = []
        try:
            root = ET.parse(z.open('xl/sharedStrings.xml')).getroot()
            ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            for si in root.findall('.//s:si', ns):
                t = si.find('.//s:t', ns)
                ss.append(t.text if t is not None else '')
        except:
            pass

        # Workbook sheets
        wb_root = ET.parse(z.open('xl/workbook.xml')).getroot()
        wb_ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
                 'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
        sheets = []
        for sh in wb_root.findall('.//s:sheet', wb_ns):
            sheets.append({'name': sh.get('name'), 'rid': sh.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')})

        # Relationships
        rels_root = ET.parse(z.open('xl/_rels/workbook.xml.rels')).getroot()
        r_ns = {'r': 'http://schemas.openxmlformats.org/package/2006/relationships'}
        rid_map = {}
        for rel in rels_root.findall('.//r:Relationship', r_ns):
            rid_map[rel.get('Id')] = rel.get('Target')

        # Read each sheet
        results = []
        for s in sheets:
            target = rid_map.get(s['rid'], '')
            path_ = f'xl/{target}'
            sroot = ET.parse(z.open(path_)).getroot()
            ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

            rows = {}
            for row in sroot.findall('.//s:row', ns):
                rn = int(row.get('r', 0))
                cells = {}
                for c in row.findall('s:c', ns):
                    ref = c.get('r', '')
                    col = re.match(r'([A-Z]+)', ref)
                    if not col: continue
                    cl = col.group(1)
                    v_el = c.find('s:v', ns)
                    val = v_el.text if v_el is not None else ''
                    if c.get('t') == 's' and val:
                        idx = int(float(val))
                        val = ss[idx] if idx < len(ss) else val
                    else:
                        try:
                            if '.' in str(val): val = float(val)
                            elif val: val = int(val)
                        except: pass
                    cells[cl] = val
                if cells:
                    rows[rn] = cells

            # Convert to ordered list
            all_cols = sorted(set(c for r in rows.values() for c in r.keys()),
                            key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))
            ordered = []
            for rn in sorted(rows.keys()):
                ordered.append((rn, [rows[rn].get(c, '') for c in all_cols]))

            results.append({'name': s['name'], 'cols': all_cols, 'rows': ordered})

        return results

# Process each file
files = [
    ('01_啤酒配方.xlsx', 'BEER RECIPES'),
    ('02_酿造步骤.xlsx', 'BREWING STEPS'),
    ('03_原料清单.xlsx', 'INGREDIENT LIST'),
]

for fname, label in files:
    path = os.path.join(BASE, fname)
    print(f'\n{"#"*100}')
    print(f'# FILE: {fname}  ({label})')
    print(f'# Size: {os.path.getsize(path)} bytes')
    print(f'{"#"*100}')

    try:
        sheets = parse_xlsx(path)
    except Exception as e:
        print(f'ERROR: {e}')
        import traceback; traceback.print_exc()
        continue

    print(f'Total sheets: {len(sheets)}')
    for s in sheets:
        print(f'\n--- Sheet: "{s["name"]}" ---')
        print(f'  Columns ({len(s["cols"])}): {s["cols"]}')
        print(f'  Data rows: {len(s["rows"])}')

        if s['rows']:
            hdr = s['rows'][0]
            print(f'  Row 1 (title row): {hdr[1][:min(20, len(hdr[1]))]}')

            if len(s['rows']) > 1:
                print(f'\n  Sample data (rows 2-{min(11, len(s["rows"]))}):')
                for rn, rv in s['rows'][1:min(11, len(s['rows']))]:
                    print(f'    R{rn}: {rv}')

                if len(s['rows']) > 11:
                    print(f'  ... ({len(s["rows"])-11} more rows) ...')
                    print(f'  Last 3 rows:')
                    for rn, rv in s['rows'][-3:]:
                        print(f'    R{rn}: {rv}')

            # Column data types
            if len(s['rows']) > 1:
                print(f'\n  Column analysis:')
                for ci, col in enumerate(s['cols']):
                    vals = [r[1][ci] for r in s['rows'][1:min(6, len(s['rows']))]]
                    types = set(type(v).__name__ for v in vals if v != '')
                    non_empty = [v for v in vals if v != '']
                    print(f'    {col}: types={types}, samples={non_empty[:3]}')

    print()

# Try PDF
pdf_path = os.path.join(BASE, 's41467-024-46346-0.pdf')
print(f'\n{"#"*100}')
print(f'# FILE: s41467-024-46346-0.pdf  (SCIENTIFIC PAPER)')
print(f'# Size: {os.path.getsize(pdf_path)} bytes')
print(f'{"#"*100}\n')

try:
    from PyPDF2 import PdfReader
    reader = PdfReader(pdf_path)
    print(f'Pages: {len(reader.pages)}')
    print(f'Metadata:')
    if reader.metadata:
        for k, v in reader.metadata.items():
            print(f'  {k}: {v}')

    # Abstract / Introduction (first few pages)
    for pn in range(min(5, len(reader.pages))):
        text = reader.pages[pn].extract_text()
        print(f'\n<<< Page {pn+1} >>>')
        print(text[:2500])

    # Section keyword search
    print(f'\n<<< Section keyword search >>>')
    keywords = ['abstract', 'introduct', 'method', 'result', 'discussion', 'conclusion',
                'machine learning', 'deep learning', 'neural network', 'prediction',
                'fermentation', 'yeast', 'beer', 'wort', 'alcohol', 'brewing',
                'feature', 'dataset', 'accuracy', 'regression', 'classification']
    for pn in range(len(reader.pages)):
        text = reader.pages[pn].extract_text().lower()
        found = [kw for kw in keywords if kw in text]
        if found:
            print(f'  P{pn+1}: {found}')

    # Last pages
    if len(reader.pages) > 5:
        for pn in [len(reader.pages)-3, len(reader.pages)-2, len(reader.pages)-1]:
            text = reader.pages[pn].extract_text()
            print(f'\n<<< Page {pn+1} (end section) >>>')
            print(text[:2500])

except Exception as e:
    print(f'ERROR reading PDF: {e}')
    import traceback; traceback.print_exc()

print('\n=== DONE ===')
