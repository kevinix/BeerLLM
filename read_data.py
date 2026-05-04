#!/usr/bin/env python3
"""Read BeerLLM project data files - runs on host macOS."""
import zipfile, xml.etree.ElementTree as ET, os, json, re, sys

BASE = os.path.dirname(os.path.abspath(__file__))

def parse_shared_strings(zf):
    """Parse shared strings from xlsx."""
    try:
        tree = ET.parse(zf.open('xl/sharedStrings.xml'))
        ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        return [si.find('.//s:t', ns).text or '' for si in tree.findall('.//s:si', ns)]
    except:
        return []

def get_cell_value(cell, shared_strings):
    """Extract cell value from a cell element."""
    v = cell.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
    if v is None:
        # Try inline string
        is_elem = cell.find('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t')
        if is_elem is not None:
            return is_elem.text or ''
        return ''
    val = v.text or ''
    # Check if it's a shared string (type 's')
    t = cell.get('t', '')
    if t == 's' and val:
        idx = int(float(val))
        if idx < len(shared_strings):
            return shared_strings[idx]
    # Try numeric
    try:
        f = float(val)
        return int(val) if '.' not in val and val.isdigit() else f
    except:
        return val

def read_sheet(zf, sheet_path, shared_strings):
    """Read a worksheet XML and return rows."""
    tree = ET.parse(zf.open(sheet_path))
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    root = tree.getroot()

    # Get all rows with their row numbers
    rows = {}
    for row in root.findall('.//s:row', ns):
        r = int(row.get('r', 0))
        cells = {}
        for cell in row.findall('s:c', ns):
            col_ref = cell.get('r', '')
            # Extract column letters
            col_str = re.match(r'([A-Z]+)', col_ref)
            if col_str:
                col_letter = col_str.group(1)
                cells[col_letter] = get_cell_value(cell, shared_strings)
        # Convert to ordered list by column letter
        if cells:
            rows[r] = cells

    return rows

def col_letter_to_idx(letter):
    """Convert column letter(s) to 0-based index."""
    result = 0
    for c in letter:
        result = result * 26 + (ord(c) - ord('A') + 1)
    return result - 1

def read_xlsx_sheets(fpath):
    """Read all sheets from an xlsx file."""
    with zipfile.ZipFile(fpath) as zf:
        # Get workbook to find sheets
        wb_tree = ET.parse(zf.open('xl/workbook.xml'))
        wb_ns = {'wb': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
                 'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}

        sheets = []
        for sheet_elem in wb_tree.findall('.//wb:sheet', wb_ns):
            name = sheet_elem.get('name', '')
            rid = sheet_elem.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id', '')
            sheets.append({'name': name, 'rid': rid})

        # Get relationships to find sheet paths
        rels_tree = ET.parse(zf.open('xl/_rels/workbook.xml.rels'))
        rels_ns = {'r': 'http://schemas.openxmlformats.org/package/2006/relationships'}
        rid_to_target = {}
        for rel in rels_tree.findall('.//r:Relationship', rels_ns):
            rid_to_target[rel.get('Id', '')] = rel.get('Target', '')

        # Parse shared strings
        try:
            ss = parse_shared_strings(zf)
        except:
            ss = []

        all_results = []
        for sheet_info in sheets:
            target = rid_to_target.get(sheet_info['rid'], '')
            sheet_path = f'xl/{target}' if not target.startswith('/') else target[1:]
            try:
                rows = read_sheet(zf, sheet_path, ss)
                all_results.append({'name': sheet_info['name'], 'rows': rows})
            except Exception as e:
                all_results.append({'name': sheet_info['name'], 'error': str(e)})

        return all_results

def format_rows(rows_dict):
    """Convert dict of rows to ordered list."""
    if not rows_dict:
        return {}

    # Get all column letters seen
    all_cols = set()
    for row_data in rows_dict.values():
        all_cols.update(row_data.keys())
    sorted_cols = sorted(all_cols, key=lambda c: [col_letter_to_idx(c)])

    # Build header row
    if not sorted_cols:
        return {'headers': [], 'data': []}

    # Find header row (usually row 1)
    sorted_row_nums = sorted(rows_dict.keys())

    result = {'headers': sorted_cols, 'rows': []}
    for rn in sorted_row_nums:
        row_vals = [rows_dict[rn].get(c, '') for c in sorted_cols]
        result['rows'].append((rn, row_vals))

    return result

# Process each file
for fname, label in [
    ('01_啤酒配方.xlsx', 'BEER RECIPES'),
    ('02_酿造步骤.xlsx', 'BREWING STEPS'),
    ('03_原料清单.xlsx', 'INGREDIENT LIST')
]:
    fpath = os.path.join(BASE, fname)
    print(f'\n{"="*100}')
    print(f'FILE: {fname} ({label})')
    print(f'File size: {os.path.getsize(fpath)} bytes')
    print(f'{"="*100}')

    sheets = read_xlsx_sheets(fpath)
    print(f'Number of sheets: {len(sheets)}')

    for sheet in sheets:
        sname = sheet['name']
        print(f'\n--- Sheet: "{sname}" ---')

        if 'error' in sheet:
            print(f'  ERROR: {sheet["error"]}')
            continue

        if not sheet['rows']:
            print('  (empty sheet)')
            continue

        formatted = format_rows(sheet['rows'])
        headers = formatted['headers']
        rows = formatted['rows']

        print(f'  Columns ({len(headers)}): {headers}')
        print(f'  Total data rows: {len(rows)}')

        # Print first row as header
        if rows:
            print(f'\n  Row 1 (header): {rows[0][1]}')

        # Print header interpretation
        if len(rows) > 1:
            print(f'\n  Sample data (rows 2-{min(11, len(rows)+1)}):')
            for rn, rv in rows[1:min(11, len(rows))]:
                print(f'    Row {rn}: {rv}')

            if len(rows) > 11:
                print(f'  ... ({len(rows) - 11} more rows) ...')
                print(f'  Last 3 rows:')
                for rn, rv in rows[-3:]:
                    print(f'    Row {rn}: {rv}')

# Process PDF
print(f'\n{"="*100}')
print(f'FILE: s41467-024-46346-0.pdf (SCIENTIFIC PAPER)')
print(f'File size: {os.path.getsize(os.path.join(BASE, "s41467-024-46346-0.pdf"))} bytes')
print(f'{"="*100}')

pdf_path = os.path.join(BASE, 's41467-024-46346-0.pdf')
try:
    from PyPDF2 import PdfReader
    reader = PdfReader(pdf_path)
    print(f'Total pages: {len(reader.pages)}')
    print(f'Metadata: {dict(reader.metadata) if reader.metadata else "N/A"}')

    # Print first 5 pages for abstract/intro
    for pnum in range(min(5, len(reader.pages))):
        text = reader.pages[pnum].extract_text()
        print(f'\n--- Page {pnum+1} ---')
        print(text[:2000])

    # Search for sections in middle pages
    print(f'\n--- Content search ---')
    for pnum in [0, 1, 2, len(reader.pages)//2, len(reader.pages)-3, len(reader.pages)-2, len(reader.pages)-1]:
        if pnum < len(reader.pages):
            text = reader.pages[pnum].extract_text().lower()
            found_sections = []
            for kw in ['abstract', 'introduction', 'method', 'result', 'discussion', 'conclusion',
                       'flavor', 'aroma', 'fermentation', 'yeast', 'wort', 'hop', 'malt', 'beverage',
                       'machine learning', 'prediction']:
                if kw in text:
                    found_sections.append(kw)
            if found_sections:
                print(f'  Page {pnum+1}: {found_sections}')

    # Print last 2 pages
    if len(reader.pages) > 5:
        for pnum in [len(reader.pages)-2, len(reader.pages)-1]:
            if pnum >= 0:
                text = reader.pages[pnum].extract_text()
                print(f'\n--- Page {pnum+1} (last pages) ---')
                print(text[:2000])

except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()

print('\n=== DONE ===')
