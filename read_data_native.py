#!/usr/bin/env python3
"""Read BeerLLM data using native Python libraries (no pip required)."""
import zipfile, xml.etree.ElementTree as ET, os, re, json

BASE = os.path.dirname(os.path.abspath(__file__))

def read_xlsx(path):
    """Parse xlsx using only standard library."""
    NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    R_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    P_NS = 'http://schemas.openxmlformats.org/package/2006/relationships'

    with zipfile.ZipFile(path) as z:
        # List all files in zip
        print('  Files in ZIP:')
        for f in z.namelist():
            print(f'    {f}')

        # Shared strings
        ss = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.parse(z.open('xl/sharedStrings.xml')).getroot()
            for si in root.findall(f'.//{{{NS}}}si'):
                t = si.find(f'.//{{{NS}}}t')
                ss.append(t.text if t is not None else '')
        print(f'  Shared strings count: {len(ss)}')

        # Workbook
        wb = ET.parse(z.open('xl/workbook.xml')).getroot()
        sheets = []
        for sh in wb.findall(f'.//{{{NS}}}sheet'):
            name = sh.get('name')
            rid = sh.get(f'{{{R_NS}}}id')
            sheets.append({'name': name, 'rid': rid})
        print(f'  Sheets defined: {len(sheets)}')
        for s in sheets:
            print(f'    {s["name"]}  (rid={s["rid"]})')

        # Relationships
        if 'xl/_rels/workbook.xml.rels' in z.namelist():
            rels = ET.parse(z.open('xl/_rels/workbook.xml.rels')).getroot()
            rid_map = {}
            for rel in rels.findall(f'.//{{{P_NS}}}Relationship'):
                rid_map[rel.get('Id')] = rel.get('Target')

            # Read each sheet
            for s in sheets:
                target = rid_map.get(s['rid'], '')
                spath = f'xl/{target}'
                print(f'\n  --- Reading sheet "{s["name"]}" from {spath} ---')
                if spath not in z.namelist():
                    print(f'    NOT FOUND in zip')
                    continue

                sroot = ET.parse(z.open(spath)).getroot()
                # Get dimensions
                dim = sroot.find(f'.//{{{NS}}}dimension')
                dim_ref = dim.get('ref') if dim is not None else 'unknown'
                print(f'    Dimension: {dim_ref}')

                rows = {}
                for row in sroot.findall(f'.//{{{NS}}}row'):
                    rn = int(row.get('r', 0))
                    cells = {}
                    for c in row.findall(f'{{{NS}}}c'):
                        ref = c.get('r', '')
                        col_match = re.match(r'([A-Z]+)', ref)
                        if not col_match: continue
                        cl = col_match.group(1)
                        v_el = c.find(f'{{{NS}}}v')
                        val = v_el.text if v_el is not None else ''
                        if c.get('t') == 's' and val:
                            idx = int(float(val))
                            val = ss[idx] if idx < len(ss) else val
                        cells[cl] = val
                    if cells:
                        rows[rn] = cells

                # Sort columns
                all_cols = sorted(set(c for r in rows.values() for c in r.keys()),
                    key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))

                ordered = [(rn, [rows[rn].get(c, '') for c in all_cols]) for rn in sorted(rows.keys())]

                print(f'    Columns ({len(all_cols)}): {all_cols}')
                print(f'    Data rows: {len(ordered)}')
                if ordered:
                    print(f'    Row 1: {ordered[0][1]}')
                    for rn, rv in ordered[1:min(6, len(ordered))]:
                        print(f'    R{rn}: {rv}')
                    if len(ordered) > 6:
                        print(f'    ... ({len(ordered)-6} more rows)')
                        for rn, rv in ordered[-3:]:
                            print(f'    R{rn}: {rv}')

# Process each Excel file
for fname, label in [
    ('01_啤酒配方.xlsx', 'BEER RECIPES'),
    ('02_酿造步骤.xlsx', 'BREWING STEPS'),
    ('03_原料清单.xlsx', 'INGREDIENT LIST')
]:
    path = os.path.join(BASE, fname)
    size = os.path.getsize(path)
    print(f'\n{"="*100}')
    print(f'FILE: {fname} ({label}), Size: {size} bytes')
    print(f'{"="*100}')
    try:
        read_xlsx(path)
    except Exception as e:
        print(f'ERROR: {e}')
        import traceback; traceback.print_exc()

print('\n\n=== DONE ===')
