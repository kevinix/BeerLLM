#!/usr/bin/env python3
"""Execute analysis via subprocess from within the existing environment."""
import subprocess, sys, os

cmds = [
    [sys.executable, '-m', 'pip', 'install', '--break-system-packages', 'openpyxl', 'pypdf2'],
    [sys.executable, '-c', '''
import zipfile, xml.etree.ElementTree as ET, os, re, json

BASE = os.path.dirname(os.path.abspath("__file__"))
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
P_NS = 'http://schemas.openxmlformats.org/package/2006/relationships'

for fname in ['01_啤酒配方.xlsx', '02_酿造步骤.xlsx', '03_原料清单.xlsx']:
    path = os.path.join(BASE, fname)
    print(f"\\n{'='*80}")
    print(f"FILE: {fname}")
    print(f"{'='*80}")

    if not os.path.exists(path):
        print(f"NOT FOUND at {path}")
        continue

    with zipfile.ZipFile(path) as z:
        # Shared strings
        ss = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.parse(z.open('xl/sharedStrings.xml')).getroot()
            for si in root.findall(f'.//{{{NS}}}si'):
                t = si.find(f'.//{{{NS}}}t')
                ss.append(t.text if t is not None else '')
        print(f"Shared strings: {len(ss)}")

        # Sheets
        wb = ET.parse(z.open('xl/workbook.xml')).getroot()
        sheets = []
        for sh in wb.findall(f'.//{{{NS}}}sheet'):
            sname = sh.get('name')
            rid = sh.get(f'{{{R_NS}}}id')
            sheets.append({'name': sname, 'rid': rid})
        print(f"Sheets: {len(sheets)}")
        for s in sheets:
            print(f"  - '{s['name']}'")

        # Relationships
        rels = ET.parse(z.open('xl/_rels/workbook.xml.rels')).getroot()
        rid_map = {}
        for rel in rels.findall(f'.//{{{P_NS}}}Relationship'):
            rid_map[rel.get('Id')] = rel.get('Target')

        for s in sheets:
            target = rid_map.get(s['rid'], '')
            spath = f'xl/{target}'
            print(f"\\n--- Sheet: {s['name']} ---")

            sroot = ET.parse(z.open(spath)).getroot()
            dim = sroot.find(f'.//{{{NS}}}dimension')
            dim_ref = dim.get('ref') if dim is not None else 'unknown'
            print(f"Dimension: {dim_ref}")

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
                        val = ss[int(float(val))] if int(float(val)) < len(ss) else val
                    cells[cl] = val
                if cells: rows[rn] = cells

            cols = sorted(set(c for r in rows.values() for c in r.keys()),
                key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))

            ordered = [(rn, [rows[rn].get(c, '') for c in cols]) for rn in sorted(rows.keys())]
            print(f"Columns: {cols}")
            print(f"Rows: {len(ordered)}")
            if ordered:
                print(f"Row 1: {ordered[0][1]}")
                for i, (rn, rv) in enumerate(ordered[1:min(9, len(ordered))]):
                    print(f"R{rn}: {rv}")
                if len(ordered) > 9:
                    print(f"... ({len(ordered)-9} more) ...")
                    for rn, rv in ordered[-3:]:
                        print(f"R{rn}: {rv}")
''']
]

for cmd in cmds:
    print(f"Running: {' '.join(cmd[:3])}...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
    if result.stderr:
        print(f"STDERR: {result.stderr[:500]}")
