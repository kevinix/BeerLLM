#!/bin/bash
# Execute analysis via osascript to run in Terminal
PYTHON_CODE='import zipfile, xml.etree.ElementTree as ET, os, re, sys
BASE = "/Users/kevinix/Documents/Code/BeerLLM"
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

# Try to import openpyxl first
try:
    import openpyxl
    USE_OPENPYXL = True
except:
    USE_OPENPYXL = False

for fname, label in [("01_啤酒配方.xlsx", "BEER RECIPES"), ("02_酿造步骤.xlsx", "BREWING STEPS"), ("03_原料清单.xlsx", "INGREDIENT LIST")]:
    path = os.path.join(BASE, fname)
    print("=" * 100)
    print(f"FILE: {fname} ({label})")
    print("=" * 100)

    if USE_OPENPYXL:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        print(f"Sheets: {len(wb.sheetnames)}")
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows = list(ws.iter_rows(values_only=True))
            print(f"\\n--- Sheet: {sname} ---")
            print(f"Rows: {len(rows)}, Cols: {ws.max_column if ws.max_column else len(rows[0]) if rows else 0}")
            if rows:
                print(f"Headers: {list(rows[0])}")
                print(f"\\nFirst 5 data rows:")
                for i, r in enumerate(rows[1:6], 1):
                    print(f"  {i}: {list(r)}")
                if len(rows) > 6:
                    print(f"  ... ({len(rows)-6} more) ...")
                    for r in rows[-3:]:
                        print(f"  {list(r)}")
        wb.close()
    else:
        with zipfile.ZipFile(path) as z:
            ss = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.parse(z.open("xl/sharedStrings.xml")).getroot()
                for si in root.findall(f".//{{{NS}}}si"):
                    t = si.find(f".//{{{NS}}}t")
                    ss.append(t.text if t is not None else "")
            print(f"Shared strings: {len(ss)}")
            wb = ET.parse(z.open("xl/workbook.xml")).getroot()
            sheets = []
            for sh in wb.findall(f".//{{{NS}}}sheet"):
                sheets.append((sh.get("name"), sh.get(f"{{{R_NS}}}id")))
            print(f"Sheets: {len(sheets)}")
            rels = ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
            rid_map = {}
            for rel in rels.findall(f".//{{{P_NS}}}Relationship"):
                rid_map[rel.get("Id")] = rel.get("Target")
            for sname, rid in sheets:
                target = rid_map.get(rid, "")
                spath = f"xl/{target}"
                sroot = ET.parse(z.open(spath)).getroot()
                rows = {}
                for row in sroot.findall(f".//{{{NS}}}row"):
                    rn = int(row.get("r", 0))
                    cells = {}
                    for c in row.findall(f"{{{NS}}}c"):
                        ref = c.get("r", "")
                        m = re.match(r"([A-Z]+)", ref)
                        if not m: continue
                        cl = m.group(1)
                        ve = c.find(f"{{{NS}}}v")
                        val = ve.text if ve is not None else ""
                        if c.get("t") == "s" and val:
                            val = ss[int(float(val))] if int(float(val)) < len(ss) else val
                        cells[cl] = val
                    if cells: rows[rn] = cells
                cols = sorted(set(c for r in rows.values() for c in r.keys()),
                    key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))
                ordered = [(rn, [rows[rn].get(c, "") for c in cols]) for rn in sorted(rows.keys())]
                print(f"\\n--- Sheet: {sname} ---")
                print(f"Columns ({len(cols)}): {cols}")
                print(f"Data rows: {len(ordered)}")
                if ordered:
                    print(f"Row 1 (title): {ordered[0][1]}")
                    for i, (rn, rv) in enumerate(ordered[1:6]):
                        print(f"R{rn}: {rv}")
                    if len(ordered) > 6:
                        print(f"  ... ({len(ordered)-6} more) ...")
                        for rn, rv in ordered[-3:]:
                            print(f"R{rn}: {rv}")

print("\\n" + "=" * 100)
print("DONE WITH EXCEL FILES")
print("=" * 100)

# Now PDF
pdf_path = os.path.join(BASE, "s41467-024-46346-0.pdf")
print(f"PDF: {pdf_path}")
try:
    from PyPDF2 import PdfReader
    reader = PdfReader(pdf_path)
    print(f"Pages: {len(reader.pages)}")
    print(f"Metadata: {dict(reader.metadata) if reader.metadata else 'N/A'}")
    for pn in range(min(5, len(reader.pages))):
        text = reader.pages[pn].extract_text()
        print(f"\\n--- Page {pn+1} ---")
        print(text[:2000])
    # Keyword search
    print("\\n--- Section Search ---")
    for pn in range(len(reader.pages)):
        text = reader.pages[pn].extract_text().lower()
        found = [kw for kw in ["abstract","introduct","method","result","discussion","conclusion","machine learning","deep learning","prediction","fermentation","yeast","beer","alcohol","flavor","aroma","brew","feature","classification","regression"] if kw in text]
        if found: print(f"  P{pn+1}: {found}")
    for pn in [len(reader.pages)-2, len(reader.pages)-1]:
        text = reader.pages[pn].extract_text()
        print(f"\\n--- Page {pn+1} ---")
        print(text[:2000])
except Exception as e:
    print(f"ERROR with PDF: {e}")
    import traceback; traceback.print_exc()

print("\\n=== DONE ===")
'

ESCAPED=$(python3 -c "import json; print(json.dumps('''$PYTHON_CODE'''))")
osascript -e "tell application \"Terminal\" to do script \"cd /Users/kevinix/Documents/Code/BeerLLM && python3 -c 'import subprocess,sys; subprocess.run([sys.executable,\\\"-m\\\",\\\"pip\\\",\\\"install\\\",\\\"--break-system-packages\\\",\\\"openpyxl\\\",\\\"pypdf2\\\"],capture_output=True)' && python3 -c \\\"$ESCAPED\\\" > analysis_output.txt 2>&1; cat analysis_output.txt\""
