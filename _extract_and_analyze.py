#!/usr/bin/env python3
"""
Complete analysis script. Zero external dependencies.
Extracts xlsx content and reads PDF text.
"""
import zipfile, xml.etree.ElementTree as ET, os, re, sys

BASE = os.path.dirname(os.path.abspath(__file__))
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

def parse_xlsx(path):
    with zipfile.ZipFile(path) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.parse(z.open("xl/sharedStrings.xml")).getroot()
            for si in root.findall(f".//{{{NS}}}si"):
                t = si.find(f".//{{{NS}}}t")
                ss.append(t.text if t is not None else "")
        wb_root = ET.parse(z.open("xl/workbook.xml")).getroot()
        sheets = [(sh.get("name"), sh.get(f"{{{R_NS}}}id")) for sh in wb_root.findall(f".//{{{NS}}}sheet")]
        rels_root = ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
        rid_map = {rel.get("Id"): rel.get("Target") for rel in rels_root.findall(f".//{{{P_NS}}}Relationship")}
        out = []
        for sname, rid in sheets:
            target = rid_map.get(rid, "")
            spath = f"xl/{target}"
            if spath not in z.namelist():
                continue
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
                        idx = int(float(val))
                        val = ss[idx] if idx < len(ss) else val
                    cells[cl] = val
                if cells:
                    rows[rn] = cells
            cols = sorted(set(c for r in rows.values() for c in r.keys()),
                key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))
            ordered = [(rn, [rows[rn].get(c, "") for c in cols]) for rn in sorted(rows.keys())]
            out.append({"name": sname, "cols": cols, "data": ordered})
        return out

def extract_xlsx_xml(path):
    """Extract the raw XML content of all sheets from xlsx."""
    with zipfile.ZipFile(path) as z:
        result = {"sheets": {}}
        for fname in z.namelist():
            if fname.startswith("xl/worksheets/sheet"):
                result["sheets"][fname] = z.read(fname).decode("utf-8", errors="replace")
        if "xl/sharedStrings.xml" in z.namelist():
            result["sharedStrings"] = z.read("xl/sharedStrings.xml").decode("utf-8", errors="replace")
        return result

# Process each file
for fname, label in [("01_啤酒配方.xlsx", "BEER RECIPES"), ("02_酿造步骤.xlsx", "BREWING STEPS"), ("03_原料清单.xlsx", "INGREDIENT LIST")]:
    fpath = os.path.join(BASE, fname)
    print(f"\n{'='*100}")
    print(f"FILE: {fname} ({label})  Size: {os.path.getsize(fpath)} bytes")
    print(f"{'='*100}")
    try:
        sheets = parse_xlsx(fpath)
        print(f"Number of sheets: {len(sheets)}")
        for s in sheets:
            print(f"\n--- Sheet: '{s['name']}' ---")
            print(f"  Columns ({len(s['cols'])}): {s['cols']}")
            data = s['data']
            print(f"  Data rows: {len(data)}")
            if data:
                print(f"  Row 1 (header): {data[0][1]}")
                print(f"\n  Sample data (rows 2-{min(9, len(data))}):")
                for rn, rv in data[1:min(9, len(data))]:
                    print(f"    R{rn}: {rv}")
                if len(data) > 9:
                    print(f"  ... ({len(data)-9} more rows) ...")
                    for rn, rv in data[-3:]:
                        print(f"    R{rn}: {rv}")

                # Find unique values for each column (for small datasets)
                if len(data) < 50:
                    print(f"\n  Column value analysis:")
                    for ci, col in enumerate(s['cols']):
                        vals = [rv[ci] for _, rv in data[1:]]
                        unique = list(dict.fromkeys(vals))
                        print(f"    {col}: {len(unique)} unique values")
                        if len(unique) <= 20:
                            print(f"      Values: {unique}")
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback; traceback.print_exc()

# PDF
print(f"\n{'='*100}")
print(f"PDF: s41467-024-46346-0.pdf")
print(f"{'='*100}")
pdf_path = os.path.join(BASE, "s41467-024-46346-0.pdf")
if not os.path.exists(pdf_path):
    print(f"NOT FOUND at {pdf_path}")
else:
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(pdf_path)
        print(f"Total pages: {len(reader.pages)}")
        print(f"Metadata:")
        if reader.metadata:
            for k, v in reader.metadata.items():
                print(f"  {k}: {v}")
        # First 5 pages
        for pn in range(min(5, len(reader.pages))):
            text = reader.pages[pn].extract_text()
            print(f"\n{'#'*60}")
            print(f"# PAGE {pn+1}")
            print(f"{'#'*60}")
            print(text[:2500])
        # Full keyword map
        print(f"\n{'#'*60}")
        print(f"# KEYWORD MAP (all pages)")
        print(f"{'#'*60}")
        keywords = ["abstract","introduct","method","result","discussion","conclusion",
                    "machine learning","deep learning","neural network","prediction",
                    "fermentation","yeast","beer","alcohol","flavor","aroma",
                    "brew","wort","feature extraction","classification","regression",
                    "accuracy","dataset","training","model","validation","sensory",
                    "taste","smell","odor","compound","molecule","chemical","GC-MS",
                    "HPLC","spectroscopy","electronic nose","electronic tongue"]
        for pn in range(len(reader.pages)):
            text = reader.pages[pn].extract_text().lower()
            found = [kw for kw in keywords if kw in text]
            if found:
                print(f"  P{pn+1:3d}: {found}")
        # Last pages
        for pn in [len(reader.pages)-3, len(reader.pages)-2, len(reader.pages)-1]:
            if pn >= 5:
                text = reader.pages[pn].extract_text()
                print(f"\n{'#'*60}")
                print(f"# PAGE {pn+1}")
                print(f"{'#'*60}")
                print(text[:2500])
    except ImportError:
        print("PyPDF2 not available, need pip install")

print("\n=== DONE ===")
