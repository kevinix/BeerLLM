#!/usr/bin/env python3
"""
Minimal dependency analysis of BeerLLM data files.
Uses only standard library (zipfile, xml.etree.ElementTree) for xlsx.
For PDF, tries PyPDF2 if available.
Outputs to stdout.
"""
import zipfile, xml.etree.ElementTree as ET, os, re, sys

BASE = os.path.dirname(os.path.abspath(__file__))
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

def parse_xlsx(path):
    with zipfile.ZipFile(path) as z:
        # Shared strings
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
        results = []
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
                if cells: rows[rn] = cells
            cols = sorted(set(c for r in rows.values() for c in r.keys()),
                key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))
            ordered = [(rn, [rows[rn].get(c, "") for c in cols]) for rn in sorted(rows.keys())]
            results.append({"name": sname, "cols": cols, "rows": ordered})
        return results

for fname, label in [("01_啤酒配方.xlsx", "BEER RECIPES"), ("02_酿造步骤.xlsx", "BREWING STEPS"), ("03_原料清单.xlsx", "INGREDIENT LIST")]:
    fpath = os.path.join(BASE, fname)
    print(f"\n{'='*100}")
    print(f"FILE: {fname} ({label})  Size: {os.path.getsize(fpath)} bytes")
    print(f"{'='*100}")
    sheets = parse_xlsx(fpath)
    print(f"Sheets ({len(sheets)}):")
    for s in sheets:
        print(f"  '{s['name']}': {len(s['rows'])} rows, {len(s['cols'])} cols: {s['cols']}")
        if s['rows']:
            print(f"    Row 1: {s['rows'][0][1]}")
            for rn, rv in s['rows'][1:min(6, len(s['rows']))]:
                print(f"    R{rn}: {rv}")
            if len(s['rows']) > 6:
                print(f"    ... ({len(s['rows'])-6} more rows)")
                for rn, rv in s['rows'][-2:]:
                    print(f"    R{rn}: {rv}")

print(f"\n{'='*100}")
print(f"PDF: s41467-024-46346-0.pdf")
print(f"{'='*100}")
pdf_path = os.path.join(BASE, "s41467-024-46346-0.pdf")
try:
    import PyPDF2
    reader = PyPDF2.PdfReader(pdf_path)
    print(f"Pages: {len(reader.pages)}")
    if reader.metadata:
        for k, v in reader.metadata.items(): print(f"  {k}: {v}")
    for pn in range(min(5, len(reader.pages))):
        print(f"\n--- PAGE {pn+1} ---")
        print(reader.pages[pn].extract_text()[:2000])
    print("\n--- KEYWORD MAP ---")
    for pn in range(len(reader.pages)):
        t = reader.pages[pn].extract_text().lower()
        f = [kw for kw in ["abstract","introduct","method","result","discussion","conclusion",
            "machine learning","prediction","fermentation","yeast","beer","alcohol",
            "flavor","aroma","brew","feature","accuracy","dataset","model","training","neural"]
            if kw in t]
        if f: print(f"  P{pn+1}: {f}")
    for pn in range(max(0, len(reader.pages)-3), len(reader.pages)):
        if pn >= 5:
            print(f"\n--- PAGE {pn+1} ---")
            print(reader.pages[pn].extract_text()[:2000])
except ImportError:
    print("PyPDF2 not available. Cannot read PDF without it.")
    print("Install: pip install --break-system-packages pypdf2")

print("\n=== DONE ===")
