#!/usr/bin/env python3
"""Direct analysis - no pip dependencies required.
Uses only Python standard library zipfile and xml.etree.ElementTree.
Saves output to a text file."""
import zipfile, xml.etree.ElementTree as ET, os, re, sys

BASE = "/Users/kevinix/Documents/Code/BeerLLM"
OUT = "/Users/kevinix/Documents/Code/BeerLLM/analysis_output.txt"
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

def run():
    lines = []
    def out(s=""): lines.append(str(s))

    for fname, label in [("01_啤酒配方.xlsx", "BEER RECIPES"), ("02_酿造步骤.xlsx", "BREWING STEPS"), ("03_原料清单.xlsx", "INGREDIENT LIST")]:
        path = os.path.join(BASE, fname)
        out("=" * 100)
        out(f"FILE: {fname} ({label})  Size: {os.path.getsize(path)} bytes")
        out("=" * 100)

        try:
            # Try openpyxl first
            import importlib, sys
            spec = importlib.util.find_spec("openpyxl")
            if spec:
                import openpyxl
                wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
                out(f"Sheets: {len(wb.sheetnames)}")
                for sname in wb.sheetnames:
                    ws = wb[sname]
                    rows = list(ws.iter_rows(values_only=True))
                    out(f"\n--- Sheet: {sname} ---")
                    out(f"  Dimensions: {ws.dimensions}")
                    out(f"  Rows: {len(rows)}")
                    if rows:
                        out(f"  Headers ({len(rows[0])} cols): {list(rows[0])}")
                        out(f"\n  First 8 data rows:")
                        for i, r in enumerate(rows[1:min(9, len(rows))], 1):
                            out(f"    {i}: {list(r)}")
                        if len(rows) > 9:
                            out(f"    ... ({len(rows)-9} more rows) ...")
                            out(f"  Last 3 rows:")
                            for r in rows[-3:]:
                                out(f"    {list(r)}")
                wb.close()
                continue
        except:
            pass

        # Fallback to manual zip/XML parsing
        with zipfile.ZipFile(path) as z:
            out(f"Files in ZIP: {[f for f in z.namelist() if 'sheet' in f or 'shared' in f or 'workbook' in f]}")
            ss = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.parse(z.open("xl/sharedStrings.xml")).getroot()
                for si in root.findall(f".//{{{NS}}}si"):
                    t = si.find(f".//{{{NS}}}t")
                    ss.append(t.text if t is not None else "")
                out(f"Shared strings: {len(ss)}")

            wb = ET.parse(z.open("xl/workbook.xml")).getroot()
            sheets = [(sh.get("name"), sh.get(f"{{{R_NS}}}id")) for sh in wb.findall(f".//{{{NS}}}sheet")]
            out(f"Sheets: {len(sheets)}: {[s[0] for s in sheets]}")

            rels = ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
            rid_map = {rel.get("Id"): rel.get("Target") for rel in rels.findall(f".//{{{P_NS}}}Relationship")}

            for sname, rid in sheets:
                target = rid_map.get(rid, "")
                spath = f"xl/{target}"
                sroot = ET.parse(z.open(spath)).getroot()
                dim = sroot.find(f".//{{{NS}}}dimension")
                dim_ref = dim.get("ref") if dim is not None else "unknown"
                out(f"\n--- Sheet: {sname}  (dim={dim_ref}) ---")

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
                out(f"  Columns ({len(cols)}): {cols}")
                out(f"  Data rows: {len(ordered)}")
                if ordered:
                    out(f"  Row 1: {ordered[0][1]}")
                    out(f"\n  Sample data:")
                    for i, (rn, rv) in enumerate(ordered[1:min(9, len(ordered))]):
                        out(f"    R{rn}: {rv}")
                    if len(ordered) > 9:
                        out(f"    ... ({len(ordered)-9} more) ...")
                        out(f"  Last 3 rows:")
                        for rn, rv in ordered[-3:]:
                            out(f"    R{rn}: {rv}")
    out()

    # PDF
    pdf_path = os.path.join(BASE, "s41467-024-46346-0.pdf")
    out("=" * 100)
    out(f"PDF: s41467-024-46346-0.pdf")
    out("=" * 100)

    try:
        # Try PyPDF2
        import importlib
        spec = importlib.util.find_spec("PyPDF2")
        if spec:
            import PyPDF2
            reader = PyPDF2.PdfReader(pdf_path)
            out(f"Pages: {len(reader.pages)}")
            if reader.metadata:
                out(f"Metadata:")
                for k, v in reader.metadata.items():
                    out(f"  {k}: {v}")

            for pn in range(min(5, len(reader.pages))):
                text = reader.pages[pn].extract_text()
                out(f"\n--- Page {pn+1} ---")
                out(text[:2000])

            out("\n--- Section Keyword Search ---")
            keywords = ["abstract", "introduct", "method", "result", "discussion", "conclusion",
                       "machine learning", "deep learning", "neural", "prediction",
                       "fermentation", "yeast", "beer", "alcohol", "flavor", "aroma",
                       "brew", "wort", "feature", "classification", "regression", "accuracy",
                       "dataset", "training", "model"]
            for pn in range(len(reader.pages)):
                text = reader.pages[pn].extract_text().lower()
                found = [kw for kw in keywords if kw in text]
                if found:
                    out(f"  P{pn+1}: {found}")

            if len(reader.pages) > 5:
                out("\n--- Last 2 pages ---")
                for pn in [len(reader.pages)-2, len(reader.pages)-1]:
                    text = reader.pages[pn].extract_text()
                    out(f"\nPage {pn+1}:")
                    out(text[:2000])

            # Extract all text for full analysis
            out("\n\n--- FULL TEXT EXTRACTION ---")
            for pn in range(len(reader.pages)):
                text = reader.pages[pn].extract_text()
                out(f"\n=== PAGE {pn+1} ===")
                out(text)
        else:
            out("PyPDF2 not installed. Install with: pip install --break-system-packages pypdf2")
    except Exception as e:
        out(f"ERROR: {e}")
        import traceback
        out(traceback.format_exc())

    out("\n=== DONE ===")
    return "\n".join(lines)

# Write output
result = run()
with open(OUT, "w") as f:
    f.write(result)
print(f"Output written to {OUT}")
print(f"Total characters: {len(result)}")
