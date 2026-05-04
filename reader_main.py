#!/usr/bin/env python3
"""
Main reader for BeerLLM data.
Usage: python3 reader_main.py
Writes output to /Users/kevinix/Documents/Code/BeerLLM/full_analysis.txt
"""
import json, os, re, sys, traceback as tb

BASE = "/Users/kevinix/Documents/Code/BeerLLM"
OUT = os.path.join(BASE, "full_analysis.txt")

def main():
    output = []

    # ---- TRY OPENPYXL FIRST ----
    try:
        import openpyxl
        output.append(f"Using openpyxl version {openpyxl.__version__}")
        use_openpyxl = True
    except ImportError:
        output.append("openpyxl not available, using fallback XML parser")
        use_openpyxl = False

    # ---- PROCESS EACH EXCEL ----
    for fname, label in [
        ("01_啤酒配方.xlsx", "BEER RECIPES (配方)"),
        ("02_酿造步骤.xlsx", "BREWING STEPS (步骤)"),
        ("03_原料清单.xlsx", "INGREDIENT LIST (原料)"),
    ]:
        fpath = os.path.join(BASE, fname)
        output.append(f"\n{'='*100}")
        output.append(f"FILE: {fname} ({label})")
        output.append(f"Size: {os.path.getsize(fpath)} bytes")
        output.append(f"{'='*100}")

        if use_openpyxl:
            try:
                wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
                output.append(f"Sheets: {len(wb.sheetnames)} -> {wb.sheetnames}")
                for sname in wb.sheetnames:
                    ws = wb[sname]
                    rows = list(ws.iter_rows(values_only=True))
                    output.append(f"\n--- Sheet: '{sname}' ---")
                    output.append(f"  Total rows (incl header): {len(rows)}")
                    output.append(f"  Max col: {ws.max_column}")
                    if rows:
                        output.append(f"  Headers: {list(rows[0])}")
                        # Column types
                        output.append(f"\n  Column analysis:")
                        for ci in range(len(rows[0])):
                            vals = [r[ci] for r in rows[1:min(6, len(rows))] if r[ci] is not None]
                            types = set(type(v).__name__ for v in vals)
                            output.append(f"    Col '{rows[0][ci]}': types={types}, samples={vals[:3]}")

                        output.append(f"\n  First 8 data rows:")
                        for i, r in enumerate(rows[1:min(9, len(rows))], 1):
                            output.append(f"    {i}: {list(r)}")
                        if len(rows) > 9:
                            output.append(f"    ... ({len(rows)-9} more rows) ...")
                            output.append(f"  Last 3 rows:")
                            for r in rows[-3:]:
                                output.append(f"    {list(r)}")
                wb.close()
                continue
            except Exception as e:
                output.append(f"openpyxl error: {e}")
                output.append("Falling back to XML parser...")

        # ---- FALLBACK: MANUAL ZIP/XML PARSING ----
        try:
            NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
            R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

            import zipfile, xml.etree.ElementTree as ET

            with zipfile.ZipFile(fpath) as z:
                # Shared strings
                ss = []
                if "xl/sharedStrings.xml" in z.namelist():
                    root = ET.parse(z.open("xl/sharedStrings.xml")).getroot()
                    for si in root.findall(f".//{{{NS}}}si"):
                        t = si.find(f".//{{{NS}}}t")
                        ss.append(t.text if t is not None else "")
                output.append(f"Shared strings: {len(ss)}")

                # Workbook
                wb = ET.parse(z.open("xl/workbook.xml")).getroot()
                sheets = [(sh.get("name"), sh.get(f"{{{R_NS}}}id"))
                         for sh in wb.findall(f".//{{{NS}}}sheet")]
                output.append(f"Sheets: {len(sheets)} -> {[s[0] for s in sheets]}")

                # Relationships
                rels = ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
                rid_map = {rel.get("Id"): rel.get("Target")
                          for rel in rels.findall(f".//{{{P_NS}}}Relationship")}

                for sname, rid in sheets:
                    target = rid_map.get(rid, "")
                    spath = f"xl/{target}"
                    output.append(f"\n--- Sheet: '{sname}' ---")

                    sroot = ET.parse(z.open(spath)).getroot()
                    dim = sroot.find(f".//{{{NS}}}dimension")
                    dim_ref = dim.get("ref") if dim is not None else "unknown"
                    output.append(f"  Dimension: {dim_ref}")

                    # Parse rows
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

                    # Sort columns alphabetically (A, B, C...)
                    cols = sorted(set(c for r in rows.values() for c in r.keys()),
                                key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))

                    ordered = [(rn, [rows[rn].get(c, "") for c in cols])
                              for rn in sorted(rows.keys())]

                    output.append(f"  Columns ({len(cols)}): {cols}")
                    output.append(f"  Data rows: {len(ordered)}")

                    if ordered:
                        output.append(f"  Row 1: {ordered[0][1]}")
                        output.append(f"\n  Sample data:")
                        for i, (rn, rv) in enumerate(ordered[1:min(9, len(ordered))], 1):
                            output.append(f"    R{rn}: {rv}")
                        if len(ordered) > 9:
                            output.append(f"    ... ({len(ordered)-9} more) ...")
                            output.append(f"  Last 3 rows:")
                            for rn, rv in ordered[-3:]:
                                output.append(f"    R{rn}: {rv}")
        except Exception as e:
            output.append(f"XML parse error: {e}")
            output.append(tb.format_exc())

    # ---- PDF ----
    pdf_path = os.path.join(BASE, "s41467-024-46346-0.pdf")
    output.append(f"\n{'='*100}")
    output.append(f"PDF: s41467-024-46346-0.pdf")
    output.append(f"Size: {os.path.getsize(pdf_path)} bytes")
    output.append(f"{'='*100}")

    try:
        import PyPDF2
        output.append(f"Using PyPDF2 version {PyPDF2.__version__}")
        reader = PyPDF2.PdfReader(pdf_path)
        output.append(f"Pages: {len(reader.pages)}")
        if reader.metadata:
            output.append(f"Metadata:")
            for k, v in reader.metadata.items():
                output.append(f"  {k}: {v}")

        # First 5 pages
        for pn in range(min(5, len(reader.pages))):
            text = reader.pages[pn].extract_text()
            output.append(f"\n{'#'*60}")
            output.append(f"# PAGE {pn+1}")
            output.append(f"{'#'*60}")
            output.append(text[:2500])

        # Keyword search across ALL pages
        output.append(f"\n{'#'*60}")
        output.append(f"# KEYWORD SEARCH (all pages)")
        output.append(f"{'#'*60}")
        keywords = ["abstract", "introduct", "method", "result", "discussion", "conclusion",
                   "machine learning", "deep learning", "neural", "prediction",
                   "fermentation", "yeast", "beer", "alcohol", "flavor", "aroma",
                   "brew", "wort", "feature", "classification", "regression",
                   "accuracy", "dataset", "training", "model", "validation",
                   "sensory", "taste", "smell", "odor"]
        for pn in range(len(reader.pages)):
            text = reader.pages[pn].extract_text().lower()
            found = [kw for kw in keywords if kw in text]
            if found:
                output.append(f"  P{pn+1:3d}: {found}")

        # Last 3 pages
        output.append(f"\n{'#'*60}")
        output.append(f"# LAST 3 PAGES")
        output.append(f"{'#'*60}")
        for pn in [len(reader.pages)-3, len(reader.pages)-2, len(reader.pages)-1]:
            if pn >= 0:
                text = reader.pages[pn].extract_text()
                output.append(f"\n--- PAGE {pn+1} ---")
                output.append(text[:2500])

        # Full text dump for absolutely everything
        output.append(f"\n{'#'*60}")
        output.append(f"# FULL TEXT - ALL PAGES")
        output.append(f"{'#'*60}")
        for pn in range(len(reader.pages)):
            text = reader.pages[pn].extract_text()
            if text.strip():
                output.append(f"\n=== PAGE {pn+1} ===")
                output.append(text)

    except ImportError:
        output.append("ERROR: PyPDF2 not installed. Installing...")
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--break-system-packages", "pypdf2"],
            capture_output=True, text=True
        )
        output.append(f"Install result: {result.returncode}")
        output.append(result.stdout[-200:])
        output.append(result.stderr[-200:])

        # Try again
        try:
            import PyPDF2
            output.append(f"After install, using PyPDF2 version {PyPDF2.__version__}")
            reader = PyPDF2.PdfReader(pdf_path)
            output.append(f"Pages: {len(reader.pages)}")
            # Just get first 5 pages
            for pn in range(min(5, len(reader.pages))):
                text = reader.pages[pn].extract_text()
                output.append(f"\n--- PAGE {pn+1} ---")
                output.append(text[:2000])
            # keyword search
            for pn in range(len(reader.pages)):
                text = reader.pages[pn].extract_text().lower()
                found = [kw for kw in ["abstract","introduct","method","result","discussion",
                        "machine learning","prediction","fermentation","yeast","beer",
                        "alcohol","flavor","aroma","brew","feature","accuracy","dataset","model"]
                        if kw in text]
                if found: output.append(f"  P{pn+1}: {found}")
        except Exception as e:
            output.append(f"Still cannot read PDF: {e}")
            output.append(tb.format_exc())
    except Exception as e:
        output.append(f"PDF ERROR: {e}")
        output.append(tb.format_exc())

    output.append("\n=== DONE ===")
    result = "\n".join(output)

    with open(OUT, "w") as f:
        f.write(result)

    print(f"Output written to: {OUT}")
    print(f"Total characters: {len(result)}")

    # Also print a quick summary
    for line in result.split("\n"):
        if any(s in line for s in ["FILE:", "Sheets:", "Rows:", "Columns", "Data rows",
                                     "Headers:", "Pages:", "Row 1:", "Col "]):
            print(line)

if __name__ == "__main__":
    main()
