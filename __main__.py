#!/usr/bin/env python3
"""Entry point - being importable."""
import sys, os, zipfile, xml.etree.ElementTree as ET, re

BASE = os.path.dirname(os.path.abspath(__file__))
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

def read_xlsx_sheets(fpath):
    with zipfile.ZipFile(fpath) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.parse(z.open("xl/sharedStrings.xml")).getroot()
            for si in root.findall(f".//{{{NS}}}si"):
                t = si.find(f".//{{{NS}}}t")
                ss.append(t.text if t is not None else "")
        wb = ET.parse(z.open("xl/workbook.xml")).getroot()
        sheets = [(sh.get("name"), sh.get(f"{{{R_NS}}}id")) for sh in wb.findall(f".//{{{NS}}}sheet")]
        rels = ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
        rid_map = {rel.get("Id"): rel.get("Target") for rel in rels.findall(f".//{{{P_NS}}}Relationship")}
        result = []
        for sname, rid in sheets:
            target = rid_map.get(rid, "")
            spath = f"xl/{target}"
            if spath not in z.namelist(): continue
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
            result.append({"name": sname, "cols": cols, "data": ordered})
        return result

def main():
    for fname in ["01_啤酒配方.xlsx", "02_酿造步骤.xlsx", "03_原料清单.xlsx"]:
        fpath = os.path.join(BASE, fname)
        print(f"\n{'='*100}")
        print(f"FILE: {fname}")
        print(f"{'='*100}")
        sheets = read_xlsx_sheets(fpath)
        for s in sheets:
            print(f"\n--- Sheet: '{s['name']}' ---")
            print(f"  Columns ({len(s['cols'])}): {s['cols']}")
            d = s['data']
            print(f"  Rows: {len(d)}")
            if d:
                print(f"  Row 1 (header): {d[0][1]}")
                for rn, rv in d[1:min(9, len(d))]:
                    print(f"  R{rn}: {rv}")
                if len(d) > 9:
                    print(f"  ... ({len(d)-9} more) ...")
                    for rn, rv in d[-2:]:
                        print(f"  R{rn}: {rv}")

    # PDF
    pdf_path = os.path.join(BASE, "s41467-024-46346-0.pdf")
    print(f"\n{'='*100}")
    print(f"PDF: s41467-024-46346-0.pdf")
    print(f"{'='*100}")
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(pdf_path)
        print(f"Pages: {len(reader.pages)}")
        for pn in range(min(5, len(reader.pages))):
            print(f"\n--- Page {pn+1} ---")
            print(reader.pages[pn].extract_text()[:2000])
    except ImportError:
        print("PyPDF2 not available")

if __name__ == "__main__":
    main()
