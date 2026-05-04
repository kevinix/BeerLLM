#!/usr/bin/env python3
"""Read and summarize BeerLLM project Excel files and PDF."""

import os
import sys

EXCEL_FILES = {
    "01_啤酒配方.xlsx": "Beer Recipes",
    "02_酿造步骤.xlsx": "Brewing Steps",
    "03_原料清单.xlsx": "Ingredient List",
}

PDF_FILE = "s41467-024-46346-0.pdf"

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # --- Process Excel files ---
    try:
        import openpyxl
        print("=== openpyxl version:", openpyxl.__version__, "===\n")

        for fname, label in EXCEL_FILES.items():
            fpath = os.path.join(base_dir, fname)
            print(f"{'='*80}")
            print(f"FILE: {fname} ({label})")
            print(f"{'='*80}\n")

            wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
            print(f"Number of sheets: {len(wb.sheetnames)}")
            print(f"Sheet names: {wb.sheetnames}")

            for sname in wb.sheetnames:
                ws = wb[sname]
                print(f"\n--- Sheet: '{sname}' ---")
                print(f"  Dimensions: {ws.dimensions}")
                print(f"  Max row: {ws.max_row}, Max col: {ws.max_column}")

                # Read all rows
                rows = list(ws.iter_rows(values_only=True))
                total_rows = len(rows)
                print(f"  Total data rows (including header): {total_rows}")

                if total_rows > 0:
                    # Headers
                    headers = rows[0]
                    print(f"\n  Column Headers ({len(headers)} columns):")
                    for i, h in enumerate(headers, 1):
                        print(f"    Col {i}: {h}")

                    # Sample data (first 10 data rows)
                    print(f"\n  Sample Data (first {min(10, total_rows-1)} rows after header):")
                    for idx, row in enumerate(rows[1:min(11, total_rows)], 1):
                        print(f"    Row {idx}: {row}")

                    # Last rows
                    if total_rows > 11:
                        print(f"\n  Last {min(5, total_rows-11)} rows:")
                        for idx, row in enumerate(rows[-5:], total_rows - 4):
                            print(f"    Row {idx}: {row}")

                    # Data types per column (sample)
                    print(f"\n  Data types in sample:")
                    if len(rows) > 1:
                        for i, h in enumerate(headers):
                            sample_vals = []
                            for r in rows[1:min(6, total_rows)]:
                                if i < len(r):
                                    sample_vals.append(r[i])
                            types = set(type(v).__name__ for v in sample_vals if v is not None)
                            non_none = [v for v in sample_vals if v is not None]
                            print(f"    '{h}': types={types}, sample_vals={non_none[:3]}")
                print()

            wb.close()

    except ImportError:
        print("ERROR: openpyxl not installed. Install with: pip install openpyxl")
        sys.exit(1)

    # --- Process PDF ---
    print(f"\n{'='*80}")
    print(f"FILE: {PDF_FILE} (Scientific Paper)")
    print(f"{'='*80}\n")

    pdf_path = os.path.join(base_dir, PDF_FILE)
    if not os.path.exists(pdf_path):
        print(f"ERROR: {pdf_path} not found")
        sys.exit(1)

    try:
        import PyPDF2
        print(f"PyPDF2 version: {PyPDF2.__version__}")

        with open(pdf_path, 'rb') as fh:
            reader = PyPDF2.PdfReader(fh)
            num_pages = len(reader.pages)
            print(f"Total pages: {num_pages}")

            # Metadata
            meta = reader.metadata
            if meta:
                print(f"Metadata:")
                for k, v in meta.items():
                    print(f"  {k}: {v}")

            # Read first several pages for abstract and intro
            print("\n--- First 8 pages (Abstract + Introduction) ---")
            text_parts = []
            for i in range(min(8, num_pages)):
                page = reader.pages[i]
                text = page.extract_text()
                text_parts.append(f"\n[Page {i+1}]\n{text[:2000]}")

            full_text = "".join(text_parts)
            print(full_text[:8000])  # Print up to 8000 chars
            print(f"\n[... total extracted text from first 8 pages: {len(full_text)} chars ...]")

            # Also read the last 2 pages (Conclusion/Discussion)
            if num_pages > 10:
                print(f"\n--- Last 2 pages (pages {num_pages-1}-{num_pages}) ---")
                text_parts = []
                for i in [num_pages-2, num_pages-1]:
                    page = reader.pages[i]
                    text = page.extract_text()
                    text_parts.append(f"\n[Page {i+1}]\n{text[:2000]}")
                full_text_end = "".join(text_parts)
                print(full_text_end[:4000])
                print(f"\n[... total extracted text from last 2 pages: {len(full_text_end)} chars ...]")

            # Search for key sections
            print("\n--- Key Section Search ---")
            keywords = ['abstract', 'introduction', 'method', 'result', 'discussion', 'conclusion',
                       'brewing', 'fermentation', 'yeast', 'beer', 'wort', 'hop', 'malt']
            # Check a middle page too
            mid_page_idx = min(num_pages // 2, num_pages - 1)
            for i in [0, 1, 2, mid_page_idx, num_pages-2, num_pages-1]:
                if i < num_pages:
                    page = reader.pages[i]
                    text = page.extract_text().lower()
                    found = [kw for kw in keywords if kw in text]
                    if found:
                        print(f"  Page {i+1}: keywords found: {found}")

    except ImportError:
        print("ERROR: PyPDF2 not installed. Install with: pip install PyPDF2")
        sys.exit(1)

    print("\n=== DONE ===")

if __name__ == "__main__":
    main()
