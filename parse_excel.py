#!/usr/bin/env python3
"""
Parse BeerLLM Excel files (01_啤酒配方.xlsx, 02_酿造步骤.xlsx, 03_原料清单.xlsx)
and generate a comprehensive markdown analysis report at _data_analysis.md.

Uses ONLY Python standard library modules — NO pip packages required.
  - zipfile, xml.etree.ElementTree  (for xlsx parsing)
  - os, re, sys, datetime, collections

Usage:
  cd /Users/kevinix/Documents/Code/BeerLLM
  python3 parse_excel.py

Output:
  /Users/kevinix/Documents/Code/BeerLLM/_data_analysis.md
"""
import zipfile, xml.etree.ElementTree as ET, os, re, sys, datetime
from collections import OrderedDict

BASE = "/Users/kevinix/Documents/Code/BeerLLM"
OUTPUT = os.path.join(BASE, "_data_analysis.md")
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

def parse_xlsx(filepath):
    """
    Parse an .xlsx file using only Python stdlib.
    Returns list of (sheet_name, column_letters, list_of_rows, dimension_ref)
    where each row is (row_number, list_of_values).
    """
    with zipfile.ZipFile(filepath) as z:
        # -- 1. Shared Strings Table -------------------------------------------
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.parse(z.open("xl/sharedStrings.xml")).getroot()
            for si in root.findall(f".//{{{NS}}}si"):
                t = si.find(f".//{{{NS}}}t")
                ss.append(t.text if t is not None else "")

        # -- 2. Workbook -> sheet list ------------------------------------------
        wb_root = ET.parse(z.open("xl/workbook.xml")).getroot()
        sheets_raw = [
            (sh.get("name", ""), sh.get(f"{{{R_NS}}}id", ""))
            for sh in wb_root.findall(f".//{{{NS}}}sheet")
        ]

        # -- 3. Relationships -> sheet filename mapping -------------------------
        rels_root = ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
        rid_map = {
            rel.get("Id"): rel.get("Target")
            for rel in rels_root.findall(f".//{{{P_NS}}}Relationship")
        }

        # -- 4. Parse each sheet -----------------------------------------------
        result = []
        for sname, rid in sheets_raw:
            target = rid_map.get(rid, "")
            spath = f"xl/{target}"
            if spath not in z.namelist():
                print(f"  [WARN] Sheet path not found: {spath}")
                continue

            sroot = ET.parse(z.open(spath)).getroot()
            dim = sroot.find(f".//{{{NS}}}dimension")
            dim_ref = dim.get("ref") if dim is not None else "unknown"

            rows = {}
            for row in sroot.findall(f".//{{{NS}}}row"):
                rn = int(row.get("r", 0))
                cells = {}
                for c in row.findall(f"{{{NS}}}c"):
                    ref = c.get("r", "")
                    m = re.match(r"([A-Z]+)", ref)
                    if not m:
                        continue
                    cl = m.group(1)
                    ve = c.find(f"{{{NS}}}v")
                    val = ve.text if ve is not None else ""
                    if c.get("t") == "s" and val:
                        idx = int(float(val))
                        val = ss[idx] if idx < len(ss) else val
                    cells[cl] = val
                if cells:
                    rows[rn] = cells

            # Sort columns by letter (A < B < ... < Z < AA < AB ...)
            cols = sorted(
                set(c for r in rows.values() for c in r.keys()),
                key=lambda c: sum(
                    (ord(ch) - 64) * (26 ** i) for i, ch in enumerate(reversed(c))
                ),
            )

            ordered = [
                (rn, [rows[rn].get(c, "") for c in cols])
                for rn in sorted(rows.keys())
            ]
            result.append((sname, cols, ordered, dim_ref))
        return result


def escape_md(val):
    """Escape pipe characters and newlines for markdown table cells."""
    return val.replace("|", "\\|").replace("\n", "<br>")


# =========================================================================
# MAIN: parse all three files
# =========================================================================
all_results = []
file_defs = [
    ("01_啤酒配方.xlsx", "BEER RECIPES"),
    ("02_酿造步骤.xlsx", "BREWING STEPS"),
    ("03_原料清单.xlsx", "INGREDIENT LIST"),
]

for fname, label in file_defs:
    filepath = os.path.join(BASE, fname)
    if not os.path.exists(filepath):
        print(f"\n[ERROR] File not found: {filepath}")
        sys.exit(1)

    print(f"\n{'=' * 70}")
    print(f"  FILE: {fname}  ({label})")
    print(f"  SIZE: {os.path.getsize(filepath):,} bytes")
    print(f"{'=' * 70}")

    sheets = parse_xlsx(filepath)
    all_results.append((filepath, sheets))

    for sname, cols, data, dim_ref in sheets:
        print(f"\n  Sheet:  {sname}")
        print(f"  Range:  {dim_ref}")
        print(f"  Cols:   {len(cols)}  ->  {cols}")
        print(f"  Rows:   {len(data)}  (incl. header)")
        if data:
            print(f"  Header: {data[0][1]}")
            for rn, rv in data[1:]:
                print(f"    R{rn}:  {rv}")

# =========================================================================
# BUILD MARKDOWN REPORT
# =========================================================================
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
lines = [
    "# BeerLLM Excel 数据综合分析报告",
    "",
    f"> **生成时间**: {now}  |  **用途**: 微调数据集（Fine-tuning Dataset）设计",
    "",
    "---",
    "",
]

for filepath, sheets in all_results:
    fname = os.path.basename(filepath)
    total_rows_data = sum(max(0, len(data) - 1) for _, _, data, _ in sheets)

    lines.append(f"## {fname}")
    lines.append("")
    lines.append(f"| 属性 | 值 |")
    lines.append(f"|------|-----|")
    lines.append(f"| 完整路径 | `{filepath}` |")
    lines.append(f"| 文件大小 | {os.path.getsize(filepath):,} 字节 |")
    lines.append(f"| 工作表数量 | {len(sheets)} |")
    lines.append(f"| 数据行总数（不含表头） | {total_rows_data} |")
    lines.append("")

    for sname, cols, data, dim_ref in sheets:
        data_count = max(0, len(data) - 1)
        lines.append(f"### 工作表：{sname}")
        lines.append("")
        lines.append(
            f"**范围**: `{dim_ref}`  |  "
            f"**列数**: {len(cols)}  |  "
            f"**总行数（含表头）**: {len(data)}  |  "
            f"**数据行数**: {data_count}"
        )
        lines.append("")

        # -- Column definitions --
        if cols:
            lines.append("#### 列定义")
            lines.append("")
            lines.append("| 列引用 | 列名 |")
            lines.append("|--------|------|")
            for c in cols:
                lines.append(f"| `{c}` | |")
            lines.append("")

        # -- Table data --
        if data:
            header_vals = data[0][1]

            lines.append("#### 表头（Header）")
            lines.append("")
            lines.append(
                "| " + " | ".join(escape_md(h) for h in header_vals) + " |"
            )
            lines.append(
                "|" + "|".join(["---"] * len(header_vals)) + "|"
            )
            lines.append("")

            lines.append(f"#### 完整数据（共 {data_count} 行）")
            lines.append("")
            cols_header = " | ".join(escape_md(h) for h in header_vals)
            lines.append(f"| 行号 | {cols_header} |")
            lines.append(
                "|---|" + "|".join(["---"] * len(header_vals)) + "|"
            )
            for rn, rv in data[1:]:
                escaped_vals = [escape_md(v) for v in rv]
                lines.append(
                    "| " + str(rn) + " | " + " | ".join(escaped_vals) + " |"
                )
            lines.append("")

            # -- Column statistics --
            lines.append("#### 列数据统计")
            lines.append("")
            lines.append(
                "| 列 | 非空值 | 空值 | 唯一值数量 | 示例值（最多5个） |"
            )
            lines.append(
                "|----|--------|------|------------|-------------------|"
            )
            for ci, col in enumerate(cols):
                vals = [rv[ci] for _, rv in data[1:]]
                non_empty = sum(1 for v in vals if v.strip())
                empty = len(vals) - non_empty
                unique_vals = list(
                    dict.fromkeys(v for v in vals if v.strip())
                )
                if unique_vals:
                    sample = ", ".join(unique_vals[:5])
                    if len(unique_vals) > 5:
                        sample += f", ...（共 {len(unique_vals)} 个唯一值）"
                else:
                    sample = "（空）"
                lines.append(
                    f"| `{col}` | {non_empty} | {empty} "
                    f"| {len(unique_vals)} | {sample} |"
                )
            lines.append("")

        lines.append("---")
        lines.append("")

# -- Global summary --
lines.append("## 全局统计汇总")
lines.append("")
total_files = len(all_results)
total_sheets = sum(len(s) for _, s in all_results)
total_data_rows = sum(
    sum(max(0, len(data) - 1) for _, _, data, _ in sheets)
    for _, sheets in all_results
)
total_cols = sum(
    len(cols)
    for _, sheets in all_results
    for _, cols, _, _ in sheets
)
lines.append(f"| 指标 | 数值 |")
lines.append(f"|------|------|")
lines.append(f"| Excel 文件数 | {total_files} |")
lines.append(f"| 工作表总数 | {total_sheets} |")
lines.append(f"| 数据行总数（不含表头） | {total_data_rows} |")
lines.append(f"| 总列数 | {total_cols} |")
lines.append("")
lines.append("---")
lines.append("*本报告由 `parse_excel.py` 自动生成，适用于微调数据集（Fine-tuning Dataset）设计参考。*")
lines.append("")

# -- Write to file --
with open(OUTPUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\n{'=' * 70}")
print(f"  REPORT SAVED: {OUTPUT}")
print(f"  FILE SIZE:    {os.path.getsize(OUTPUT):,} bytes")
print(f"{'=' * 70}")
