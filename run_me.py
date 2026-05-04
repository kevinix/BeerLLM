#!/usr/bin/env python3
import zipfile, xml.etree.ElementTree as ET, os, re, json, sys
from collections import OrderedDict

BASE = "/Users/kevinix/Documents/Code/BeerLLM"
OUTPUT = os.path.join(BASE, "_data_analysis.md")
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
FILES = [("01_啤酒配方.xlsx","啤酒配方"),("02_酿造步骤.xlsx","酿造步骤"),("03_原料清单.xlsx","原料清单")]

def parse_xlsx(filepath):
    with zipfile.ZipFile(filepath) as z:
        ss=[]
        if "xl/sharedStrings.xml" in z.namelist():
            root=ET.parse(z.open("xl/sharedStrings.xml")).getroot()
            for si in root.findall(f".//{{{NS}}}si"):
                t=si.find(f".//{{{NS}}}t"); ss.append(t.text if t is not None else "")
        wb=ET.parse(z.open("xl/workbook.xml")).getroot()
        sheets_raw=[(sh.get("name"),sh.get(f"{{{R_NS}}}id")) for sh in wb.findall(f".//{{{NS}}}sheet")]
        rels=ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
        rid_map={rel.get("Id"):rel.get("Target") for rel in rels.findall(f".//{{{P_NS}}}Relationship")}
        result=[]
        for sname,rid in sheets_raw:
            target=rid_map.get(rid,""); spath=f"xl/{target}"
            if spath not in z.namelist(): continue
            sroot=ET.parse(z.open(spath)).getroot()
            dim=sroot.find(f".//{{{NS}}}dimension")
            dim_ref=dim.get("ref") if dim is not None else "unknown"
            rows={}
            for row in sroot.findall(f".//{{{NS}}}row"):
                rn=int(row.get("r",0)); cells={}
                for c in row.findall(f"{{{NS}}}c"):
                    ref=c.get("r",""); m=re.match(r"([A-Z]+)",ref)
                    if not m: continue
                    cl=m.group(1); ve=c.find(f"{{{NS}}}v"); val=ve.text if ve is not None else ""
                    if c.get("t")=="s" and val:
                        idx=int(float(val)); val=ss[idx] if idx<len(ss) else val
                    cells[cl]=val
                if cells: rows[rn]=cells
            cols=sorted(set(c for r in rows.values() for c in r.keys()),
                key=lambda c: sum((ord(ch)-64)*(26**i) for i,ch in enumerate(reversed(c))))
            ordered=[(rn,[rows[rn].get(c,"") for c in cols]) for rn in sorted(rows.keys())]
            result.append((sname,cols,ordered,dim_ref))
        return result

results=[]
for fname,label in FILES:
    fp=os.path.join(BASE,fname)
    print(f"\n{'='*60}\nFILE: {fname} ({label})\n{'='*60}")
    sheets=parse_xlsx(fp); results.append((fp,sheets))
    for sname,cols,data,dim in sheets:
        print(f"\nSheet: {sname}  Dim: {dim}  Cols: {len(cols)}  Rows: {len(data)}")
        print(f"  Columns: {cols}")
        if data:
            print(f"  Header: {data[0][1]}")
            for rn,rv in data[1:]:
                print(f"  R{rn}: {rv}")

# Write markdown
lines=[]
now=__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")
lines.append("# BeerLLM Excel 数据综合分析报告"); lines.append("")
lines.append(f"> 生成时间：{now}"); lines.append(""); lines.append("---"); lines.append("")

for fp,sheets in results:
    fname=os.path.basename(fp); label=[l for f,l in FILES if f==fname][0]
    total_rows=sum(max(0,len(data)-1) for _,_,data,_ in sheets)
    total_cols=sum(len(cols) for _,cols,_,_ in sheets)
    lines.append(f"## {fname} — {label}"); lines.append("")
    lines.append(f"| 属性 | 值 |"); lines.append("|---|---|")
    lines.append(f"| 路径 | `{fp}` |"); lines.append(f"| 大小 | {os.path.getsize(fp)} 字节 |")
    lines.append(f"| 工作表 | {len(sheets)} |"); lines.append(f"| 数据行 | {total_rows} |"); lines.append("")

    for sname,cols,data,dim in sheets:
        lines.append(f"### {sname}"); lines.append("")
        lines.append(f"| 属性 | 值 |"); lines.append("|---|---|")
        lines.append(f"| 范围 | {dim} |"); lines.append(f"| 列数 | {len(cols)} |")
        lines.append(f"| 数据行（含表头） | {len(data)} |")
        lines.append(f"| 数据行（不含表头） | {max(0,len(data)-1)} |"); lines.append("")

        if cols:
            lines.append("**列定义：**"); lines.append("")
            lines.append("| 列引用 | 列名 |"); lines.append("|--------|------|")
            for c in cols: lines.append(f"| `{c}` | |"); lines.append("")

        if data:
            lines.append("**表头行（第 {} 行）：**".format(data[0][0])); lines.append("")
            header_vals=data[0][1]
            lines.append("| " + " | ".join(cols) + " |")
            lines.append("|" + "|".join(["---"]*len(cols)) + "|")
            lines.append("| " + " | ".join(header_vals) + " |"); lines.append("")

            lines.append(f"**数据行（共 {max(0,len(data)-1)} 行）：**"); lines.append("")
            lines.append("| 行号 | " + " | ".join(cols) + " |")
            lines.append("|---|" + "|".join(["---"]*len(cols)) + "|")
            for rn,rv in data[1:]:
                lines.append("| " + str(rn) + " | " + " | ".join(rv) + " |")
            lines.append("")

            lines.append("**列数据分析：**"); lines.append("")
            lines.append("| 列 | 非空值 | 唯一值 | 示例值 |"); lines.append("|---|------|------|-------|")
            for ci,col in enumerate(cols):
                vals=[rv[ci] for _,rv in data[1:] if rv[ci]]
                unique_vals=list(dict.fromkeys(vals))
                non_empty=sum(1 for v in vals if v)
                sample=", ".join(unique_vals[:5])
                if len(unique_vals)>5: sample+=f", ... (共{len(unique_vals)}个唯一值)"
                lines.append(f"| `{col}` | {non_empty} | {len(unique_vals)} | {sample} |")
            lines.append("")
        lines.append("---"); lines.append("")

lines.append("## 全局统计"); lines.append("")
gt_rows=sum(sum(max(0,len(data)-1) for _,_,data,_ in sheets) for _,sheets in results)
gt_cols=sum(len(cols) for _,sheets in results for _,cols,_,_ in sheets)
lines.append(f"- **总文件数**：{len(results)}")
lines.append(f"- **总工作表数**：{sum(len(s) for _,s in results)}")
lines.append(f"- **总数据行（不含表头）**：{gt_rows}")
lines.append(f"- **总列数**：{gt_cols}")
lines.append(""); lines.append("---"); lines.append("*报告完毕*")

with open(OUTPUT,"w",encoding="utf-8") as f:
    f.write("\n".join(lines)+"\n")
print(f"\nReport saved: {OUTPUT}")
sys.stdout.flush()
