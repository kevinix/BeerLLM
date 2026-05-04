#!/usr/bin/env python3
"""
data_cleaner.py —— BeerLLM 数据清洗脚本
==========================================
功能：
  1. 加载三套 Excel 原始数据（配方、步骤、原料）
  2. 数据标准化与清洗（数值格式化、去重、异常值过滤）
  3. 三表关联验证（配方ID一致性检查）
  4. 输出清洗后的 CSV 文件到 data/processed/

使用方法：
  python3 data_cleaner.py

依赖：
  pip install --break-system-packages openpyxl pandas
"""

import os
import re
import pandas as pd
from typing import Tuple, Optional, Set, Dict, List

# ===== 配置常量 =====

# 数据源路径
RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)))
RECIPE_FILE = os.path.join(RAW_DIR, "01_啤酒配方.xlsx")
STEPS_FILE = os.path.join(RAW_DIR, "02_酿造步骤.xlsx")
INGREDIENTS_FILE = os.path.join(RAW_DIR, "03_原料清单.xlsx")

# 输出路径
PROCESSED_DIR = os.path.join(RAW_DIR, "data", "processed")

# 必需的配方字段 —— 缺少这些字段的配方将被标记为不完整
REQUIRED_RECIPE_FIELDS = [
    "配方ID", "配方名称", "啤酒风格", "批次容量(L)",
    "初始比重(OG)", "最终比重(FG)", "酒精度(ABV%)"
]

# 可接受的酿造方法值（标准化映射）
BREWING_METHOD_MAP = {
    "All Grain": "All Grain",
    "all grain": "All Grain",
    "all-grain": "All Grain",
    "BIAB": "BIAB",
    "biab": "BIAB",
    "Partial Mash": "Partial Mash",
    "partial mash": "Partial Mash",
    "Extract": "Extract",
    "extract": "Extract",
}

# 配方参数合理范围（用于过滤异常值）
PARAM_RANGES = {
    "批次容量(L)": (1, 10000),       # 1L ~ 10000L（家酿到商酿）
    "初始比重(OG)": (1.020, 1.150),   # 合理比重范围
    "最终比重(FG)": (0.998, 1.050),    # 合理终点比重
    "酒精度(ABV%)": (0.1, 20.0),       # 合理酒精度
    "苦度(IBU)": (0, 200),             # 合理IBU范围
    "色度(SRM)": (0.5, 60),            # 合理色度
    "煮沸时间(分钟)": (15, 300),        # 合理煮沸时间
    "酿造效率(%)": (30, 100),          # 合理效率范围
    "主发酵温度": (5, 40),             # 合理发酵温度(°C)
}


def ensure_output_dirs() -> None:
    """确保输出目录存在"""
    os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_excel_efficiently(filepath: str, sheet_name: str = None) -> pd.DataFrame:
    """
    高效加载大型 Excel 文件。
    使用 openpyxl 直接读取，避免 pandas 默认引擎的内存问题。

    参数:
        filepath: Excel 文件路径
        sheet_name: 目标工作表名称（None 则读取第一个）

    返回:
        pandas DataFrame
    """
    print(f"  [加载] {os.path.basename(filepath)} ...")

    # 尝试用 openpyxl 引擎读取（对中文文件名兼容性好）
    try:
        if sheet_name:
            df = pd.read_excel(filepath, sheet_name=sheet_name, engine="openpyxl")
        else:
            df = pd.read_excel(filepath, engine="openpyxl")
    except Exception:
        # 回退到默认引擎
        df = pd.read_excel(filepath, sheet_name=sheet_name)

    print(f"         行数: {len(df):,}  列数: {len(df.columns)}")
    return df


def clean_recipe_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    清洗配方数据表。

    处理内容：
      - 列名标准化（去空格）
      - 过滤占位名称（如 "Keine"）
      - 数值列类型转换
      - 参数范围校验
      - 酿造方法标准化
      - 缺失值标记

    参数:
        df: 原始配方 DataFrame（18列）

    返回:
        清洗后的配方 DataFrame
    """
    print("\n=== 清洗配方数据 ===")

    # 列名去空格和多余空白
    df.columns = [c.strip() for c in df.columns]

    # 过滤配方名称为占位符的记录（"Keine" 是德语 "无"，表示无名称）
    placeholder_count = df[df["配方名称"].astype(str).str.strip().str.lower() == "keine"].shape[0]
    if placeholder_count > 0:
        print(f"  - 移除 '{'Keine'}' 占位配方: {placeholder_count} 条")
        df = df[df["配方名称"].astype(str).str.strip().str.lower() != "keine"]

    # 统一配方ID为字符串
    df["配方ID"] = df["配方ID"].astype(str).str.strip()

    # 去重（按配方ID）
    dup_count = df.duplicated(subset=["配方ID"]).sum()
    if dup_count > 0:
        print(f"  - 移除重复配方ID: {dup_count} 条")
        df = df.drop_duplicates(subset=["配方ID"], keep="first")

    # 清洗啤酒风格：去空格、标准化空值
    df["啤酒风格"] = df["啤酒风格"].astype(str).str.strip()
    df.loc[df["啤酒风格"].isin(["", "nan", "None", "Keine"]), "啤酒风格"] = ""

    # 清洗酿造方法：标准化
    df["酿造方法"] = df["酿造方法"].astype(str).str.strip()
    df["酿造方法"] = df["酿造方法"].map(
        lambda x: BREWING_METHOD_MAP.get(x.strip(), x) if x and x != "nan" else ""
    )

    # 数值列清洗与校验
    numeric_cols = list(PARAM_RANGES.keys())
    total_outliers = 0

    for col in numeric_cols:
        if col not in df.columns:
            continue

        # 转为数值
        df[col] = pd.to_numeric(df[col], errors="coerce")

        # 过滤超出合理范围的值
        if col in PARAM_RANGES:
            lo, hi = PARAM_RANGES[col]
            mask_outlier = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            outlier_count = mask_outlier.sum()
            if outlier_count > 0:
                print(f"  - {col}: 标记 {outlier_count} 个异常值（范围 {lo}-{hi}）")
                df.loc[mask_outlier, col] = pd.NA
                total_outliers += outlier_count

    # 计算字段完整度（非空关键字段数 / 总关键字段数）
    existing_required = [c for c in REQUIRED_RECIPE_FIELDS if c in df.columns]
    df["_完整度"] = df[existing_required].notna().sum(axis=1)
    df["_完整度_pct"] = df["_完整度"] / len(existing_required)

    # 统计
    complete_count = (df["_完整度_pct"] >= 0.7).sum()
    print(f"  - 配方总数: {len(df):,}")
    print(f"  - 完整度 >= 70%: {complete_count:,} ({complete_count/len(df)*100:.1f}%)")
    print(f"  - 啤酒风格数: {df[df['啤酒风格'] != '']['啤酒风格'].nunique()}")
    print(f"  - 酿造方法分布: {dict(df[df['酿造方法'] != '']['酿造方法'].value_counts())}")

    return df


def clean_steps_data(df: pd.DataFrame, valid_recipe_ids: Set[str]) -> pd.DataFrame:
    """
    清洗酿造步骤数据表。

    处理内容：
      - 步骤序号标准化
      - 过滤孤儿步骤（配方ID在配方表中不存在的）
      - 去重
      - 步骤名称标准化

    参数:
        df: 原始步骤 DataFrame
        valid_recipe_ids: 有效配方ID集合（用于关联验证）

    返回:
        清洗后的步骤 DataFrame
    """
    print("\n=== 清洗酿造步骤数据 ===")

    df.columns = [c.strip() for c in df.columns]
    df["配方ID"] = df["配方ID"].astype(str).str.strip()

    # 过滤无主步骤
    orphan_count = (~df["配方ID"].isin(valid_recipe_ids)).sum()
    if orphan_count > 0:
        print(f"  - 移除孤儿步骤（配方ID不存在）: {orphan_count:,} 条")
        df = df[df["配方ID"].isin(valid_recipe_ids)]

    # 步骤序号转数字
    df["步骤序号"] = pd.to_numeric(df["步骤序号"], errors="coerce")

    # 清理步骤名称
    df["步骤名称"] = df["步骤名称"].astype(str).str.strip()

    # 清理步骤描述
    df["步骤描述"] = df["步骤描述"].astype(str).str.strip()

    # 步骤名称标准化映射（统一常见别名）
    step_name_map = {
        "mash": "糖化",
        "Mash": "糖化",
        "boil": "煮沸",
        "Boil": "煮沸",
        "fermentation": "主发酵",
        "Fermentation": "主发酵",
        "dry hop": "干投",
        "Dry Hop": "干投",
        "bottling": "装瓶",
        "Bottling": "装瓶",
    }
    df["步骤名称"] = df["步骤名称"].replace(step_name_map)

    # 每个配方内按步骤序号排序
    df = df.sort_values(["配方ID", "步骤序号"]).reset_index(drop=True)

    print(f"  - 步骤总数: {len(df):,}")
    print(f"  - 覆盖配方数: {df['配方ID'].nunique():,}")
    print(f"  - 常见步骤: {dict(df['步骤名称'].value_counts().head(10))}")

    return df


def clean_ingredients_data(df: pd.DataFrame, valid_recipe_ids: Set[str]) -> pd.DataFrame:
    """
    清洗原料清单数据表。

    处理内容：
      - 过滤孤儿原料记录
      - 原料类型标准化
      - 用量数值化（分离数字和单位）
      - 原料名称标准化
      - 添加时间标准化

    参数:
        df: 原始原料 DataFrame
        valid_recipe_ids: 有效配方ID集合

    返回:
        清洗后的原料 DataFrame
    """
    print("\n=== 清洗原料清单数据 ===")

    df.columns = [c.strip() for c in df.columns]
    df["配方ID"] = df["配方ID"].astype(str).str.strip()

    # 过滤孤儿记录
    orphan_count = (~df["配方ID"].isin(valid_recipe_ids)).sum()
    if orphan_count > 0:
        print(f"  - 移除孤儿原料（配方ID不存在）: {orphan_count:,} 条")
        df = df[df["配方ID"].isin(valid_recipe_ids)]

    # 原料类型标准化
    ingredient_type_map = {
        "发酵物": "发酵物",
        "fermentable": "发酵物",
        "Fermentable": "发酵物",
        "Grain": "发酵物",
        "grain": "发酵物",
        "啤酒花": "啤酒花",
        "hops": "啤酒花",
        "Hops": "啤酒花",
        "hop": "啤酒花",
        "酵母": "酵母",
        "yeast": "酵母",
        "Yeast": "酵母",
        "其他": "其他",
        "other": "其他",
        "Other": "其他",
    }
    df["原料类型"] = df["原料类型"].astype(str).str.strip()
    df["原料类型"] = df["原料类型"].map(
        lambda x: ingredient_type_map.get(x, x) if x else ""
    )

    # 原料名称标准化
    df["原料名称"] = df["原料名称"].astype(str).str.strip()

    # 添加时间标准化
    df["添加时间"] = df["添加时间"].astype(str).str.strip()
    df.loc[df["添加时间"].isin(["", "nan", "None", "-"]), "添加时间"] = ""

    # 用量数值化：尝试从 "25g" 或 "85%" 中提取数值
    def parse_amount(val: str) -> Tuple[Optional[float], str]:
        """解析用量字符串，返回 (数值, 提取的原始单位)"""
        if pd.isna(val) or str(val).strip() in ("", "-", "nan"):
            return None, ""
        s = str(val).strip()
        # 百分比形式
        if s.endswith("%"):
            try:
                return float(s[:-1]), "%"
            except ValueError:
                return None, s
        # 数字+单位形式
        match = re.match(r"([\d.]+)\s*(\w*)", s)
        if match:
            try:
                return float(match.group(1)), match.group(2) or ""
            except ValueError:
                return None, s
        return None, s

    parsed = df["用量"].apply(parse_amount)
    df["用量_数值"] = parsed.apply(lambda x: x[0])
    df["用量_原始单位"] = parsed.apply(lambda x: x[1])

    # 统计
    type_dist = df["原料类型"].value_counts()
    print(f"  - 原料总数: {len(df):,}")
    print(f"  - 覆盖配方数: {df['配方ID'].nunique():,}")
    print(f"  - 原料类型分布: {dict(type_dist)}")
    print(f"  - 唯一原料名称数: {df['原料名称'].nunique():,}")

    # Top 10 最常见原料
    top_ingredients = df.groupby(["原料类型", "原料名称"]).size().sort_values(ascending=False).head(10)
    print(f"  - Top10 原料:")
    for (itype, iname), count in top_ingredients.items():
        print(f"      {itype}/{iname}: {count:,}")

    return df


def filter_high_quality_recipes(
    recipes: pd.DataFrame,
    steps: pd.DataFrame,
    ingredients: pd.DataFrame,
    min_completeness: float = 0.6,
) -> pd.DataFrame:
    """
    筛选高质量配方 —— 配方完整度高 + 有步骤 + 有原料。

    参数:
        recipes: 清洗后的配方表
        steps: 清洗后的步骤表
        ingredients: 清洗后的原料表
        min_completeness: 最低字段完整度阈值（0-1）

    返回:
        筛选后的高质量配方 DataFrame（新增 _has_steps, _has_ingredients, _quality_score 列）
    """
    print("\n=== 筛选高质量配方 ===")

    # 是否有步骤
    recipe_ids_with_steps = set(steps["配方ID"].unique())
    recipes["_has_steps"] = recipes["配方ID"].isin(recipe_ids_with_steps)

    # 是否有原料
    recipe_ids_with_ingredients = set(ingredients["配方ID"].unique())
    recipes["_has_ingredients"] = recipes["配方ID"].isin(recipe_ids_with_ingredients)

    # 综合质量评分
    recipes["_quality_score"] = (
        recipes["_完整度_pct"] * 0.4
        + recipes["_has_steps"].astype(float) * 0.3
        + recipes["_has_ingredients"].astype(float) * 0.3
    )

    # 应用筛选
    mask = (
        (recipes["_完整度_pct"] >= min_completeness)
        & recipes["_has_steps"]
        & recipes["_has_ingredients"]
    )
    high_quality = recipes[mask].copy()
    low_quality = recipes[~mask]

    print(f"  - 高质量配方: {len(high_quality):,} ({len(high_quality)/len(recipes)*100:.1f}%)")
    print(f"  - 低质量/不完整配方: {len(low_quality):,}")
    print(f"  - 无步骤配方: {(~recipes['_has_steps']).sum():,}")
    print(f"  - 无原料配方: {(~recipes['_has_ingredients']).sum():,}")

    return high_quality


def export_clean_data(
    recipes: pd.DataFrame,
    steps: pd.DataFrame,
    ingredients: pd.DataFrame,
    quality_recipes: pd.DataFrame,
) -> None:
    """
    导出清洗后的数据为 CSV 文件。

    参数:
        recipes: 全部配方（含标注）
        steps: 清洗后的步骤
        ingredients: 清洗后的原料
        quality_recipes: 高质量配方子集
    """
    print("\n=== 导出清洗数据 ===")

    files_to_export = {
        "recipes_all.csv": recipes,
        "recipes_high_quality.csv": quality_recipes,
        "steps_clean.csv": steps,
        "ingredients_clean.csv": ingredients,
    }

    for filename, df in files_to_export.items():
        filepath = os.path.join(PROCESSED_DIR, filename)
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        file_size = os.path.getsize(filepath)
        print(f"  ✓ {filename} — {len(df):,} 行, {file_size/1024/1024:.1f} MB")

    # 输出统计摘要
    summary = {
        "原始配方总数": len(recipes),
        "高质量配方数": len(quality_recipes),
        "步骤总行数": len(steps),
        "原料总行数": len(ingredients),
        "啤酒风格数": quality_recipes[quality_recipes["啤酒风格"] != ""]["啤酒风格"].nunique(),
        "酿造方法数": quality_recipes[quality_recipes["酿造方法"] != ""]["酿造方法"].nunique(),
    }
    print(f"\n=== 清洗摘要 ===")
    for k, v in summary.items():
        print(f"  {k}: {v:,}")

    # 保存摘要
    summary_path = os.path.join(PROCESSED_DIR, "clean_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
    print(f"\n  摘要已保存至: {summary_path}")


def main() -> None:
    """
    主流程：按顺序执行所有清洗步骤。
    """
    print("=" * 60)
    print("  BeerLLM 数据清洗")
    print("=" * 60)

    ensure_output_dirs()

    # ---- 第一步：加载数据 ----
    print("\n【第1步】加载原始数据")
    recipes_raw = load_excel_efficiently(RECIPE_FILE, sheet_name="完整配方参数")
    steps_raw = load_excel_efficiently(STEPS_FILE, sheet_name="酿造步骤")
    ingredients_raw = load_excel_efficiently(INGREDIENTS_FILE, sheet_name="原料清单")

    # ---- 第二步：清洗配方 ----
    print("\n【第2步】清洗配方数据")
    recipes_clean = clean_recipe_data(recipes_raw)

    # ---- 第三步：获取有效配方ID集合 ----
    valid_recipe_ids: Set[str] = set(recipes_clean["配方ID"].unique())
    print(f"\n  有效配方ID数: {len(valid_recipe_ids):,}")

    # ---- 第四步：清洗步骤 ----
    print("\n【第3步】清洗酿造步骤数据")
    steps_clean = clean_steps_data(steps_raw, valid_recipe_ids)

    # ---- 第五步：清洗原料 ----
    print("\n【第4步】清洗原料清单数据")
    ingredients_clean = clean_ingredients_data(ingredients_raw, valid_recipe_ids)

    # ---- 第六步：筛选高质量配方 ----
    print("\n【第5步】筛选高质量配方")
    high_quality = filter_high_quality_recipes(
        recipes_clean, steps_clean, ingredients_clean, min_completeness=0.6
    )

    # ---- 第七步：导出 ----
    print("\n【第6步】导出清洗后数据")
    export_clean_data(recipes_clean, steps_clean, ingredients_clean, high_quality)

    print("\n" + "=" * 60)
    print("  清洗完成！进入下一步: python3 data_builder.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
