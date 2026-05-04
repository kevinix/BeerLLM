#!/usr/bin/env python3
"""
data_builder.py —— BeerLLM 训练数据生成器
============================================
功能：
  1. 加载清洗后的配方、步骤、原料数据
  2. 按啤酒风格聚合统计
  3. 基于7类任务模板，批量生成指令微调训练样本
  4. 输出 Alpaca/ShareGPT 格式的 JSON 训练数据

使用方法：
  python3 data_builder.py

依赖：
  pip install --break-system-packages pandas
"""

import os
import json
import random
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict


# ===== 配置常量 =====

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
TRAINING_DIR = os.path.join(BASE_DIR, "data", "training")

# 随机种子（保证可复现）
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# 训练/验证/测试 分割比例
SPLIT_RATIOS = {"train": 0.85, "val": 0.10, "test": 0.05}

# 系统提示词（注入领域角色）
SYSTEM_PROMPT = (
    "你是一个专业的啤酒酿造助手 BeerLLM，精通啤酒配方设计、酿造工艺流程、"
    "原料特性分析和风味科学。你的回答基于真实的酿造数据和科学研究（包括 "
    "Nature Communications 2024 年发表的啤酒风味预测研究），"
    "力求专业、准确、实用。"
)

# 蒸馏温度说明（用于酿造工艺问答增强）
MASH_TEMP_KNOWLEDGE = {
    "低温糖化(62-65°C)": "有利于β-淀粉酶活性，产生更多可发酵糖（麦芽糖），"
                        "发酵后酒体更干、酒精更高。适合清淡型拉格、美式淡色艾尔。",
    "中温糖化(65-68°C)": "α-淀粉酶和β-淀粉酶均衡作用，产生适中比例的可发酵糖和糊精，"
                        "酒体平衡。适合大多数艾尔风格。",
    "高温糖化(68-72°C)": "α-淀粉酶主导，产生较多不可发酵糊精，"
                        "酒体饱满、口感偏甜。适合世涛、波特、甜型啤酒。",
}

# 啤酒花添加时间对风味的影响（用于酿造工艺问答）
HOP_TIMING_KNOWLEDGE = {
    "煮沸60分钟": "苦味萃取为主，α酸异构化充分，贡献IBU主体。几乎无香气贡献。",
    "煮沸30分钟": "苦味+少量风味，平衡型添加。",
    "煮沸15分钟": "风味主导，保留部分精油，贡献酒花特征风味。",
    "煮沸5分钟/熄火": "香气为主，最大限度保留挥发性芳香物质。",
    "干投": "纯粹香气贡献，不增加苦度。在发酵期间或结束后添加，提供新鲜酒花香。",
}


def ensure_output_dirs() -> None:
    """确保输出目录存在"""
    os.makedirs(TRAINING_DIR, exist_ok=True)


# ==============================================================
# 数据加载与预处理
# ==============================================================

def load_clean_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    加载清洗后的数据。

    返回:
        (all_recipes, quality_recipes, steps, ingredients) 四个 DataFrame
    """
    print("加载清洗数据...")
    all_recipes = pd.read_csv(os.path.join(PROCESSED_DIR, "recipes_all.csv"), dtype={"配方ID": str})
    quality = pd.read_csv(os.path.join(PROCESSED_DIR, "recipes_high_quality.csv"), dtype={"配方ID": str})
    steps = pd.read_csv(os.path.join(PROCESSED_DIR, "steps_clean.csv"), dtype={"配方ID": str})
    ingredients = pd.read_csv(os.path.join(PROCESSED_DIR, "ingredients_clean.csv"), dtype={"配方ID": str})

    print(f"  全部配方: {len(all_recipes):,}  高质量: {len(quality):,}")
    print(f"  步骤: {len(steps):,}  原料: {len(ingredients):,}")
    return all_recipes, quality, steps, ingredients


def filter_quality_data(
    recipes: pd.DataFrame, steps: pd.DataFrame, ingredients: pd.DataFrame,
    max_recipes: int = 10000,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    从高质量配方中采样指定数量，并筛选关联的步骤和原料。

    参数:
        recipes: 高质量配方表
        steps: 全部步骤表
        ingredients: 全部原料表
        max_recipes: 最多使用的配方数

    返回:
        (sampled_recipes, filtered_steps, filtered_ingredients)
    """
    # 按质量评分降序排列，优先选择最好的配方
    if "_quality_score" in recipes.columns:
        recipes = recipes.sort_values("_quality_score", ascending=False)

    # 确保风格多样性：每个风格至少选一批
    recipes["啤酒风格"] = recipes["啤酒风格"].fillna("").astype(str)
    recipes_with_style = recipes[recipes["啤酒风格"] != ""]
    recipes_no_style = recipes[recipes["啤酒风格"] == ""]

    # 各风格采样
    sampled = []
    styles = recipes_with_style["啤酒风格"].unique()
    per_style = min(max_recipes // max(len(styles), 1), 200)

    for style in styles:
        style_recipes = recipes_with_style[recipes_with_style["啤酒风格"] == style]
        n = min(per_style, len(style_recipes))
        sampled.append(style_recipes.head(n))

    # 加上无风格标签的（如果还没满）
    remaining = max_recipes - sum(len(s) for s in sampled)
    if remaining > 0 and len(recipes_no_style) > 0:
        sampled.append(recipes_no_style.head(remaining))

    sampled_recipes = pd.concat(sampled, ignore_index=True).drop_duplicates(subset=["配方ID"])
    sampled_ids = set(sampled_recipes["配方ID"])

    filtered_steps = steps[steps["配方ID"].isin(sampled_ids)]
    filtered_ingredients = ingredients[ingredients["配方ID"].isin(sampled_ids)]

    print(f"\n数据采样:")
    print(f"  配方: {len(sampled_recipes):,}  (覆盖 {sampled_recipes['啤酒风格'].nunique()} 种风格)")
    print(f"  步骤: {len(filtered_steps):,}  原料: {len(filtered_ingredients):,}")

    return sampled_recipes, filtered_steps, filtered_ingredients


# ==============================================================
# 配方数据提取辅助函数
# ==============================================================

def get_recipe_dict(row: pd.Series) -> Dict[str, Any]:
    """将配方行转为字典，方便模板填充"""
    d = row.to_dict()
    # 数值格式化
    for col in ["初始比重(OG)", "最终比重(FG)", "酒精度(ABV%)", "苦度(IBU)", "色度(SRM)", "批次容量(L)"]:
        if col in d and pd.notna(d[col]):
            try:
                d[col] = round(float(d[col]), 3)
            except (ValueError, TypeError):
                pass
    return d


def get_recipe_ingredients(
    recipe_id: str, ingredients: pd.DataFrame
) -> Dict[str, List[Dict]]:
    """获取某配方的原料，按类型分组"""
    rec_ing = ingredients[ingredients["配方ID"] == recipe_id]
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for _, row in rec_ing.iterrows():
        groups[row.get("原料类型", "其他")].append({
            "名称": str(row.get("原料名称", "")),
            "用量": str(row.get("用量", "")),
            "添加时间": str(row.get("添加时间", "")),
        })
    return dict(groups)


def get_recipe_steps(recipe_id: str, steps: pd.DataFrame) -> List[Dict]:
    """获取某配方的步骤，按序号排序"""
    rec_steps = steps[steps["配方ID"] == recipe_id].sort_values("步骤序号")
    return [
        {
            "序号": int(row["步骤序号"]) if pd.notna(row.get("步骤序号")) else i + 1,
            "名称": str(row.get("步骤名称", "")),
            "描述": str(row.get("步骤描述", "")),
        }
        for i, (_, row) in enumerate(rec_steps.iterrows())
    ]


# ==============================================================
# 风格级统计
# ==============================================================

def compute_style_stats(recipes: pd.DataFrame, ingredients: pd.DataFrame) -> Dict[str, Dict]:
    """
    按啤酒风格聚合统计信息。

    返回: {style_name: {avg_og, avg_fg, avg_abv, avg_ibu, avg_srm, count, top_malts, top_hops, top_yeast}}
    """
    print("\n计算风格统计...")

    # 过滤有风格标签的配方
    styled = recipes[recipes["啤酒风格"] != ""].copy()

    stats = {}
    numeric_fields = {
        "初始比重(OG)": "avg_og",
        "最终比重(FG)": "avg_fg",
        "酒精度(ABV%)": "avg_abv",
        "苦度(IBU)": "avg_ibu",
        "色度(SRM)": "avg_srm",
        "批次容量(L)": "avg_batch_size",
    }

    for style, group in styled.groupby("啤酒风格"):
        s: Dict[str, Any] = {"count": len(group)}

        for col, key in numeric_fields.items():
            if col in group.columns:
                series = pd.to_numeric(group[col], errors="coerce").dropna()
                if len(series) > 0:
                    s[key] = round(series.median(), 3)
                else:
                    s[key] = None

        # 该风格的常见原料 Top5
        style_ids = set(group["配方ID"])
        style_ing = ingredients[ingredients["配方ID"].isin(style_ids)]

        for itype in ["发酵物", "啤酒花", "酵母"]:
            subset = style_ing[style_ing["原料类型"] == itype]
            if len(subset) > 0:
                top = subset["原料名称"].value_counts().head(5).index.tolist()
                s[f"top_{'malts' if itype == '发酵物' else 'hops' if itype == '啤酒花' else 'yeast'}"] = top

        stats[style] = s

    print(f"  统计了 {len(stats)} 种啤酒风格")
    return stats


# ==============================================================
# 训练样本生成器 —— 7类任务
# ==============================================================

class TrainingDataGenerator:
    """
    训练数据生成器。
    从配方数据库中按多类任务模板生成指令微调样本。
    """

    def __init__(
        self,
        recipes: pd.DataFrame,
        steps: pd.DataFrame,
        ingredients: pd.DataFrame,
        style_stats: Dict[str, Dict],
        full_ingredients: pd.DataFrame = None,  # v2: 全量原料数据，用于全局统计
    ):
        self.recipes = recipes
        self.steps = steps
        self.ingredients = ingredients          # 采样配方关联的原料（用于配方级生成）
        self.full_ingredients = full_ingredients if full_ingredients is not None else ingredients
        self.style_stats = style_stats
        self.samples: List[Dict] = []

        # 构建配方ID -> 配方行的快速索引
        self.recipe_map: Dict[str, pd.Series] = {}
        for _, row in recipes.iterrows():
            self.recipe_map[str(row["配方ID"])] = row

        # 风格名称列表
        self.style_names = sorted(style_stats.keys())

    # ---- 任务1：配方完整性查询 (25%) ----

    def generate_full_recipe_queries(self, n: int = 8000) -> None:
        """
        基于配方数据生成完整的配方信息查询样本。

        策略：从配方库中随机采样 n 个配方，为每个配方生成 1 条完整配方查询样本。
        """
        print(f"\n[任务1] 生成配方完整性查询样本 (目标 {n} 条)...")

        # 采样配方
        sample_recipes = self.recipes.sample(
            n=min(n, len(self.recipes)), random_state=RANDOM_SEED
        )

        # 多种提问模板
        question_templates = [
            "请给我「{name}」({style})的完整配方信息。",
            "介绍一下{name}这款{style}的配方。",
            "{name}的配方是什么？包含哪些原料和步骤？",
            "我想了解{name}（{style}）的详细配方和酿造流程。",
            "列出{name}的所有配方参数和酿造步骤。",
        ]

        generated = 0
        for _, row in sample_recipes.iterrows():
            rid = str(row["配方ID"])
            rec = get_recipe_dict(row)

            # 跳过关键信息缺失的
            if not rec.get("配方名称") or rec["配方名称"] == "nan":
                continue
            if pd.isna(rec.get("啤酒风格")) or rec["啤酒风格"] == "":
                continue

            # 获取原料和步骤
            ing_groups = get_recipe_ingredients(rid, self.ingredients)
            step_list = get_recipe_steps(rid, self.steps)

            # 跳过原料或步骤为空的
            if not ing_groups or not step_list:
                continue

            # 构建回答
            answer = self._build_full_recipe_answer(rec, ing_groups, step_list)

            # 随机选择提问方式
            question = random.choice(question_templates).format(
                name=rec["配方名称"], style=rec.get("啤酒风格", "啤酒")
            )

            self.samples.append({
                "instruction": question,
                "input": "",
                "output": answer,
                "system": SYSTEM_PROMPT,
            })
            generated += 1

        print(f"  生成 {generated} 条")

    def _build_full_recipe_answer(
        self, rec: Dict, ing_groups: Dict[str, List[Dict]], step_list: List[Dict]
    ) -> str:
        """构建完整配方回答文本"""

        # 基本信息
        parts = [f"## {rec.get('配方名称', '配方')}\n"]
        parts.append(f"**风格：** {rec.get('啤酒风格', '未知')}")
        parts.append(f"**酿造方法：** {rec.get('酿造方法', '未指定')}")

        # 参数
        params = []
        if rec.get("批次容量(L)") and pd.notna(rec.get("批次容量(L)")):
            params.append(f"批次容量：{rec['批次容量(L)']}L")
        if rec.get("初始比重(OG)") and pd.notna(rec.get("初始比重(OG)")):
            params.append(f"初始比重(OG)：{rec['初始比重(OG)']}")
        if rec.get("最终比重(FG)") and pd.notna(rec.get("最终比重(FG)")):
            params.append(f"最终比重(FG)：{rec['最终比重(FG)']}")
        if rec.get("酒精度(ABV%)") and pd.notna(rec.get("酒精度(ABV%)")):
            params.append(f"酒精度(ABV)：{rec['酒精度(ABV%)']}%")
        if rec.get("苦度(IBU)") and pd.notna(rec.get("苦度(IBU)")):
            params.append(f"苦度(IBU)：{rec['苦度(IBU)']}")
        if rec.get("色度(SRM)") and pd.notna(rec.get("色度(SRM)")):
            params.append(f"色度(SRM)：{rec['色度(SRM)']}")
        if params:
            parts.append("**技术参数：** " + " | ".join(params))

        if rec.get("主发酵温度") and pd.notna(rec.get("主发酵温度")):
            parts.append(f"**主发酵温度：** {rec['主发酵温度']}°C")

        # 原料
        if ing_groups:
            parts.append("\n### 原料配方\n")
            for itype, items in ing_groups.items():
                if items:
                    item_strs = []
                    for item in items:
                        name = item["名称"]
                        amount = item.get("用量", "")
                        timing = item.get("添加时间", "")
                        detail = name
                        if amount and amount != "-":
                            detail += f" ({amount})"
                        if timing and timing != "-":
                            detail += f" — {timing}"
                        item_strs.append(detail)
                    parts.append(f"**{itype}：** " + "、".join(item_strs))

        # 步骤
        if step_list:
            parts.append("\n### 酿造步骤\n")
            for s in step_list:
                name = s["名称"]
                desc = s.get("描述", "")
                if desc and desc != "nan":
                    parts.append(f"{s['序号']}. **{name}** — {desc}")
                else:
                    parts.append(f"{s['序号']}. **{name}**")

        return "\n".join(parts)

    # ---- 任务2：配方参数问答 (20%) ----

    def generate_parameter_qa(self, n: int = 2500) -> None:
        """
        v2 修复：生成参数问答样本，分为配方级和风格级两类。
        配方级：引用数据库特定配方，标注来源避免模型作权威解读。
        风格级：给出统计范围而非精确中位数，防止数字幻觉。
        """
        print(f"\n[任务2] 生成参数问答样本 (目标 {n} 条)...")

        sample_recipes = self.recipes.sample(
            n=min(n, len(self.recipes)), random_state=RANDOM_SEED + 1
        )

        # 配方级参数模板 — 明确标注来自数据库中的特定配方
        recipe_param_templates = [
            {
                "field": "酒精度(ABV%)",
                "questions": [
                    "数据库里{name}这款{style}配方的酒精度(ABV)是多少？",
                    "查一下{name}这个配方的ABV。",
                ],
                "fmt": "在配方数据库中，{name}（{style}）的酒精度约为 {val}% ABV。注意这是该特定配方的数据，其他同风格配方可能不同。",
                "fallback": "该配方暂未收录酒精度数据。",
            },
            {
                "field": "苦度(IBU)",
                "questions": [
                    "数据库里{name}这款{style}配方的IBU苦度是多少？",
                    "查一下{name}这个配方的IBU。",
                ],
                "fmt": "在配方数据库中，{name}（{style}）的苦度约为 {val} IBU。注意这是该特定配方的数据，其他同风格配方可能不同。",
                "fallback": "该配方暂未收录IBU数据。",
            },
            {
                "field": "初始比重(OG)",
                "questions": [
                    "数据库里{name}这款{style}配方的初始比重(OG)是多少？",
                    "查一下{name}这个配方的OG。",
                ],
                "fmt": "在配方数据库中，{name}（{style}）的初始比重约为 {val}。注意这是该特定配方的数据，其他同风格配方可能不同。",
                "fallback": "该配方暂未收录初始比重数据。",
            },
            {
                "field": "色度(SRM)",
                "questions": [
                    "数据库里{name}这款{style}配方的色度(SRM)是多少？",
                    "查一下{name}这个配方的颜色。",
                ],
                "fmt": "在配方数据库中，{name}（{style}）的色度约为 {val} SRM。注意这是该特定配方的数据，其他同风格配方可能不同。",
                "fallback": "该配方暂未收录色度数据。",
            },
            {
                "field": "初始比重(OG)",
                "alt_field": "最终比重(FG)",
                "questions": [
                    "数据库里{name}的初始比重和最终比重是多少？",
                    "查一下{name}的OG和FG。",
                ],
                "fmt": "在配方数据库中，{name}（{style}）的初始比重约为 {val}，最终比重约为 {val2}。注意这是该特定配方的数据。",
                "fallback": "该配方暂未收录相关数据。",
            },
        ]

        generated = 0
        half_n = n // 2

        # 配方级问答 — 引用数据库中的特定配方
        for _, row in sample_recipes.iterrows():
            if generated >= half_n:
                break

            rec = get_recipe_dict(row)
            name = rec.get("配方名称", "")
            style = rec.get("啤酒风格", "啤酒")

            if not name or name == "nan":
                continue

            tmpl = random.choice(recipe_param_templates)

            # 处理双字段模板
            if "alt_field" in tmpl:
                val1 = rec.get(tmpl["field"])
                val2 = rec.get(tmpl["alt_field"])
                if pd.isna(val1) or pd.isna(val2):
                    continue
                if isinstance(val1, float):
                    val1 = round(val1, 3)
                if isinstance(val2, float):
                    val2 = round(val2, 3)
                answer = tmpl["fmt"].format(name=name, style=style, val=val1, val2=val2)
            else:
                val = rec.get(tmpl["field"])
                if pd.isna(val):
                    answer = tmpl["fallback"]
                else:
                    if isinstance(val, float):
                        if "IBU" in tmpl["field"]:
                            val = round(val)
                        elif "OG" in tmpl["field"]:
                            val = round(val, 3)
                        elif "ABV" in tmpl["field"]:
                            val = round(val, 1)
                    answer = tmpl["fmt"].format(name=name, style=style, val=val)

            question = random.choice(tmpl["questions"]).format(name=name, style=style)
            self.samples.append({
                "instruction": question,
                "input": "",
                "output": answer,
                "system": SYSTEM_PROMPT,
            })
            generated += 1

        # 风格级问答 — 给出统计范围而非精确数字
        style_param_templates = [
            {
                "key": "avg_abv", "label": "酒精度(ABV)", "unit": "%",
                "questions": [
                    "{style}的典型酒精度是多少？",
                    "{style}一般ABV多高？",
                ],
                "fmt": "{style}的典型酒精度约为 {lo}-{hi}% ABV。这是一个统计范围，具体数值因配方而异。",
            },
            {
                "key": "avg_ibu", "label": "苦度(IBU)", "unit": "IBU",
                "questions": [
                    "{style}的典型IBU范围是多少？",
                    "{style}一般苦度多少？",
                ],
                "fmt": "{style}的典型苦度约为 {lo}-{hi} IBU。这是一个统计范围，具体数值因配方而异。注意IBU不等于感知苦度——麦芽甜度和酒体也会影响苦味感受。",
            },
            {
                "key": "avg_srm", "label": "色度(SRM)", "unit": "SRM",
                "questions": [
                    "{style}的典型色度是多少？",
                    "{style}一般颜色有多深？",
                ],
                "fmt": "{style}的典型色度约为 {lo}-{hi} SRM。这是一个统计范围，具体数值因配方而异。",
            },
        ]

        style_cnt = 0
        styles_list = list(self.style_stats.items())
        random.shuffle(styles_list)
        for style, st in styles_list:
            if generated >= n:
                break

            tmpl = random.choice(style_param_templates)
            median_val = st.get(tmpl["key"])
            if median_val is None:
                continue

            lo = round(median_val * 0.75, 1)
            hi = round(median_val * 1.25, 1)
            if lo == hi:
                lo = round(median_val * 0.7, 1)
                hi = round(median_val * 1.3, 1)

            question = random.choice(tmpl["questions"]).format(style=style)
            answer = tmpl["fmt"].format(style=style, lo=lo, hi=hi)
            self.samples.append({
                "instruction": question,
                "input": "",
                "output": answer,
                "system": SYSTEM_PROMPT,
            })
            generated += 1
            style_cnt += 1

        print(f"  生成 {generated} 条 (配方级 {half_n}+ 风格级 {style_cnt})")

    # ---- 任务3：原料知识与替代 (15%) ----

    def generate_ingredient_knowledge(self, n: int = 2000) -> None:
        """
        v2 修复：基于事实知识库 + 数据库统计生成原料知识样本。
        加入主要啤酒花、麦芽、酵母的真实特性信息，
        避免模型将数据库频率统计当作原料特性知识。
        """
        print(f"\n[任务3] 生成原料知识样本 (目标 {n} 条)...")

        # 统计每种原料的全局使用信息
        ing_stats = self._compute_ingredient_global_stats()

        # === 原料事实知识库 ===
        # 防止模型将数据库统计当作原料特性，加入准确的酿造学知识
        hop_knowledge = {
            "西楚啤酒花 (Citra)": {
                "type": "啤酒花",
                "info": (
                    "西楚啤酒花（Citra）是美国培育的专利芳香型啤酒花，α-酸含量约 11-13%。"
                    "以其强烈的柑橘（葡萄柚、青柠）和热带水果（荔枝、百香果）香气闻名，"
                    "是美式IPA和新英格兰IPA的标志性酒花。适合在煮沸后期和干投阶段使用以最大化其香气特性，"
                    "也可用于苦味添加（提供柔和的苦味）。"
                ),
            },
            "卡斯卡特啤酒花 (Cascade)": {
                "type": "啤酒花",
                "info": (
                    "卡斯卡特啤酒花（Cascade）是美式精酿革命的代表性酒花，α-酸含量约 4-7%。"
                    "具有明显的葡萄柚和花香特征，定义了美式淡色艾尔（American Pale Ale）的经典风味。"
                    "适合作为苦味酒花和香气酒花双重使用，通用性极强。"
                ),
            },
            "萨兹啤酒花 (Saaz)": {
                "type": "啤酒花",
                "info": (
                    "萨兹啤酒花（Saaz）是捷克经典的贵族酒花（Noble Hop），α-酸含量约 2-5%。"
                    "以其温和的辛香和草药香气著称，是捷克皮尔森必不可少的酒花品种。"
                    "α-酸含量低意味着苦味柔和，非常适合拉格类型啤酒。"
                ),
            },
            "马赛克啤酒花 (Mosaic)": {
                "type": "啤酒花",
                "info": (
                    "马赛克啤酒花（Mosaic）α-酸含量约 11-13%，香气极其复杂，"
                    "包含蓝莓、柑橘、热带水果和松针等多层香气。"
                    "在新英格兰IPA（NEIPA）和浑浊IPA中广泛使用，干投效果极佳。"
                ),
            },
            "西姆科啤酒花 (Simcoe)": {
                "type": "啤酒花",
                "info": (
                    "西姆科啤酒花（Simcoe）α-酸含量约 12-14%，具有独特的松针和葡萄柚香气，"
                    "略带泥土底韵。苦味贡献干净有力，香气层次丰富。"
                    "在美式IPA和双倍IPA中是主力酒花之一。"
                ),
            },
            "银河啤酒花 (Galaxy)": {
                "type": "啤酒花",
                "info": (
                    "银河啤酒花（Galaxy）是澳大利亚培育的芳香型酒花，α-酸含量约 13-15%。"
                    "以强烈的百香果和桃子香气为标志，热带水果特征极强。"
                    "常用作干投酒花，在新英格兰IPA和现代美式淡色艾尔中非常受欢迎。"
                ),
            },
        }

        malt_knowledge = {
            "皮尔森麦芽 (Pilsner Malt)": {
                "type": "麦芽",
                "info": (
                    "皮尔森麦芽是最浅色的基础麦芽，色度约 1.5-2 SRM，糖化力高。"
                    "提供纯净的麦芽甜味和淡金黄色酒体，是拉格啤酒和许多比利时风格的基础。"
                    "由于色泽极浅，酿造者需要注意煮沸时间（至少 60 分钟充分沸腾）以驱散 DMS。"
                ),
            },
            "淡色麦芽 (Pale Malt / 2-Row)": {
                "type": "麦芽",
                "info": (
                    "淡色麦芽（通常是北美 2-Row 或英式 Maris Otter）色度约 2-3 SRM，"
                    "糖化力充足，是绝大多数艾尔啤酒的基础麦芽。提供饼干/谷物的基础麦芽风味，"
                    "是酿造 IPA、淡色艾尔、世涛等风格的首选基麦。"
                ),
            },
            "结晶/焦糖麦芽 (Crystal/Caramel Malt)": {
                "type": "麦芽",
                "info": (
                    "结晶麦芽在制麦过程中经过「炖煮」工艺将淀粉转化为不可发酵的糖类，"
                    "再经烘烤焦化。色度从浅色（10L）到深色（120L+），提供焦糖甜味、"
                    "酒体饱满度和琥珀到深棕色泽。浅色结晶麦芽贡献焦糖风味，"
                    "深色结晶麦芽贡献葡萄干/深色水果风味。不可发酵糖占比高意味着残糖多、酒体饱满。"
                ),
            },
            "慕尼黑麦芽 (Munich Malt)": {
                "type": "麦芽",
                "info": (
                    "慕尼黑麦芽色度约 7-15 SRM，具有浓郁的麦芽香气和烤面包风味，"
                    "是德式啤酒（如慕尼黑清亮拉格、三月啤酒、博克）的核心麦芽。"
                    "糖化力中等，可以 100% 使用，也可以作为特色麦芽提升麦芽骨架。"
                ),
            },
            "小麦芽 (Wheat Malt)": {
                "type": "麦芽",
                "info": (
                    "小麦芽色度约 2-3 SRM，糖化力高但无壳（过滤时需配合大麦稻壳）。"
                    "提供轻盈爽口的谷物风味和丝绸般细腻的口感，"
                    "是德式小麦啤酒（Hefeweizen）、比利时小麦（Witbier）的关键原料。"
                    "高蛋白质含量贡献了小麦啤酒浓密持久的泡沫。"
                ),
            },
            "巧克力麦芽 (Chocolate Malt)": {
                "type": "麦芽",
                "info": (
                    "巧克力麦芽色度约 300-400 SRM，经深度烘烤产生咖啡和黑巧克力的焙烤风味。"
                    "用量通常为配方的 3-8%，用于世涛和波特等深色啤酒中增加颜色和焙烤香气。"
                    "用量过多会产生焦苦味，需要谨慎控制比例。"
                ),
            },
            "烘烤大麦 (Roasted Barley)": {
                "type": "麦芽",
                "info": (
                    "烘烤大麦是未发芽的大麦经高温烘烤制成，色度约 300-500 SRM，"
                    "具有强烈的咖啡和深色巧克力风味，是干世涛（Dry Stout）的标志性原料。"
                    "与巧克力麦芽不同的是，烘烤大麦未经发芽过程，因此不含酶活。"
                    "用量通常为配方的 5-10%，提供干爽的烘烤苦味和深黑色泽。"
                ),
            },
        }

        yeast_knowledge = {
            "美国艾尔酵母 (US-05 / WLP001 / Wyeast 1056)": {
                "type": "酵母",
                "info": (
                    "美国艾尔酵母（如 SafAle US-05、White Labs WLP001）是最常用的中性艾尔酵母。"
                    "发酵温度 15-22°C，发酵度高（75-82%），酒体干爽，"
                    "酯类产生极少，几乎不贡献酵母风味，让麦芽和酒花的特点完整呈现。"
                    "适合美式IPA、淡色艾尔、世涛等大多数美式风格。"
                ),
            },
            "英式艾尔酵母 (S-04 / WLP002)": {
                "type": "酵母",
                "info": (
                    "英式艾尔酵母（如 SafAle S-04）发酵温度 15-20°C，发酵度中等偏低（69-75%），"
                    "沉降性好，产生适中的酯类（果香），保留较多残糖和麦芽甜感。"
                    "适合英式苦啤、波特、英式IPA等风格。"
                ),
            },
            "小麦啤酒酵母 (WB-06 / WLP300)": {
                "type": "酵母",
                "info": (
                    "小麦啤酒酵母（如 SafAle WB-06、White Labs WLP300）在 17-22°C 发酵，"
                    "产生典型的香蕉（乙酸异戊酯）和丁香（4-VG）风味，"
                    "是德式小麦啤酒的必要酵母。发酵度中等，酒体适中带有经典的面包和果香味道。"
                ),
            },
        }

        generated = 0

        # 3a. 主要原料的事实知识（约 30%）
        fact_n = n // 3
        all_fact_ingredients = list(hop_knowledge.values()) + list(malt_knowledge.values()) + list(yeast_knowledge.values())
        random.shuffle(all_fact_ingredients)

        fact_questions = [
            "{name}有什么特点？适合什么啤酒风格？",
            "介绍一下{name}的特性和用途。",
            "{name}在啤酒酿造中怎么用？有什么注意事项？",
            "什么是{name}？用它酿酒有什么好处？",
        ]

        for item in all_fact_ingredients:
            if generated >= fact_n:
                break
            # 提取名称（去掉括号内的英文别名）
            name = item["type"] if "(" not in item.get("type", "") else item.get("type", "")
            info = item["info"]
            q = random.choice(fact_questions).format(name=info.split("（")[0])
            a = info
            # 如果有数据库统计，附加统计信息
            ing_name = info.split("（")[0]
            for db_name, db_info in ing_stats.items():
                if ing_name[:3] in str(db_name):
                    a += f" 在数据库中出现在 {db_info['使用次数']:,} 款配方中。"
                    break

            self.samples.append({
                "instruction": q,
                "input": "",
                "output": a,
                "system": SYSTEM_PROMPT,
            })
            generated += 1

        # 3b. 数据库统计类原料知识（约 70%）
        for ing_name, info in ing_stats.items():
            if generated >= n:
                break

            itype = info["类型"]
            count = info["使用次数"]
            styles = info["常见风格"][:3]
            styles_str = "、".join(styles) if styles else "多种风格"

            questions = [
                f"根据配方数据库，{ing_name}的使用情况如何？",
                f"数据库里有{ing_name}这种{itype}的统计数据吗？",
                f"{ing_name}在配方数据库中常见吗？",
            ]

            answer = (
                f"在配方数据库中，{ing_name}（{itype}）出现在 {count:,} 款配方中，"
                f"主要见于{styles_str}等风格。"
                f"基于统计，{ing_name}是该数据库中{itype}类使用频率{'较高' if count > 100 else '中等' if count > 20 else '偏低'}的原料。"
            )

            self.samples.append({
                "instruction": random.choice(questions),
                "input": "",
                "output": answer,
                "system": SYSTEM_PROMPT,
            })
            generated += 1

        # 3c. 风格级原料统计
        for style, stats in self.style_stats.items():
            if generated >= n:
                break
            # 麦芽统计
            top_malts = stats.get("top_malts", [])
            if top_malts and generated < n:
                malt_str = "、".join(top_malts[:5])
                question = f"根据数据库统计，酿造{style}时最常用的麦芽有哪些？"
                answer = (
                    f"根据配方数据库统计，{style}配方中使用频率最高的麦芽是：{malt_str}。"
                    f"这些是数据库中的统计信息，反映酿造者最常用的选择，"
                    f"但并非唯一或必须的选择——具体配方因酿造者偏好而异。"
                )
                self.samples.append({
                    "instruction": question,
                    "input": "",
                    "output": answer,
                    "system": SYSTEM_PROMPT,
                })
                generated += 1
            # 啤酒花统计
            top_hops = stats.get("top_hops", [])
            if top_hops and generated < n:
                hops_str = "、".join(top_hops[:5])
                question = f"根据数据库统计，酿造{style}通常使用哪些啤酒花？"
                answer = (
                    f"根据配方数据库统计，{style}配方中最常见的啤酒花是：{hops_str}。"
                    f"这些是统计结果，反映该风格中最普遍的酒花选择。"
                    f"不同酒花品种会带来截然不同的风味特征，具体选择取决于目标风味。"
                )
                self.samples.append({
                    "instruction": question,
                    "input": "",
                    "output": answer,
                    "system": SYSTEM_PROMPT,
                })
                generated += 1

        print(f"  生成 {generated} 条")

    def _compute_ingredient_global_stats(self) -> Dict[str, Dict]:
        """计算每种原料的全局使用统计（v2: 使用全量原料数据）"""
        stats: Dict[str, Dict] = {}
        grouped = self.full_ingredients.groupby(["原料类型", "原料名称"])

        for (itype, name), group in grouped:
            if pd.isna(name) or str(name).strip() == "":
                continue
            name = str(name).strip()

            recipe_ids = group["配方ID"].unique()
            styles_in = self.recipes[
                self.recipes["配方ID"].isin(recipe_ids)
            ]["啤酒风格"].dropna()

            style_counts = styles_in[styles_in != ""].value_counts().head(5)

            stats[name] = {
                "类型": str(itype),
                "使用次数": len(recipe_ids),
                "常见风格": style_counts.index.tolist(),
            }

        # 按使用频次排序
        return dict(
            sorted(stats.items(), key=lambda x: x[1]["使用次数"], reverse=True)
        )

    # ---- 任务4：酿造工艺问答 (15%) ----

    def generate_process_qa(self, n: int = 3500) -> None:
        """
        v2 重写 —— 酿造工艺知识问答样本。
        大幅增加因果推理链和对"为什么"的解释，解决 v1 回答泛化问题。

        结构：
          - 4a. 风格级工艺问答（约 500 条）
          - 4b. 通用酿造知识（约 3000 条，含因果链 + 多层难度）
        """
        print(f"\n[任务4] 生成酿造工艺问答样本 (目标 {n} 条)...")

        generated = 0

        # 4a. 基于步骤聚合生成风格级工艺问答（精简版）
        for style, stats in self.style_stats.items():
            if generated >= 500:
                break

            style_ids = set(
                self.recipes[self.recipes["啤酒风格"] == style]["配方ID"]
            )
            style_steps = self.steps[self.steps["配方ID"].isin(style_ids)]
            if len(style_steps) == 0:
                continue

            common_steps = style_steps["步骤名称"].value_counts().head(8).index.tolist()
            style_recipes_data = self.recipes[self.recipes["啤酒风格"] == style]
            boil_times = pd.to_numeric(
                style_recipes_data["煮沸时间(分钟)"], errors="coerce"
            ).dropna()
            avg_boil = int(boil_times.median()) if len(boil_times) > 0 else 60
            ferment_temps = pd.to_numeric(
                style_recipes_data["主发酵温度"], errors="coerce"
            ).dropna()
            avg_ferment = round(ferment_temps.median(), 1) if len(ferment_temps) > 0 else 18

            question = f"{style}的典型酿造流程是怎样的？"
            answer = (
                f"{style}的典型酿造流程（基于 {stats['count']} 款配方分析）：\n\n"
                + "\n".join(f"{i+1}. {s}" for i, s in enumerate(common_steps[:7]))
                + f"\n\n关键技术参数：\n"
                f"- 煮沸时间：通常 {avg_boil} 分钟左右\n"
            )
            if not pd.isna(avg_ferment):
                answer += f"- 主发酵温度：约 {avg_ferment}°C\n"
            answer += "\n酿造过程中需严格控制各环节的温度和时间，以确保成品啤酒的风格一致性和品质稳定性。"

            self.samples.append({
                "instruction": question, "input": "", "output": answer, "system": SYSTEM_PROMPT,
            })
            generated += 1

        # 4b. 深度酿造知识（因果推理链）—— v2 核心增强
        process_knowledge_depth = [
            # ===== 糖化深度 =====
            {
                "q": "啤酒糖化时，62°C 和 68°C 糖化温度产生的麦汁有什么不同？为什么会这样？",
                "a": (
                    "62°C 和 68°C 糖化产生的麦汁在可发酵性上有本质区别，原因在于两种淀粉酶的最适温度不同：\n\n"
                    "**62°C 糖化（β-淀粉酶主导）：**\n"
                    "- β-淀粉酶的最适温度为 60-65°C，pH 5.0-5.5\n"
                    "- β-淀粉酶从淀粉链的非还原端逐一切割麦芽糖（双糖）\n"
                    "- 结果：麦汁中麦芽糖占比高 → 可发酵糖比例高 → 发酵后残糖低 → 酒体干爽、酒精度较高\n"
                    "- 典型最终比重(FG)偏低，约 1.008-1.010\n"
                    "- 适合风格：美式淡色艾尔、清爽拉格、干型世涛\n\n"
                    "**68°C 糖化（α-淀粉酶主导）：**\n"
                    "- α-淀粉酶的最适温度为 70-75°C，pH 5.6-5.8\n"
                    "- α-淀粉酶随机切割淀粉链内部α-1,4键，产生不同长度的糊精\n"
                    "- 结果：麦汁中不可发酵的糊精占比高 → 可发酵糖比例低 → 发酵后残糖高 → 酒体饱满、口感偏甜\n"
                    "- 典型最终比重(FG)偏高，约 1.014-1.020\n"
                    "- 适合风格：世涛、波特、苏格兰艾尔、甜型啤酒\n\n"
                    "**关键因果链：** 糖化温度 → 酶活性比例 → 糖谱组成 → 可发酵度 → FG → 酒体口感\n\n"
                    "这也是为什么许多酿酒师采用分步糖化：先用 62°C 促进β-淀粉酶产糖，再升到 70°C 让α-淀粉酶进一步液化，兼顾发酵度和酒体。"
                ),
            },
            {
                "q": "糖化时 pH 应该控制在多少？pH 不对会有什么后果？",
                "a": (
                    "糖化 pH 值应控制在 5.2-5.6 之间（室温测量值），这是淀粉酶活性和麦汁品质的最佳区间。\n\n"
                    "**pH 对各环节的因果影响：**\n\n"
                    "1. **酶活性：**\n"
                    "- pH 5.2-5.5：α-淀粉酶和β-淀粉酶活性均接近最优\n"
                    "- pH < 5.0：β-淀粉酶活性下降，发酵度降低\n"
                    "- pH > 5.8：两种酶活性均显著下降，糖化效率降低\n\n"
                    "2. **单宁萃取：**\n"
                    "- pH > 5.8 + 温度 > 76°C → 麦壳中多酚（单宁）过度溶出 → 涩味、颜色加深\n"
                    "- 因果链：高 pH → 单宁溶解度增加 → 涩味 → 影响口感\n\n"
                    "3. **蛋白质分解：**\n"
                    "- pH 5.0-5.2：蛋白酶活性最佳，利于酵母营养和啤酒稳定性\n"
                    "- pH 偏高：蛋白质分解不足 → 冷浑浊风险增加\n\n"
                    "4. **最终啤酒 pH：**\n"
                    "- 糖化 pH 直接影响麦汁 pH → 影响发酵 pH → 影响成品 pH\n"
                    "- 成品 pH 4.0-4.5 提供清爽口感，过高会显得平淡\n\n"
                    "**调节方法：** pH 偏高时添加磷酸或乳酸；pH 偏低时添加碳酸钙。通常浅色麦芽糖化 pH 偏高，深色麦芽（含酸量高）偏低。"
                ),
            },
            # ===== 酒花深度 =====
            {
                "q": "啤酒花在煮沸不同阶段添加，对最终啤酒风味的影响机制是什么？",
                "a": (
                    "啤酒花在不同阶段添加，通过不同的化学转化过程贡献不同的风味维度：\n\n"
                    "**煮沸 60 分钟（苦味构建）：**\n"
                    "- 化学机制：α-酸在高温下发生异构化反应，转化为可溶的异α-酸\n"
                    "- 异α-酸是啤酒苦味的主要来源，也是 IBU 的直接测量指标\n"
                    "- 异构化需要时间：60 分钟可异构化约 30-40% 的 α-酸\n"
                    "- 同时：精油（香气的载体）在长时间煮沸中几乎完全挥发\n"
                    "- 因果链：长时间煮沸 → α-酸异构化 → 异α-酸(苦) ↗ | 精油挥发 → 香气 ↘\n\n"
                    "**煮沸 15-30 分钟（风味层）：**\n"
                    "- 仍有部分 α-酸异构化贡献苦味\n"
                    "- 保留部分精油成分（香叶烯、葎草烯等），贡献酒花品种特征风味\n"
                    "- 因果链：中时间煮沸 → 部分异构化(苦) + 部分精油保留(风味)\n\n"
                    "**煮沸 5 分钟/熄火（香气层）：**\n"
                    "- α-酸几乎不异构化（时间太短），几乎不贡献 IBU\n"
                    "- 精油最大限度保留，尤其是挥发性最高的萜烯类化合物\n"
                    "- 因果链：短时间 → α-酸异构化 ↘ | 精油保留 ↗\n\n"
                    "**干投/冷浸（纯香气）：**\n"
                    "- 完全不加热，α-酸不异构化，IBU = 0\n"
                    "- 精油完整保留，且部分精油在酒精中溶解度更高\n"
                    "- 干投还会引入生物转化：酵母将酒花中的萜烯醇糖苷转化为更香的游离萜烯醇\n"
                    "- 因果链：无热 → α-酸不反应 → 无苦味 | 精油完整释放 → 香气最大化\n\n"
                    "这就是为什么一款典型的 IPA 通常在 60 分、15 分、干投各加一次酒花：60 分建苦味骨架，15 分加风味层次，干投给香气冲击。"
                ),
            },
            {
                "q": "什么是双乙酰（diacetyl）？如何控制和还原双乙酰？",
                "a": (
                    "双乙酰是啤酒发酵过程中酵母产生的连二酮类化合物，具有明显的黄油/奶油爆米花味。\n\n"
                    "**产生机制（因果链）：**\n"
                    "1. 酵母在缬氨酸合成途径中产生中间产物 α-乙酰乳酸\n"
                    "2. α-乙酰乳酸排出酵母细胞后，在麦汁中发生非酶氧化脱羧反应 → 生成双乙酰\n"
                    "3. 因果链：酵母生长 → 氨基酸合成 → α-乙酰乳酸排出 → 氧化 → 双乙酰(黄油味)\n\n"
                    "**为什么会被还原？**\n"
                    "- 健康的酵母在消耗完可发酵糖后，会转而代谢双乙酰\n"
                    "- 酵母将双乙酰还原为乙偶姻（acetoin，几乎无味）→ 进一步还原为 2,3-丁二醇（完全无味）\n"
                    "- 这就是著名的「双乙酰还原 (diacetyl rest)」\n\n"
                    "**控制策略：**\n"
                    "1. 发酵末期升温 2-4°C（如从 18°C 升到 20°C），加速双乙酰还原，通常需要 48-72 小时\n"
                    "2. 不要过早降温或倒罐——酵母需要保持在悬浮状态才能有效还原\n"
                    "3. 使用活性充足的酵母——酵母数量和健康度直接影响还原速度\n"
                    "4. 避免过早充氧——发酵初期过度充氧会增加 α-乙酰乳酸产生\n"
                    "5. 拉格啤酒尤其需要双乙酰还原——低温发酵的酵母代谢慢，必须主动升温\n\n"
                    "**判断标准：** 取样加热到 60°C 闻香——如果有明显黄油味，说明双乙酰尚未还原完成，需要继续等待。"
                ),
            },
            {
                "q": "什么是 DMS（二甲基硫）？为什么全麦芽（All Grain）酿造要注意 DMS？",
                "a": (
                    "**DMS 是什么？**\n"
                    "DMS（二甲基硫，Dimethyl Sulfide）具有明显的煮玉米/卷心菜味，是啤酒中常见的不良风味。其气味阈值非常低（约 30-50 ppb），极少量就能被感知。\n\n"
                    "**DMS 的产生途径（因果链）：**\n"
                    "1. 麦芽在发芽过程中产生 SMM（S-甲基蛋氨酸），这是 DMS 的前体物质\n"
                    "2. 在糖化和煮沸过程中，SMM 受热分解 → 生成 DMS\n"
                    "3. DMS 挥发性强（沸点 37°C），在煮沸时可以随蒸汽排出\n"
                    "4. 因果链：麦芽 → SMM(前体) → 加热 → DMS(挥发性异味) → 需通过沸腾排出\n\n"
                    "**为什么全麦芽酿造特别需要注意？**\n"
                    "- 全麦芽（尤其是皮尔森麦芽）SMM 含量高\n"
                    "- 如果煮沸时间不足（<60分钟）或煮沸不够剧烈，DMS 未能充分挥发\n"
                    "- 如果冷却速度过慢，麦汁在高温段（>60°C）停留时间长，残留的 SMM 继续分解产生 DMS，且此时无沸腾无法排出\n\n"
                    "**控制措施：**\n"
                    "1. 煮沸至少 60 分钟，且必须是滚沸（翻滚沸腾），不要加盖\n"
                    "2. 煮沸结束后快速冷却麦汁穿过 60-80°C 温度段（涡旋沉淀 ≤ 30 分钟）\n"
                    "3. 使用高比例皮尔森麦芽的配方（如德式皮尔森），煮沸时间建议 75-90 分钟\n"
                    "4. 麦芽精粉（Extract）酿造一般不需要担心 DMS——SMM 已在制粉过程中被去除\n\n"
                    "这也是为什么麦芽精粉入门友好——不需要处理 DMS 这个变量。"
                ),
            },
            # ===== 发酵深度 =====
            {
                "q": "发酵温度对啤酒风味的影响机制是什么？为什么温度控制这么重要？",
                "a": (
                    "发酵温度通过多条生化途径影响啤酒风味，是酿造中最关键的控制参数之一：\n\n"
                    "**1. 酯类生成（果香）：**\n"
                    "- 高温 → 酵母代谢加速 → 乙酰辅酶 A 与乙醇结合 → 乙酸乙酯(果香)等酯类增加\n"
                    "- 低温 → 酯类减少 → 风味「干净」\n"
                    "- 因果链：温度 ↗ → 代谢率 ↗ → 酯类 ↗ → 果香 ↗\n\n"
                    "**2. 高级醇生成（杂醇油）：**\n"
                    "- 高温 → 氨基酸分解代谢增强 → 高级醇（异戊醇、异丁醇等）增加\n"
                    "- 高级醇过量导致溶剂味、头疼（比乙醇更易导致宿醉）\n"
                    "- 因果链：温度 ↗ → 高级醇 ↗ → 溶剂味 + 头疼风险 ↗\n\n"
                    "**3. 双乙酰与乙醛管理：**\n"
                    "- 低温 → 酵母代谢慢 → 双乙酰还原速度慢 → 可能残留黄油味\n"
                    "- 高温 → 发酵快 → 双乙酰产生多但还原也快\n"
                    "- 策略：发酵末期适度升温（diacetyl rest），利用温度加速还原\n\n"
                    "**4. 硫化物：**\n"
                    "- 拉格酵母在低温下易产生硫化氢（臭鸡蛋味），但正常会在后熟期间挥发\n\n"
                    "**5. 发酵速度与衰减度（Attenuation）：**\n"
                    "- 温度影响酵母细胞膜流动性 → 影响营养吸收和酒精耐受性\n"
                    "- 温度过低 → 发酵停滞 → 残糖高 → FG 偏高\n"
                    "- 温度过高 → 发酵过快 → 酵母过早沉降 → 也可能发酵不完全\n\n"
                    "**实践指导——温度控制原则：**\n"
                    "- 艾尔酵母：18-22°C，发酵前段控在推荐下限（减少高级醇），末段升温做双乙酰还原\n"
                    "- 拉格酵母：7-13°C，低温长时间发酵，后熟期（Lagering）降到 0-4°C 贮藏数周\n\n"
                    "有效的温度控制是区分「好啤酒」和「好喝的啤酒」的关键因素。"
                ),
            },
            {
                "q": "为什么酿造拉格啤酒比艾尔啤酒更难、更耗时？",
                "a": (
                    "拉格啤酒比艾尔更难酿造，根本原因在于拉格酵母（Saccharomyces pastorianus）的生理特性和低温发酵的要求：\n\n"
                    "**1. 低温发酵——慢且脆弱：**\n"
                    "- 拉格酵母最适温度 7-13°C，而艾尔酵母为 18-24°C\n"
                    "- 温度每降低 10°C，酶促反应速率约减半（Q10 ≈ 2）\n"
                    "- 拉格主发酵需要 2-4 周，艾尔仅需 1-2 周——时间是 2-3 倍\n"
                    "- 因果链：低温 → 代谢慢 → 发酵周期长 → 时间成本高\n\n"
                    "**2. 温度控制设备要求：**\n"
                    "- 艾尔可在室温（20°C 左右）发酵——无需专用制冷设备\n"
                    "- 拉格需要持续维持在 7-13°C——需要冰箱或发酵温控箱\n"
                    "- 这对家酿爱好者的设备门槛更高\n\n"
                    "**3. 风味「暴露」——没有遮掩：**\n"
                    "- 低温发酵产生的酯类和高级醇极少 → 风味“干净”\n"
                    "- 干净 = 任何瑕疵（DMS、双乙酰、硫味）都会被暴露无遗\n"
                    "- 艾尔有丰富的酯类香气可以掩盖轻微瑕疵\n"
                    "- 因果链：低温 → 风味干净 → 无遮掩 → 对工艺要求极高\n\n"
                    "**4. 后熟（Lagering）——额外的工序：**\n"
                    "- 拉格主发酵后必须低温贮藏（0-4°C）4-12 周\n"
                    "- 在贮藏期间：酵母沉降 → 酒液澄清；硫化氢挥发 → 异味消除；风味融合 → 口感圆润\n"
                    "- 这额外增加了数周到数月的生产周期\n\n"
                    "**5. 酵母投放量：**\n"
                    "- 拉格需要更大的酵母接种量（约是艾尔的 2 倍），因为低温下酵母活性低\n\n"
                    "**总结：** 拉格酿造的难点不在于技术理论，而在于温控设备、时间成本和工艺纪律。但正因如此，一款完美的皮尔森或德式清亮拉格是酿酒师技术的极致体现。"
                ),
            },
            {
                "q": "装瓶时加糖碳化（Bottle Conditioning）的原理和注意事项是什么？",
                "a": (
                    "装瓶碳化是利用残余酵母在密封瓶内进行微发酵产生 CO₂，使啤酒自然碳化的方法。\n\n"
                    "**原理（因果链）：**\n"
                    "1. 主发酵结束 → 啤酒中酵母仍存活但可发酵糖已耗尽\n"
                    "2. 装瓶前添加精确量的可发酵糖（priming sugar，通常是蔗糖或葡萄糖）\n"
                    "3. 酵母在密封瓶中消耗添加的糖 → 产生 CO₂ + 微量酒精\n"
                    "4. CO₂ 无法逸出 → 溶解于啤酒中 → 碳化完成\n"
                    "5. 因果链：加 priming sugar → 酵母微发酵 → 密封容器 → CO₂ 溶解 → 碳化\n\n"
                    "**Priming Sugar 计算方法：**\n"
                    "- 目标碳化度以「体积比 (volumes of CO₂)」衡量\n"
                    "- 美式艾尔：2.2-2.7 vol\n"
                    "- 英式艾尔：1.5-2.2 vol\n"
                    "- 德式小麦：3.0-4.5 vol（高压，需用厚重玻璃瓶）\n"
                    "- 1g 蔗糖/1L 麦汁 ≈ 0.25 vol CO₂\n"
                    "- 例如：20L 美式 IPA 目标 2.5 vol → 约需 130g 蔗糖\n\n"
                    "**关键注意事项：**\n"
                    "1. **不要过量加糖：** 是最高危的操作错误。过量 → 瓶内压力过高 → 爆瓶（玻璃碎片危险！）\n"
                    "2. **均匀混合：** 将糖水溶液加入装瓶桶而非单瓶添加 → 搅拌均匀 → 避免各瓶碳化不均\n"
                    "3. **确保发酵完成：** 装瓶前必须确认 FG 稳定——如果主发酵未完成，残糖 + priming sugar 叠加导致过度碳化\n"
                    "4. **瓶内碳化温度：** 装瓶后置于 18-22°C 环境 2-3 周，酵母需要适宜温度进行微发酵\n"
                    "5. **瓶型选择：** 碳化度 > 3 vol 必须使用香槟瓶或厚重翻转盖瓶，普通啤酒瓶会爆\n\n"
                    "装瓶碳化是家酿中危险与成就并存的环节——一瓶完美碳化的自酿啤酒是耐心的回报。"
                ),
            },
            # ===== 风味科学深度（结合 Nature 论文） =====
            {
                "q": "啤酒中的酯类（esters）是什么？哪些因素影响酯类的生成？",
                "a": (
                    "酯类是啤酒中最重要的风味化合物之一，提供水果和花香的感官特征。\n\n"
                    "**酯类的化学本质：**\n"
                    "- 酯由醇和酸通过酯化反应生成：醇 + 酸 → 酯 + 水\n"
                    "- 啤酒中最关键的酯：\n"
                    "  · 乙酸异戊酯：香蕉/梨果香（小麦啤酒的标志性风味）\n"
                    "  · 乙酸乙酯：溶剂/果香（含量适中有果香，过量呈溶剂味）\n"
                    "  · 己酸乙酯：苹果/茴香\n"
                    "  · 辛酸乙酯：水果/花香\n\n"
                    "**生成因素（因果链分析）：**\n\n"
                    "1. **发酵温度：** 最关键因素。高温 → 酵母代谢活跃 → 乙酰辅酶 A 增加 → 酯合成加速。每升高 5°C，某些酯类含量翻倍。\n\n"
                    "2. **酵母菌株：** 不同菌株产酯能力差异巨大。比利时酵母和小麦啤酒酵母是产酯高手，拉格酵母产酯极少。\n\n"
                    "3. **麦汁含氧量：** 低氧 → 酵母不饱和脂肪酸合成受限 → 乙酰辅酶 A 积累 → 酯合成增加。部分酿酒师利用低氧策略增强酯类风味。\n\n"
                    "4. **麦汁比重：** 高 OG → 渗透压大 → 酵母应激 → 酯类增加。帝国世涛等高度啤酒的酯类复杂性部分源于此。\n\n"
                    "5. **发酵罐几何形状：** 高罐 → CO₂ 压力大 → 抑制酯合成。浅罐有利于酯类积累（传统英国方形发酵罐的原理）。\n\n"
                    "**科学证据：** 根据 Nature Communications 2024 年对 250 款比利时啤酒的研究，乙酸乙酯是预测消费者偏好的关键化学因子之一，其与蛋白质含量的交互作用显著影响感知口感。\n\n"
                    "**酿造建议：** 要增加果香酯类 → 选高酯酵母 + 控制发酵温度在酵母上限 + 适当降低充氧。要酿造干净风格 → 选拉格酵母 + 低温发酵。"
                ),
            },
            {
                "q": "如何通过酿造工艺控制啤酒的「口感 (mouthfeel / body)」？",
                "a": (
                    "啤酒的口感（Body / Mouthfeel）主要由以下因素决定，每条都有明确的工艺控制手段：\n\n"
                    "**1. 糊精含量（不可发酵糖）- 最重要因素：**\n"
                    "- 机制：糊精是 α-淀粉酶切割产生的支链多糖，酵母无法发酵\n"
                    "- 控制手段：糖化温度\n"
                    "  · 高温糖化(68-72°C) → α-淀粉酶主导 → 糊精多 → 酒体饱满\n"
                    "  · 低温糖化(62-65°C) → β-淀粉酶主导 → 糊精少 → 酒体干爽\n"
                    "- 因果链：糖化温度 → 淀粉酶比例 → 糊精含量 → FG → 酒体\n\n"
                    "**2. 蛋白质含量：**\n"
                    "- 机制：中等分子量蛋白质（~10-40 kDa）提供泡沫稳定性和丝滑口感\n"
                    "- 控制手段：蛋白质休止（Protein Rest）在 45-55°C，让蛋白酶分解大分子蛋白为中等分子量\n"
                    "- 麦芽选择：高蛋白麦芽（如小麦芽、燕麦）增加蛋白质总量\n"
                    "- 科学：Nature Communications 研究发现蛋白质含量是影响消费者口感感知的关键因子\n\n"
                    "**3. β-葡聚糖：**\n"
                    "- 来源：大麦和小麦细胞壁成分\n"
                    "- β-葡聚糖溶解于麦汁中增加黏度 → 更饱满的口感\n"
                    "- β-葡聚糖休止（β-Glucanase Rest）在 35-45°C 促进释放\n"
                    "- 燕麦含有大量 β-葡聚糖，常用于增强世涛的酒体\n\n"
                    "**4. 甘油（Glycerol）：**\n"
                    "- 酵母发酵的天然副产物，具有甜味和增稠效果\n"
                    "- 高 OG 发酵 + 特定酵母菌株 → 甘油产量增加\n"
                    "- 葡萄酒酵母产甘油远多于啤酒酵母\n\n"
                    "**5. 碳化度：**\n"
                    "- 高碳化 → CO₂ 在口腔中形成碳酸 → 刺激感 + 轻薄感\n"
                    "- 低碳化 → 口感更柔和、更厚重（英式桶装艾尔的典型特征）\n\n"
                    "**6. 残余甜度：**\n"
                    "- 不可发酵糖（糊精）+ 未发酵单糖 → 甜味 → 饱满感\n"
                    "- 乳糖 (Lactose) 是不被啤酒酵母发酵的糖，常用于「奶世涛 (Milk Stout)」增强酒体和甜度\n\n"
                    "**实践总结：** 要饱满酒体 → 高温糖化 + 添加小麦/燕麦 + 低碳化。要干爽酒体 → 低温糖化 + 纯大麦 + 高碳化。"
                ),
            },
            # ===== v4 新增：酿造水质 =====
            {
                "q": "酿造水对啤酒风味有多大影响？不同风格的啤酒应该如何调整水质？",
                "a": (
                    "水是啤酒中占比最大的成分（约 90-95%），其矿物质组成（水质化学）对糖化效率、酒花表现和风味平衡有深刻影响：\n\n"
                    "**关键离子及其作用：**\n\n"
                    "1. **钙 (Ca²⁺) —— 最重要的酿造离子：**\n"
                    "- 作用：稳定α-淀粉酶、促进蛋白质絮凝、降低糖化 pH、促进酵母絮凝\n"
                    "- 推荐范围：50-150 ppm\n"
                    "- 不足 → 糖化效率低、啤酒浑浊、酵母不沉降\n\n"
                    "2. **硫酸盐 (SO₄²⁻) —— 突出酒花苦味：**\n"
                    "- 作用：增强酒花苦味的「干爽感」和「锐利度」\n"
                    "- 高硫酸盐（>150 ppm）→ 苦味突出、口感干 → 适合 IPA、淡色艾尔\n"
                    "- 低硫酸盐（<50 ppm）→ 苦味柔和 → 适合拉格、小麦啤酒\n\n"
                    "3. **氯离子 (Cl⁻) —— 增强麦芽甜感和饱满度：**\n"
                    "- 作用：提升麦芽风味的圆润感和酒体饱满度\n"
                    "- 高氯（>100 ppm）→ 口感饱满、麦芽甜感突出 → 适合世涛、波特\n"
                    "- SO₄²⁻:Cl⁻ 比例是调节「酒花 vs 麦芽」平衡的关键\n"
                    "- IPA：SO₄:Cl ≈ 2:1 到 3:1（突出酒花）\n"
                    "- 英式苦啤/世涛：SO₄:Cl ≈ 1:2（突出麦芽）\n\n"
                    "4. **碳酸氢盐 (HCO₃⁻) —— 碱度缓冲：**\n"
                    "- 作用：中和麦芽酸性，提高糖化 pH\n"
                    "- 浅色麦芽糖化需要低碱度（<50 ppm HCO₃⁻），否则 pH 偏高\n"
                    "- 深色麦芽自身产酸，可耐受更高碱度\n\n"
                    "5. **镁 (Mg²⁺) —— 少量必需：**\n"
                    "- 酵母营养必需（酶辅助因子），10-30 ppm 即可\n"
                    "- 过高会贡献苦味和泻药效应\n\n"
                    "**实用建议：**\n"
                    "- 用 RO 水（反渗透）+ 矿物质添加是最可控的方式\n"
                    "- 自来水 → 先获取水质报告 → 用 Bru'n Water 或 BeerSmith 计算矿物添加量\n"
                    "- 不调整水质也能酿酒——但调整后啤酒品质的提升往往是最显著且成本最低的改进"
                ),
            },
            {
                "q": "酵母投放量（pitch rate）和酵母活化有多重要？如何正确管理酵母？",
                "a": (
                    "酵母管理是酿造中最容易被低估的环节。投放量不足或酵母不健康是发酵异常最常见的根本原因。\n\n"
                    "**投放量（Pitch Rate）的重要性：**\n\n"
                    "- 标准投放量：艾尔 0.75M cells/mL/°P，拉格 1.5M cells/mL/°P（拉格需要 2 倍，因低温代谢慢）\n"
                    "- 投放不足 → 酵母应激 → 高级醇增加、双乙酰积累、发酵停滞\n"
                    "- 投放过量 → 酵母风味物质减少、发酵过快、风味过于「干净」\n"
                    "- 因果链：投放量 → 酵母生长期长度 → 代谢副产物谱 → 风味\n\n"
                    "**干酵母 vs 液体酵母：**\n\n"
                    "- 干酵母（如 US-05）：每克约 6-10B 活细胞。11g 包装足够 20L OG 1.050 的艾尔\n"
                    "- 液体酵母：需要做酵母 starter 扩大培养。一包液体酵母（~100B cells）仅在非常低的 OG（<1.030）且非常新鲜时足够直接投放\n"
                    "- 酵母 starter 工具：用 DME（麦芽精粉）+水配制 1.030-1.040 的麦汁，在搅拌板上 24-48 小时培养\n\n"
                    "**酵母活化：**\n"
                    "- 干酵母 → 在 25-30°C 温水中复水 15-30 分钟后再接种。直接撒入麦汁会因渗透压冲击损失约 50% 活性\n"
                    "- 液体酵母 → 提前数小时从冰箱取出回温到室温\n\n"
                    "**酵母健康指标：**\n"
                    "- 发酵启动时间（lag time）应在 24 小时内（艾尔）/48 小时内（拉格）\n"
                    "- 过长的 lag time → 杂菌竞争风险增加\n"
                    "- 发酵结束后的酵母可以回收再利用（repitching），一般回收 5-10 代\n\n"
                    "**麦汁充氧：**\n"
                    "- 接种前麦汁需要充氧 → 酵母合成细胞膜需要氧气（不饱和脂肪酸和甾醇合成）\n"
                    "- 目标 8-12 ppm 溶解氧。晃动发酵桶大约只能达到 4-5 ppm\n"
                    "- 高 OG（>1.070）需要更多氧气，甚至建议在接种后 12-18 小时二次充氧"
                ),
            },
            # ===== v4 新增：氧化与储存 =====
            {
                "q": "啤酒氧化是什么？如何防止酿造过程中的氧化？",
                "a": (
                    "啤酒氧化是成品啤酒品质衰退的主要原因，热端和冷端氧化都会产生不良风味。\n\n"
                    "**氧化风味的化学机制：**\n"
                    "- 关键异味物质：反式-2-壬烯醛（trans-2-nonenal），纸板/湿纸味\n"
                    "- 来源：麦汁和啤酒中的脂质 + 氧气 → 脂质氧化 → 醛类（包括反式-2-壬烯醛）\n"
                    "- 感官阈值极低（约 0.1 ppb）\n"
                    "- 因果链：氧气接触 → 脂质氧化 → 醛类生成 → 纸板味\n\n"
                    "**热端氧化（Hot Side Aeration, HSA）：**\n"
                    "- 糖化和煮沸阶段过度飞溅/搅拌 → 麦汁中含氧量高 → 加速美拉德反应 → 颜色加深 + 氧化前体物积累\n"
                    "- 争议：部分研究表明 HSA 对成品影响有限（煮沸会驱散大部分氧），但过度飞溅仍需避免\n"
                    "- 安全做法：糖化时温和搅拌，避免麦汁飞溅\n\n"
                    "**冷端氧化（Cold Side Oxidation）—— 最关键：**\n"
                    "- 发酵后任何氧气接触都会直接损害成品啤酒\n"
                    "- 最容易氧化的环节：\n"
                    "  · 转移到装瓶桶时（开放转移）→ 用封闭转移（closed transfer）\n"
                    "  · 装瓶时麦汁飞溅 → 装瓶管口始终在液面以下\n"
                    "  · 瓶内顶空过大 → 装瓶时留最小的顶空（约 2-3cm）\n"
                    "  · 干投酒花时（打开发酵罐）→ 会引入大量氧气\n\n"
                    "**预防策略：**\n"
                    "1. 封闭转移（Closed Transfer）：发酵罐 → keg 或装瓶桶，全程用 CO₂ 填充和管道连接\n"
                    "2. 装瓶时加抗氧化剂：偏亚硫酸氢钠（SMB）或抗坏血酸（维生素 C）可在装瓶时添加\n"
                    "3. 瓶内酵母清氧：瓶内碳化的酵母在微发酵过程中可以消耗瓶内残余氧气\n"
                    "4. CO₂ 吹扫（Purge）：所有容器在装酒前用 CO₂ 吹扫排空空气\n"
                    "5. 减少不必要的倒罐：每次倒罐都是一次氧化风险\n\n"
                    "干投酒花（Dry Hopping）特别说明：\n"
                    "- 干投会引入酒花中的锰离子，催化氧化反应 → 加剧氧化风险\n"
                    "- 解决方案：在发酵仍然活跃时干投（酵母仍产生 CO₂ 可排出氧）、使用干投管在 CO₂ 保护下投料\n\n"
                    "判断是否氧化：啤酒出现纸板/湿纸味、雪利酒味、颜色变深、酒花香减弱——这些都是氧化的典型信号。氧化一般是不可逆的。"
                ),
            },
        ]

        # 深度知识变体问法映射 —— 每条知识配 15-20 个提问角度
        # 包含：基础改写 / 场景化 / 纠错式 / 诊断计算 / 深度追问
        question_variants = {
            "啤酒糖化时，62°C 和 68°C 糖化温度产生的麦汁有什么不同？为什么会这样？": [
                # 基础改写
                "62°C和68°C糖化有什么区别？对最终啤酒有什么影响？",
                "糖化温度高低如何影响啤酒的发酵度和酒体？",
                "为什么有的啤酒配方要求低温糖化，有的要求高温糖化？",
                "β-淀粉酶和α-淀粉酶在糖化中分别起什么作用？",
                "如果我想酿一款干爽的啤酒，糖化温度应该控制在多少？为什么？",
                "高温糖化和低温糖化对最终比重(FG)有什么影响？",
                # 场景化提问
                "我上次酿 IPA 用了 68°C 糖化，结果 FG 只降到 1.018，酒体太甜了。温度选错了吗？应该怎么调整？",
                "我想酿一款世涛，想要饱满的口感，糖化温度应该怎么选？",
                "如果我想要一款既有酒体又能充分发酵的啤酒，单温糖化不够怎么办？",
                # 纠错式提问
                "有人说「68°C 糖化啤酒更干、酒精度更高」，这个说法对吗？",
                "我用 62°C 糖化了一款淡色艾尔，朋友说我温度太低会导致糖化不完全，他说的有道理吗？",
                "网上有人声称「高温糖化的酒更甜是因为焦糖化了」，这个解释对吗？",
                # 诊断计算型
                "我的 OG 是 1.050，糖化用了 68°C，FG 大概会降到多少？",
                "如果我把糖化温度从 68°C 降到 62°C，同样的配方，FG 会怎么变？",
                "分步糖化 62°C→70°C 和单温 65°C 相比，最终的麦汁糖谱有什么不同？",
            ],
            "糖化时 pH 应该控制在多少？pH 不对会有什么后果？": [
                # 基础改写
                "啤酒糖化的最佳pH是多少？pH过低或过高分别有什么后果？",
                "糖化pH如何影响酶活性和单宁萃取？",
                "如何调整糖化pH？什么时候加磷酸，什么时候加碳酸钙？",
                "为什么深色麦芽糖化pH通常比浅色麦芽低？",
                # 场景化
                "我用 pH 试纸测了糖化麦汁 pH 是 5.9，需要调整吗？怎么调？",
                "酿造深色啤酒时，pH 自然偏低（约 5.0-5.2），这是好事还是坏事？需要干预吗？",
                "我发现同样的配方，夏天糖化 pH 比冬天高，这正常吗？",
                # 纠错式
                "有人告诉我「糖化 pH 无所谓，反正发酵后会降下来」，这种说法对吗？",
                "我用自来水直接糖化没测过 pH，味道一直还行，有必要买 pH 计吗？",
                # 诊断型
                "我酿的啤酒总有一种涩涩的口感，有人说是单宁问题。这和糖化 pH 有关系吗？",
                "啤酒冷浑浊（chill haze）除了蛋白质问题，和糖化 pH 有关系吗？",
            ],
            "啤酒花在煮沸不同阶段添加，对最终啤酒风味的影响机制是什么？": [
                # 基础改写
                "苦味酒花和香气酒花应该在什么时候添加？为什么？",
                "煮沸60分钟、15分钟和干投的酒花各贡献什么？",
                "同样重量的酒花，为什么煮沸时间和添加时间不同效果差这么多？",
                "什么是酒花α-酸的异构化？对IBU有什么影响？",
                "干投酒花为什么不能增加苦度？",
                "如何设计一个IPA的酒花添加方案？",
                # 场景化
                "我想酿一款香气爆炸但苦味不重的 Session IPA，酒花应该怎么加？",
                "如果只有一种西楚啤酒花，怎么通过不同时间段的添加做出层次感？",
                "我试了在熄火后（80°C）浸泡酒花 20 分钟再冷却，这算 whirlpool hop 吗？有什么效果？",
                # 纠错式
                "有人把全部酒花都在 60 分钟加，然后抱怨没有香气，问题出在哪？",
                "说「IBU 越高的啤酒越苦」准确吗？干投会不会增加 IBU？",
                # 诊断型
                "我按照配方加了干投酒花，但成品几乎没有酒花香气，可能是什么原因？",
                "IPA 放了两个月香气明显衰减了，是正常的吗？如何延缓？",
            ],
            "什么是双乙酰（diacetyl）？如何控制和还原双乙酰？": [
                # 基础改写
                "啤酒中黄油味是什么原因？怎么消除？",
                "什么是双乙酰还原（diacetyl rest）？什么时候做？",
                "拉格啤酒的双乙酰控制为什么比艾尔更难？",
                "双乙酰产生的生化途径是什么？",
                "发酵后啤酒有黄油味还能补救吗？",
                # 场景化
                "我酿了一款拉格，发酵 10 天后测 FG 已经稳定，尝了一口有黄油味。下一步怎么办？",
                "我做 diacetyl rest 把温度从 12°C 升到 16°C，升了两天，还需要再等吗？怎么判断够了？",
                "我用的是 Kveik 酵母 35°C 发酵，还需要做 diacetyl rest 吗？",
                # 纠错式
                "有人告诉我「黄油味是因为消毒不干净感染了」，这个说法对吗？",
                "我的艾尔在 20°C 发酵，从来没做过 diacetyl rest 也没出现过黄油味——是不是拉格才需要担心？",
                # 诊断型
                "取样加热到 60°C 后闻到明显的爆米花味，但室温下闻不到。这酒还有救吗？",
                "我每次酿拉格都有轻微黄油味，但工艺都一样，可能是酵母菌株的问题吗？什么酵母产双乙酰少？",
            ],
            "什么是 DMS（二甲基硫）？为什么全麦芽（All Grain）酿造要注意 DMS？": [
                # 基础改写
                "啤酒中的煮玉米味是什么原因？怎么避免？",
                "为什么全麦芽酿造需要煮沸至少60分钟？",
                "皮尔森麦芽为什么容易产生DMS？",
                "麦芽精粉酿造需要担心DMS吗？为什么？",
                "DMS的前体物质SMM是什么？如何在酿造中控制？",
                # 场景化
                "我用 90% 皮尔森麦芽酿了一款德式皮尔森，煮沸 60 分钟还是有一点点玉米味。需要延长到 90 分钟吗？",
                "煮沸结束后我用板式换热器冷却，但降温速度很慢（45 分钟才降到 20°C）。这会加重 DMS 吗？",
                "用麦芽精粉（LME）酿啤酒，说明书说煮沸 15 分钟就行——和全麦芽的 60 分钟要求为什么差这么多？",
                # 纠错式
                "有人说不盖锅盖煮沸可以排 DMS，盖盖也可以——到底哪个对？为什么？",
                "如果主要用慕尼黑麦芽（颜色较深），还需要像皮尔森麦芽那样担心 DMS 吗？",
                # 诊断型
                "我的啤酒有轻微的甜玉米味，但配方里没有玉米辅料。这是 DMS 还是其他异味？怎么区分？",
            ],
            "发酵温度对啤酒风味的影响机制是什么？为什么温度控制这么重要？": [
                # 基础改写
                "发酵温度高了会有什么后果？低了又会怎样？",
                "为什么控温是酿造中最关键的技术？",
                "拉格和艾尔发酵温度差异的背后原理是什么？",
                "高温发酵会产生哪些异味？低温发酵有什么风险？",
                "发酵前段和后段温度策略应该如何调整？",
                # 场景化
                "夏天室温 28°C，没有发酵冰箱。有没有什么酵母能在高温下不出异味？Kveik 行吗？",
                "我想让小麦啤酒的香蕉味更浓一点，应该提高还是降低发酵温度？具体控制在多少？",
                "我买了温控冰箱，发酵前 3 天设定 18°C，第 4 天升到 22°C 做 d-rest 然后冷沉。这个温度曲线合理吗？",
                # 纠错式
                "有人说「发酵温度高一点没关系，多放几周熟成味道就回去了」，对吗？",
                "我用温度贴贴在发酵桶外壁上显示 20°C，但朋友说内部液温可能更高——真的吗？差多少？",
                # 诊断型
                "我的啤酒有强烈的溶剂味（指甲油），应该是发酵温度问题。下次应该把温控设多少？",
                "拉格 12°C 发酵两周，FG 不降了（1.022, OG 1.055）。是温度太低酵母休眠了吗？怎么唤醒？",
            ],
            "为什么酿造拉格啤酒比艾尔啤酒更难、更耗时？": [
                # 基础改写
                "新手为什么建议从艾尔开始而不是拉格？",
                "拉格啤酒难在哪里？需要什么额外设备？",
                "拉格酵母和艾尔酵母的生理差异是什么？",
                "什么是拉格的后熟期（Lagering）？为什么需要？",
                # 场景化
                "我酿了 8 批艾尔都很成功，想挑战拉格。最需要准备的设备是什么？时间上要预留多久？",
                "我只有一个小冰箱能控温到 10°C，够酿拉格吗？后熟期怎么办？",
                "用 34/70 拉格酵母在 18°C（艾尔温度）发酵，还算拉格吗？风味会有什么不同？",
                # 纠错式
                "有人说拉格酵母在 15°C 以上发酵会产生大量酯类变成「伪艾尔」，真的是这样吗？",
                "拉格是不是必须做 diacetyl rest？不做会怎样？",
                # 诊断型
                "我的拉格后熟 3 周了还是有硫味（臭鸡蛋味），是不是坏了？要继续等吗？",
                "拉格装瓶碳化应该在室温还是低温进行？和艾尔有什么不同？",
            ],
            "装瓶时加糖碳化（Bottle Conditioning）的原理和注意事项是什么？": [
                # 基础改写
                "装瓶碳化用多少糖？如何计算priming sugar？",
                "装瓶碳化爆瓶是什么原因？如何避免？",
                "Bottle Conditioning 的原理是什么？",
                "不同啤酒风格的碳化度应该设置为多少？",
                "装瓶碳化需要多长时间？温度有什么要求？",
                # 场景化
                "我的 20L IPA 装瓶时加了 130g 蔗糖溶解后混合。两周后开瓶泡沫适中——这个量对吗？如果想更多气泡怎么办？",
                "装瓶时不小心把 priming sugar 溶液倒洒了一部分，每个瓶里可能不均匀。怎么办？会有危险吗？",
                "我想做一款比利时 Tripel，碳化目标 3.5 vol。普通 330ml 啤酒瓶扛得住吗？需要什么瓶？",
                # 纠错式
                "有人说装瓶碳化可以用蜂蜜代替蔗糖——可以吗？用量怎么换算？",
                "装瓶后放冰箱里碳化可以吗？会不会太慢？",
                # 诊断型
                "装了瓶两周，开了一瓶完全没有气泡。可能是什么原因？酵母都死了吗？还能补救吗？",
                "我的瓶子开盖时像香槟一样喷了一半——这是 gusher infection 还是 priming sugar 算错了？怎么区分？",
            ],
            "啤酒中的酯类（esters）是什么？哪些因素影响酯类的生成？": [
                # 基础改写
                "啤酒的水果香气从哪里来？如何增强？",
                "乙酸异戊酯和乙酸乙酯分别是什么风味？如何控制生成？",
                "为什么比利时啤酒果香浓郁而拉格几乎没有果香？",
                "发酵温度如何影响酯类生成？",
                "酵母菌株对酯类产生的影响有多大？",
                # 场景化
                "我想复刻一款比利时 Tripel 的复杂果香，除了选酵母，发酵工艺上还有什么技巧？",
                "我的 IPA 用了 US-05，朋友说果香不够是因为酵母太「干净」了。换什么酵母能在不产生异味的前提下增加果香？",
                "我用 WLP300 酿小麦啤酒，香蕉味太重掩盖了丁香。怎么降低酯类、提高酚类？",
                # 纠错式
                "有人说「酯类越多啤酒越好喝」，这个说法对吗？什么情况下酯类会变成缺陷？",
                "乙酸乙酯在低浓度是果香，高浓度是溶剂味——阈值大概是多少？怎么判断自己是否超过了？",
                # 诊断型
                "我的啤酒在发酵前两天有浓郁的果香，但装瓶后就变淡了。酯类会随时间消散吗？怎么保留？",
                "同一配方同一酵母，夏天酿的比冬天酿的果香重很多——是因为温度吗？有没有办法在夏天控制酯类？",
            ],
            "如何通过酿造工艺控制啤酒的「口感 (mouthfeel / body)」？": [
                # 基础改写
                "如何让啤酒口感更饱满？有哪些工艺手段？",
                "啤酒的酒体（body）由什么决定？",
                "糊精、蛋白质、甘油分别对啤酒口感有什么贡献？",
                "什么是蛋白质休止？什么时候需要做？",
                "为什么燕麦和小麦能增加啤酒的酒体？",
                "碳化度如何影响啤酒的口感？",
                # 场景化
                "我酿的奶世涛（Milk Stout）加了乳糖，但还是觉得酒体不够厚。还能加什么？燕麦片？",
                "我的 NEIPA 口感水水的，不像商业版那种「果汁感」。是糖化温度问题还是水的氯离子不够？",
                "想做一款极其干爽的美式淡色拉格，但担心太干了像水——怎么在干爽的同时保留一点口感？",
                # 纠错式
                "有人说「加焦糖麦芽能增加酒体」，原理是什么？和乳糖增体的机制一样吗？",
                "「高碳化等于饱满口感」——这个说法对吗？",
                # 诊断型
                "用了 15% 燕麦片但酒体改善不明显——是我加入的方式不对吗？燕麦需要糖化吗？",
                "同样的配方，瓶发酵（bottle conditioned）和 keg 强制碳化，口感会有差别吗？为什么？",
            ],
            # v4 新增：酿造水质
            "酿造水对啤酒风味有多大影响？不同风格的啤酒应该如何调整水质？": [
                "水对啤酒风味真的那么重要吗？占 95% 的成分影响有多大？",
                "酿造 IPA 和世涛的用水要求有什么不同？",
                "硫酸盐和氯离子在啤酒中分别起什么作用？SO₄:Cl 比例怎么选？",
                "RO水（反渗透水）和自来水哪个更适合酿酒？",
                "水质报告中碳酸氢盐（HCO₃⁻）对糖化 pH 有什么影响？",
                # 场景化
                "我一直用自来水酿酒，IPA 总觉得苦味不够锐利。应该加硫酸钙（石膏）吗？加多少？",
                "想做一款 NEIPA，听说需要用高氯低硫的水质——具体 Cl 和 SO₄ 各应该多少？",
                "我的自来水很硬（总硬度 200+），直接酿拉格会有什么问题？",
                # 纠错式
                "有人告诉我「加点食盐（NaCl）可以改善口感」，这是真的吗？",
                # 诊断型
                "不加任何矿物质调整能酿出好啤酒吗？什么情况下水处理是「必须」的？",
            ],
            # v4 新增：酵母管理
            "酵母投放量（pitch rate）和酵母活化有多重要？如何正确管理酵母？": [
                "干酵母需要活化吗？直接撒入麦汁和先复水有什么区别？",
                "液体酵母怎么做 starter？什么情况下必须做？",
                "pitch rate（投放率）不足会导致什么问题？",
                "什么是酵母 lag time？过长意味着什么？",
                "麦汁充氧为什么重要？需要多少溶解氧？",
                # 场景化
                "我用的 Wyeast 液体酵母包装上写 100B cells，20L OG 1.060 直接投够吗？",
                "没有搅拌板怎么做酵母 starter？手动摇晃管用吗？",
                "酵母回收（repitching）安全吗？最多能回用几次？",
                # 纠错式
                "有人说干酵母不需要充氧——真的吗？",
                "酵母 starter 的麦汁浓度配 1.040 可以吗？和主发酵 OG 一样好不好？",
                # 诊断型
                "接种超过 48 小时了水封还没动静，酵母死了吗？怎么办？",
            ],
            # v4 新增：氧化控制
            "啤酒氧化是什么？如何防止酿造过程中的氧化？": [
                "啤酒氧化有什么表现？纸板味是什么引起的？",
                "热端氧化（HSA）和冷端氧化哪个更严重？",
                "装瓶时如何避免氧化？具体怎么操作？",
                "封闭转移（closed transfer）是什么？必须做吗？",
                "干投酒花为什么会加剧氧化？怎么在干投时减少氧气？",
                # 场景化
                "我没有 keg 系统，用虹吸管装瓶——有什么办法减少氧化？",
                "用 bottling bucket 装瓶，酒液从管口飞溅到桶底——这会氧化吗？怎么做才对？",
                "瓶内顶空留多少最合适？太少了会怎样？",
                # 纠错式
                "有人说加点维生素 C（抗坏血酸）可以防止氧化——真的吗？加多少？",
                "发酵罐开盖干投酒花几秒钟就盖上——这样也会氧化吗？",
                # 诊断型
                "我的啤酒放了一个月颜色变深了，酒花香也没了——这就是氧化吗？还能喝吗？",
            ],
        }

        for item in process_knowledge_depth:
            q = item["q"]
            a = item["a"]
            # 先加原始问法
            self.samples.append({
                "instruction": q, "input": "", "output": a, "system": SYSTEM_PROMPT,
            })
            generated += 1
            # 再加变体问法
            variants = question_variants.get(q, [])
            for vq in variants:
                self.samples.append({
                    "instruction": vq, "input": "", "output": a, "system": SYSTEM_PROMPT,
                })
                generated += 1

        print(f"  生成 {generated} 条")

    # ---- 任务5：风格对比与推荐 (10%) ----

    def generate_style_comparison(self, n: int = 1500) -> None:
        """
        v2 修复：风格对比样本，包含数据统计和定性描述。
        加入准确的风格特征知识，防止模型自由发挥导致事实错误。
        """
        print(f"\n[任务5] 生成风格对比与推荐样本 (目标 {n} 条)...")

        generated = 0

        # 风格对比知识库（数据统计 + 定性描述）
        style_comparison_knowledge = [
            {
                "a": "American IPA", "b": "English IPA",
                "description": (
                    "美式IPA和英式IPA虽然都叫IPA，但风味特征有显著区别：\n\n"
                    "**酒花特征：** 美式IPA使用美国培育的酒花品种（如Citra、Cascade、Simcoe），以柑橘、松针和热带水果香气为主，苦味干净直接。"
                    "英式IPA使用传统英国酒花（如Fuggle、East Kent Goldings），以泥土、草药和花香为主，苦味更柔和。\n"
                    "**麦芽骨架：** 美式IPA的麦芽通常保持中性（以淡色2-row为主），让酒花成为主角。"
                    "英式IPA的麦芽骨架更丰富，常含结晶麦芽，带来焦糖甜感和更深的琥珀色泽。\n"
                    "**酵母特征：** 美式IPA使用中性酵母（US-05等），几乎不贡献酯类。"
                    "英式IPA使用英式酵母，产生适中的果香酯类，与酒花的泥土香形成更复杂的交互。\n"
                    "**发酵度和酒体：** 美式IPA发酵度更高、酒体更干爽。英式IPA残糖更高、酒体更圆润。"
                ),
            },
            {
                "a": "American Pale Ale", "b": "American IPA",
                "description": (
                    "APA和美式IPA都是美式酒花主导的风格，核心区别在于强度：\n\n"
                    "**苦度(IBU)：** APA 通常在 30-50 IBU，AIPA 在 40-70 IBU。"
                    "AIPA的苦味更强烈持久。\n"
                    "**酒精度(ABV)：** APA 一般在 4.5-6.2%，AIPA 在 5.5-7.5%。AIPA的酒体更厚重。\n"
                    "**麦芽骨架：** 两者都使用淡色麦芽为主，但AIPA的麦芽用量更高（支撑更高的ABV），有时会添加少量结晶麦芽增加平衡感。\n"
                    "**酒花使用量：** AIPA的酒花用量通常为APA的1.5-2倍，特别是在干投阶段。\n"
                    "**酿造建议：** 如果喜欢AIPA的酒花香但想要更易饮的版本，选择APA。如果想挑战更丰富的风味层次，选AIPA。"
                ),
            },
            {
                "a": "Stout", "b": "Porter",
                "description": (
                    "Stout（世涛）和Porter（波特）是两种经典的深色啤酒，历史上有渊源但风味特征不同：\n\n"
                    "**核心原料差异：** Stout（尤其是干世涛）使用未经发芽的烘烤大麦（Roasted Barley），"
                    "贡献了标志性的干爽咖啡苦味和深黑色泽。Porter则主要使用深色麦芽（巧克力麦芽、黑麦芽、结晶麦芽），"
                    "烘烤特征更偏向巧克力而非纯咖啡。\n"
                    "**风味特征：** Stout更强调咖啡般的干爽烘烤苦味和深色风味，通常没有明显的焦糖甜感。"
                    "Porter更注重麦芽的层次感——巧克力、焦糖、坚果，苦味更柔和。\n"
                    "**口感：** Stout通常酒体从中等到饱满，但干世涛（如Guinness风格）由于使用了烘烤大麦，反而口感偏干。"
                    "Porter的酒体一般更圆润顺滑。\n"
                    "**补充说明：** 现代精酿中两者的界限已模糊——一些美国精酿厂的「Porter」可能比爱尔兰的「Stout」烘烤感更强。酿造者的意图比风格标签更重要。"
                ),
            },
            {
                "a": "German Pilsner", "b": "Czech Pilsner",
                "description": (
                    "德式皮尔森和捷克皮尔森虽然同属淡色拉格，但风味特征差异明显：\n\n"
                    "**酒花特征：** 德式皮尔森使用德国贵族酒花（如Hallertau、Tettnang），苦味干净、草药香气。"
                    "捷克皮尔森必须使用萨兹酒花（Saaz），贡献柔和而持久的辛香/草药苦味。\n"
                    "**麦芽：** 两者都使用皮尔森麦芽，但捷克皮尔森的麦芽风味更浓郁（部分归因于捷克软水的矿物平衡）。"
                    "德式皮尔森更干爽，麦芽甜感更低。\n"
                    "**苦度：** 德式皮尔森约 22-40 IBU，苦味感知更直接。捷克皮尔森约 30-45 IBU，但因水质的柔软特质，苦味感知更圆润。\n"
                    "**颜色与酒体：** 德式皮尔森通常颜色更浅（2-5 SRM），酒体更轻。捷克皮尔森颜色稍深（3.5-6 SRM），酒体略饱满。"
                ),
            },
            {
                "a": "Hefeweizen", "b": "Belgian Witbier",
                "description": (
                    "德式小麦啤酒和比利时白啤虽然都使用小麦且有浑浊外观，但风味完全不同：\n\n"
                    "**酵母风味：** Hefeweizen的酵母产生标志性的香蕉（乙酸异戊酯）和丁香（4-VG）风味，"
                    "这两种风味构成其核心特征。Belgian Witbier使用比利时酵母，产生更复杂的果香和辛香（酚类），"
                    "但没有Hefeweizen那种强烈的香蕉味。\n"
                    "**额外香料：** Belgian Witbier通常添加芫荽籽（coriander）和苦橙皮（Curacao orange peel），"
                    "提供辛香和柑橘调。Hefeweizen不加任何香料，所有风味来自酵母和麦芽。\n"
                    "**麦芽：** Hefeweizen使用大麦麦芽 + 小麦芽（通常 50:50）。"
                    "Belgian Witbier使用大麦 + 未发芽小麦（unmalted wheat）+ 燕麦，带来更柔滑的口感。\n"
                    "**苦度：** Hefeweizen IBU 极低（8-15），酒花几乎不可感知。Witbier IBU 稍高（8-20），且有芫荽和橙皮的辛香感。"
                ),
            },
        ]

        # 生成风格对比样本（含数据统计 + 定性描述）
        for entry in style_comparison_knowledge:
            if generated >= n:
                break
            style_a, style_b = entry["a"], entry["b"]
            stats_a = self.style_stats.get(style_a, {})
            stats_b = self.style_stats.get(style_b, {})

            questions = [
                f"{style_a}和{style_b}有什么区别？",
                f"{style_a}与{style_b}的核心差异是什么？",
                f"对比一下{style_a}和{style_b}。",
            ]

            answer = f"{style_a}与{style_b}的区别分析：\n\n{entry['description']}"
            if stats_a and stats_b:
                answer += f"\n\n**补充数据统计（来自配方数据库）：**\n"
                if stats_a.get("avg_abv") and stats_b.get("avg_abv"):
                    answer += f"- ABV：{style_a} {round(stats_a['avg_abv'],1)}% vs {style_b} {round(stats_b['avg_abv'],1)}%\n"
                if stats_a.get("avg_ibu") and stats_b.get("avg_ibu"):
                    answer += f"- IBU：{style_a} {round(stats_a['avg_ibu'])} vs {style_b} {round(stats_b['avg_ibu'])}\n"
                if stats_a.get("avg_srm") and stats_b.get("avg_srm"):
                    answer += f"- SRM：{style_a} {round(stats_a['avg_srm'],1)} vs {style_b} {round(stats_b['avg_srm'],1)}\n"
                if stats_a.get("count") and stats_b.get("count"):
                    answer += f"- 数据库配方数：{style_a} {stats_a['count']} 款 vs {style_b} {stats_b['count']} 款\n"

            self.samples.append({
                "instruction": random.choice(questions),
                "input": "",
                "output": answer,
                "system": SYSTEM_PROMPT,
            })
            generated += 1

        # 风格推荐（修复格式问题）
        recommendation_templates = [
            {
                "condition": "IBU 30-45, ABV 5-6%, 清爽型",
                "styles": ["American Pale Ale", "English Bitter", "Kölsch"],
            },
            {
                "condition": "IBU 50-70, ABV 6-8%, 浓郁酒花香",
                "styles": ["American IPA", "Imperial IPA", "New England IPA"],
            },
            {
                "condition": "IBU 20-35, ABV 4-5%, 麦香为主",
                "styles": ["Munich Helles", "Vienna Lager", "Märzen"],
            },
            {
                "condition": "IBU 15-25, ABV 4.5-5.5%, 带有果香和辛香",
                "styles": ["Belgian Witbier", "Hefeweizen", "Saison"],
            },
            {
                "condition": "IBU 30-50, ABV 5-8%, 深色烘烤风味",
                "styles": ["Stout", "Porter", "Schwarzbier"],
            },
        ]

        for item in recommendation_templates:
            if generated >= n:
                break

            condition = item["condition"]
            rec_styles = item["styles"]

            # 构建清晰格式的推荐
            details = []
            for s in rec_styles:
                st = self.style_stats.get(s, {})
                if st:
                    line = f"- **{s}**："
                    parts_list = []
                    if st.get("avg_abv"):
                        parts_list.append(f"ABV约{round(st['avg_abv'],1)}%")
                    if st.get("avg_ibu"):
                        parts_list.append(f"IBU约{round(st['avg_ibu'])}")
                    line += "，".join(parts_list) if parts_list else "数据不足"
                    details.append(line)

            if details:
                question = f"我想酿一款{condition}的啤酒，推荐什么风格？"
                answer = (
                    f"根据你的需求（{condition}），推荐以下风格：\n\n"
                    + "\n".join(details)
                    + "\n\n以上推荐基于配方数据库中的风格统计数据。建议从中选择你最感兴趣的风格，"
                    "我可以进一步为你提供具体的配方设计参考。"
                )
                self.samples.append({
                    "instruction": question,
                    "input": "",
                    "output": answer,
                    "system": SYSTEM_PROMPT,
                })
                generated += 1

        print(f"  生成 {generated} 条")

    # ---- 任务6：配方生成 (10%) ----

    def generate_recipe_creation(self, n: int = 1500) -> None:
        """
        生成配方创建/设计类样本。
        基于风格统计信息生成"推荐配方"。
        """
        print(f"\n[任务6] 生成配方设计样本 (目标 {n} 条)...")

        generated = 0

        # 选择数据充足的风格
        well_populated = [
            (s, st) for s, st in self.style_stats.items()
            if st.get("count", 0) >= 20
        ]
        random.shuffle(well_populated)

        for style, stats in well_populated:
            if generated >= n:
                break

            # 找该风格中质量最高的一个参考配方
            style_recipes = self.recipes[self.recipes["啤酒风格"] == style]
            if "_quality_score" in style_recipes.columns:
                style_recipes = style_recipes.sort_values("_quality_score", ascending=False)

            ref_row = style_recipes.iloc[0] if len(style_recipes) > 0 else None

            question = f"请为我设计一款{style}的配方，批次20L。"

            answer_parts = [f"基于数据库中 {stats['count']} 款{style}配方分析，推荐如下配方：\n"]

            # 参数
            answer_parts.append("**目标参数：**")
            if stats.get("avg_og"):
                answer_parts.append(f"- 初始比重(OG)：约 {stats['avg_og']}")
            if stats.get("avg_fg"):
                answer_parts.append(f"- 最终比重(FG)：约 {stats['avg_fg']}")
            if stats.get("avg_abv"):
                answer_parts.append(f"- 酒精度(ABV)：约 {stats['avg_abv']}%")
            if stats.get("avg_ibu"):
                answer_parts.append(f"- 苦度(IBU)：约 {round(stats['avg_ibu'])}")
            if stats.get("avg_srm"):
                answer_parts.append(f"- 色度(SRM)：约 {stats['avg_srm']}")

            # 麦芽推荐（合理归一化的百分比，总和≈100%）
            top_malts = stats.get("top_malts", [])
            if top_malts:
                answer_parts.append(f"\n**推荐麦芽配方：**")
                n_malts = min(len(top_malts), 5)
                # 根据麦芽数量分配合理的百分比（基础麦芽占主体，特种麦芽递减）
                if n_malts == 1:
                    ratios = [100]
                elif n_malts == 2:
                    ratios = [78, 22]
                elif n_malts == 3:
                    ratios = [72, 18, 10]
                elif n_malts == 4:
                    ratios = [68, 16, 10, 6]
                else:
                    ratios = [65, 15, 10, 6, 4]
                for i, malt in enumerate(top_malts[:n_malts]):
                    answer_parts.append(f"- {malt}：约{ratios[i]}%")

            # 啤酒花推荐
            top_hops = stats.get("top_hops", [])
            if top_hops:
                answer_parts.append(f"\n**推荐啤酒花方案：**")
                timings = ["煮沸60分钟", "煮沸15分钟", "干投", "煮沸5分钟", "干投"]
                for i, hop in enumerate(top_hops[:4]):
                    t = timings[i % len(timings)]
                    answer_parts.append(f"- {hop}：{t}")

            # 酵母推荐
            top_yeast = stats.get("top_yeast", [])
            if top_yeast:
                answer_parts.append(f"\n**推荐酵母：** {top_yeast[0]}")

            # 添加酿造建议
            if ref_row is not None and pd.notna(ref_row.get("主发酵温度")):
                ferment_temp = ref_row["主发酵温度"]
                answer_parts.append(f"\n**酿造建议：**")
                answer_parts.append(f"- 主发酵温度控制在 {ferment_temp}°C 左右")
            if ref_row is not None and pd.notna(ref_row.get("煮沸时间(分钟)")):
                answer_parts.append(f"- 煮沸时间约 {int(ref_row['煮沸时间(分钟)'])} 分钟")

            answer_parts.append("\n以上为基于数据统计的参考配方，具体参数可根据个人口味和设备条件调整。")

            answer = "\n".join(answer_parts)

            self.samples.append({
                "instruction": question,
                "input": "",
                "output": answer,
                "system": SYSTEM_PROMPT,
            })
            generated += 1

        print(f"  生成 {generated} 条")

    # ---- 任务7：安全与质量控制 (5%) ----

    def generate_safety_qa(self, n: int = 800) -> None:
        """
        v2 重写 —— 酿造安全与质量控制问答样本。
        新增"反幻觉"样本：教模型在不确定时拒答，在知识边界清晰时表明信息来源。
        """
        print(f"\n[任务7] 生成安全与质控样本 (目标 {n} 条)...")

        safety_qa_pairs = [
            {
                "q": "家酿啤酒最重要的卫生注意事项是什么？",
                "a": (
                    "家酿啤酒的卫生和消毒是酿造成功的关键因素。以下是核心注意事项：\n\n"
                    "1. **全面消毒：** 所有接触冷却后麦汁和啤酒的设备（发酵罐、水封、转移管、装瓶设备等）必须彻底清洗和消毒。推荐使用 Star San 等食品级无冲洗消毒剂。\n"
                    "2. **煮沸后的无菌操作：** 麦汁煮沸结束后，所有接触都必须使用已消毒的设备。任何未经消毒的物品接触冷却后的麦汁都可能导致染菌。\n"
                    "3. **酵母管理：** 使用新鲜、活性充足的酵母。酵母接种时确保环境清洁。\n"
                    "4. **发酵环境：** 发酵罐水封中保持消毒液或中性酒精，防止空气回流带入杂菌。\n"
                    "5. **清洁 ≠ 消毒：** 清洗（去除可见污垢）和消毒（杀灭微生物）是两个独立步骤，都必须完成。\n\n"
                    "酿造界有句话：好的酿造师首先是好的清洁工。"
                ),
            },
            {
                "q": "自酿啤酒出现异味可能是什么原因？如何避免？",
                "a": (
                    "自酿啤酒常见异味及原因分析：\n\n"
                    "- **酸味/醋味：** 通常是醋酸菌或乳酸菌感染导致。原因：消毒不彻底、发酵温度过高、设备清洁不到位。避免方法：严格执行消毒流程，控制发酵温度，麦汁冷却后避免暴露在空气中。\n"
                    "- **黄油味（双乙酰）：** 发酵初期正常产物，但如果持续存在说明发酵不充分或过早降温。避免方法：发酵末期适当升温做双乙酰还原（diacetyl rest），确保发酵完全后再装瓶。\n"
                    "- **青苹果味（乙醛）：** 发酵不充分的中间产物。避免方法：不要过早装瓶，确保发酵完成（连续两天 FG 不变）后再进行下一步。\n"
                    "- **溶剂味/指甲油味（高级醇）：** 发酵温度过高导致。避免方法：严格控制发酵温度在酵母推荐范围（艾尔 18-22°C，拉格 7-13°C）。\n"
                    "- **硫磺味：** 拉格啤酒发酵中常见，通常会自然消散。如果持续存在，可能是酵母营养不足或发酵温度问题导致硫化氢未能充分挥发。\n"
                    "- **纸板味/氧化味：** 装瓶或转移过程中麦汁/啤酒接触过多氧气产生反式-2-壬烯醛。避免方法：减少不必要的倒罐，装瓶时尽量减少酒液飞溅。\n"
                    "- **煮玉米味（DMS）：** 煮沸时间不足或冷却过慢。避免方法：煮沸至少 60 分钟且需滚沸，煮沸后快速冷却麦汁。\n\n"
                    "最重要的原则：记录每次酿造的参数（温度、时间、配方），出问题时可以追溯排查原因。"
                ),
            },
            {
                "q": "酿造啤酒时如何安全操作？有哪些需要注意的危险？",
                "a": (
                    "啤酒酿造中的安全注意事项：\n\n"
                    "1. **热液体烫伤：** 煮沸的麦汁温度接近 100°C，操作时穿戴防护手套和围裙。转移热液体时保持稳定，避免溅出。\n"
                    "2. **玻璃器皿安全：** 玻璃发酵罐在加压时可��爆炸。确保使用耐压容器，不过度碳化。定期检查玻璃器具是否有裂纹。\n"
                    "3. **发酵压力安全：** 装瓶时计算正确的 priming sugar 用量。过量糖分导致瓶内压力过高可能引起爆瓶——这是家酿中最严重的安全事故。使用 priming sugar 计算器精确计算。\n"
                    "4. **化学品安全：** 消毒剂（如 Star San）需按比例稀释使用，原液对皮肤有刺激性。保存时远离食品和儿童。\n"
                    "5. **重物搬运：** 20L 麦汁 + 设备总重可能超过 25kg，搬运时注意姿势，必要时寻求帮助。\n"
                    "6. **CO₂ 安全：** 发酵产生大量 CO₂，密闭空间内可能造成缺氧。确保发酵区域通风。\n\n"
                    "酿造是安全的爱好，只要遵守基本的安全规范，就可以放心享受酿造的乐趣。"
                ),
            },
            {
                "q": "第一次酿造啤酒，推荐什么风格？需要哪些基础设备？",
                "a": (
                    "对于首次酿造啤酒的爱好者，建议从简单、容错性高的风格开始：\n\n"
                    "**推荐风格：**\n"
                    "- American Pale Ale：原料简单，酒花风味明显，容错性好\n"
                    "- Brown Ale：麦芽风味丰富，工艺不完美也能好喝\n"
                    "- Hefeweizen：无需精确控温设备，酵母风味特征明显\n\n"
                    "**基础设备清单（入门级，预算约 1000-2000 元）：**\n"
                    "1. 发酵桶（20-30L 食品级塑料桶）+ 水封\n"
                    "2. 糖化/煮沸锅（20L 以上不锈钢锅）\n"
                    "3. 温度计（数显探针式）\n"
                    "4. 比重计 + 量筒\n"
                    "5. 消毒剂（Star San 或同类食品级无冲洗型）\n"
                    "6. 虹吸管/装瓶管\n"
                    "7. 玻璃瓶 + 压盖器 + 瓶盖（或可重复使用的翻转盖瓶）\n"
                    "8. 过滤袋（如果用 BIAB 方法）\n"
                    "9. 搅拌勺（不锈钢或食品级塑料）\n"
                    "10. 冷却方式（盘管冷却器或冰浴）\n\n"
                    "建议从麦芽精粉（Extract）或 BIAB 方法开始，这两种方法设备需求少、操作简单，成功率高。"
                ),
            },
            {
                "q": "喝了自己酿的啤酒头疼是怎么回事？",
                "a": (
                    "自酿啤酒导致头疼的常见原因：\n\n"
                    "1. **高级醇（杂醇油/Fusel Alcohols）：** 这是最常见的罪魁祸首。发酵温度过高（超过酵母推荐上限）会产生过量高级醇（异戊醇、异丁醇等），它们比乙醇更容易导致头疼和宿醉感。控制发酵温度在酵母推荐范围是预防关键。\n"
                    "2. **乙醛残留：** 发酵不充分或装瓶过早会导致乙醛未充分转化为乙醇。确保发酵完成（连续两天 FG 不变）后再装瓶。\n"
                    "3. **杂菌代谢产物：** 消毒不彻底导致杂菌感染，异常代谢产物可能导致身体不适。严格执行消毒流程。\n"
                    "4. **单宁过量：** 糖化温度过高（>76°C）或 pH 过高（>6.0）会过度萃取麦壳中的单宁，可能导致涩味和不适感。\n\n"
                    "预防措施：严格控制发酵温度、确保充分发酵、严格消毒、合理控制糖化参数。\n\n"
                    "如果你持续遇到这个问题，建议记录每次酿造的发酵温度曲线和配方参数以便追溯原因。如症状严重请咨询医生。"
                ),
            },
            # ===== v2 新增：反幻觉样本 =====
            {
                "q": "我的啤酒 FG 是 1.014，这个值正常吗？",
                "a": (
                    "FG 1.014 是否正常取决于你的配方和酿造目标。\n\n"
                    "一般来说：\n"
                    "- 干爽型啤酒（如美式淡色艾尔、拉格）：FG 1.008-1.012\n"
                    "- 中等酒体（如英式苦啤、IPA）：FG 1.010-1.016\n"
                    "- 饱满型啤酒（如世涛、波特）：FG 1.014-1.022\n"
                    "- 小麦啤酒：FG 1.008-1.014\n\n"
                    "判断 FG 是否正常的标准不是绝对数字，而是：\n"
                    "1. 与你的配方预期 FG 是否一致（参考配方设计目标）\n"
                    "2. 连续两天测量 FG 是否不再下降（说明发酵已完成）\n"
                    "3. 初始比重（OG）和 FG 的比例是否合理（表观发酵度 = (OG-FG)/OG × 100%）\n\n"
                    "我无法仅凭 FG 1.014 判断是否正常，因为不知道你的 OG、酵母菌株、糖化温度和配方风格。如果能提供这些信息，我可以帮你更准确地分析。"
                ),
            },
            {
                "q": "我的啤酒 XXX 风格应该用多少度发酵？",
                "a": (
                    "发酵温度取决于你使用的酵母菌株，不取决于啤酒风格本身。\n\n"
                    "正确的做法是：\n"
                    "1. 先确定你要酿的啤酒风格\n"
                    "2. 选择适合该风格的酵母菌株\n"
                    "3. 查看该酵母菌株的推荐发酵温度范围（包装上都会标注）\n"
                    "4. 在推荐范围内，前段控制在下限附近（减少高级醇），末段可适当升温做双乙酰还原\n\n"
                    "如果你告诉我具体使用哪款酵母，我可以帮你确认推荐的发酵温度。不同厂商的同风格酵母温度要求可能有差异，所以请以你手头酵母的说明为准。"
                ),
            },
            {
                "q": "我的啤酒 IBU 应该是多少才合适？",
                "a": (
                    "IBU 的'合适'范围完全取决于你目标啤酒风格的预期。\n\n"
                    "各风格典型 IBU 范围（基于 BJCP 指南）：\n"
                    "- American Light Lager：8-12 IBU\n"
                    "- German Pils：22-40 IBU\n"
                    "- American Pale Ale：30-50 IBU\n"
                    "- American IPA：40-70 IBU\n"
                    "- Imperial IPA：60-120 IBU\n"
                    "- Stout：25-60 IBU（取决于子风格）\n\n"
                    "但请注意：\n"
                    "1. IBU 数字不等于感知苦度——麦芽甜度、碳化度、发酵度都会调节苦味感知\n"
                    "2. 同样的 IBU，在浅色干爽啤酒中比深色饱满啤酒中感知更苦\n"
                    "3. 根据 Nature Communications 2024 年的研究，酯类（如果香成分）和蛋白质含量都会影响消费者对苦度的主观评价\n\n"
                    "我无法仅凭'IBU 应该是多少'来回答——需要知道你的目标风格和配方才能给出有意义的参考范围。"
                ),
            },
            {
                "q": "我的配方里某种原料可以用 XX 替代吗？用量要调整多少？",
                "a": (
                    "原料替代是酿造中常见的问题，但替代方案取决于多种因素，我无法给出一个通用的替代比例。\n\n"
                    "一般来说，评估替代方案需要考虑：\n"
                    "1. **替代原料的功能角色：** 是基础麦芽（提供可发酵糖）？特种麦芽（提供颜色和风味）？还是啤酒花（提供苦味或香气）？\n"
                    "2. **关键参数的匹配：** 如啤酒花的 α-酸含量（影响 IBU）、麦芽的色度（影响 SRM）和糖化力（影响发酵度）\n"
                    "3. **风味特征的差异：** 替代原料会带来不同的风味，需要判断是否可接受\n\n"
                    "我没有你具体配方和替代原料的完整参数，因此无法精确计算替代用量。建议：\n"
                    "- 使用配方软件（如 BeerSmith、Brewfather）输入替代原料，让软件根据目标参数自动计算调整量\n"
                    "- 或者告诉我具体的配方、替代原料和目标参数，我可以帮你分析可选的替代思路"
                ),
            },
            {
                "q": "啤酒发酵多少天可以装瓶？",
                "a": (
                    "发酵天数不是装瓶的判断标准——发酵完成与否的唯一可靠标准是比重（FG）读数。\n\n"
                    "**正确的判断方法：**\n"
                    "连续两天测量比重，如果读数不再下降（变化 < 0.001），说明发酵已完成，可以装瓶。\n\n"
                    "**为什么不能用天���判断？**\n"
                    "- 艾尔啤酒通常 7-14 天完成主发酵，但低温环境下可能需要更久\n"
                    "- 拉格啤酒通常需要 2-4 周\n"
                    "- 同样的配方，酵母活性、发酵温度、麦汁营养的不同都会显著影响发酵速度\n"
                    "- 高 OG 啤酒（>1.070）发酵时间成倍增加\n\n"
                    "**过早装瓶的风险——这是家酿中最危险的操作失误之一：**\n"
                    "发酵未完成就装瓶 → 瓶中继续发酵产生 CO₂ → 瓶内压力不可控 → 轻则喷涌，重则爆瓶（玻璃碎片危险）\n\n"
                    "所以请务必：用比重计测量，不要用日历判断。"
                ),
            },
            {
                "q": "我的啤酒出糖效率很低怎么办？正常出糖效率应该是多少？",
                "a": (
                    "出糖效率（Mash Efficiency）因酿造方法和设备而异，没有一个绝对的'正常值'：\n\n"
                    "**不同方法的典型效率范围：**\n"
                    "- BIAB（袋中糖化）：60-75%\n"
                    "- 批式飞洗（Batch Sparge）：70-80%\n"
                    "- 连续飞洗（Fly Sparge）：75-90%\n"
                    "- 商业酿造系统：85-98%\n\n"
                    "**效率偏低的常见原因及排查方向：**\n"
                    "1. **麦芽粉碎度不够：** 粉碎太粗 → 水无法充分接触淀粉 → 糖化不完全\n"
                    "2. **糖化温度控制不准：** 温度计不准确或温度分布不均 → 实际温度偏离目标\n"
                    "3. **糖化时间不足：** 至少 60 分钟，高辅料配方可能需要 90 分钟\n"
                    "4. **pH 不在最佳范围：** pH 5.2-5.6 是淀粉酶活性最佳区间\n"
                    "5. **水料比不合适：** 一般 2.5-3.5 L 水/kg 麦芽\n"
                    "6. **洗糟不充分：** 洗糟水流速过快或水量不足\n\n"
                    "如果你的效率在 65% 以上，对家酿来说就是正常的，不需要过度追求高效率。\n\n"
                    "我无法仅凭'效率很低'确定具体原因——需要知道你使用的酿造方法、设备和水质才能进一步帮你排查。"
                ),
            },
            # ===== v2 继续扩充反幻觉/安全样本 =====
            {
                "q": "我的啤酒发酵了 3 天水封就不冒泡了，是不是坏了？",
                "a": (
                    "水封不冒泡不等于发酵停止或啤酒坏了。\n\n"
                    "可能原因：\n"
                    "1. **发酵已完成：** 主发酵在 3-5 天内快速完成是可能的（尤其高温发酵的艾尔），之后 CO₂ 产生速度减缓到水封可见阈值以下\n"
                    "2. **密封不严：** 发酵桶盖子或水封接口漏气，CO₂ 从缝隙逸出而非经过水封\n"
                    "3. **温度骤降：** 环境温度下降导致发酵速度减慢\n\n"
                    "判断发酵状态的唯一可靠方法是测量比重——连续两天 FG 不变说明发酵完成。不要仅凭水封活动判断！"
                ),
            },
            {
                "q": "我的啤酒初始比重(OG)是 1.090，这个值正常吗？",
                "a": (
                    "OG 1.090 是否正常取决于你的目标啤酒风格。\n\n"
                    "各风格典型 OG 范围：\n"
                    "- 淡色拉格/科隆：1.040-1.050\n"
                    "- 淡色艾尔/IPA：1.050-1.070\n"
                    "- 双倍 IPA/帝国世涛：1.070-1.100+\n\n"
                    "OG 1.090 属于高比重啤酒范围。如果是帝国世涛或大麦酒是正常的。\n"
                    "如果是普通淡色艾尔却达到了 1.090，可能原因：配方麦芽量偏高或水量计算有误。\n"
                    "告诉我你的目标风格和批次容量，我可以帮你判断。"
                ),
            },
            {
                "q": "家酿啤酒如何判断是否安全饮用？",
                "a": (
                    "判断自酿啤酒是否安全饮用的几个标准：\n\n"
                    "1. **外观：** 正常啤酒清澈或均匀浑浊。液面出现白色菌膜、丝状物且有异味则可能感染\n"
                    "2. **气味：** 正常啤酒有麦芽和酒花香气。有酸臭味、腐败味、溶剂味请勿饮用\n"
                    "3. **口感：** 不正常过酸（非配方设计）、苦味异常或有金属味应丢弃\n"
                    "4. **瓶压：** 开瓶过度喷涌（gushing）可能杂菌感染过度发酵——不建议饮用\n\n"
                    "自酿啤酒经煮沸消毒和酒精发酵，卫生操作规范的情况下是安全饮用的。对安全性有疑虑时，最安全的选择是丢弃——健康永远比一桶酒重要。"
                ),
            },
            {
                "q": "我可以把啤酒配方中的麦芽用量减半来降低酒精度吗？",
                "a": (
                    "简单将麦芽减半不是正确的降酒精方法，会破坏配方整体平衡。\n\n"
                    "问题：麦芽减半 → OG 降低（ABV 降低 OK），但同时酒体变薄、颜色变浅、麦芽特征减弱\n"
                    "正确的做法：\n"
                    "1. 使用配方软件整体缩放配方，保持各原料比例一致\n"
                    "2. 或者直接选择目标 ABV 范围内的配方——数据库中有 4 万+ 配方覆盖几乎所有 ABV 区间\n"
                    "告诉我目标 ABV 和喜欢的风格，我可以帮你找到匹配的配方。"
                ),
            },
            {
                "q": "啤酒酿造中哪些步骤最容易出错？如何避免？",
                "a": (
                    "家酿啤酒最容易出错的环节：\n\n"
                    "1. **消毒不彻底（最常见）：** 任何接触冷却后麦汁的物品都必须消毒，用 Star San 等无冲洗消毒剂\n"
                    "2. **发酵温度失控：** 室温不等于液温——发酵产热可使液温比环境高 2-5°C\n"
                    "3. **过早装瓶（最危险）：** 仅凭时间判断 → 瓶内压力失控 → 爆瓶。务必用比重计确认 FG 稳定\n"
                    "4. **Priming Sugar 计算错误：** 加糖过多爆瓶，过少没气泡。使用在线计算器\n"
                    "5. **糖化温度不准：** 温度计不校准。建议两支温度计交叉验证\n"
                    "6. **氧化：** 装瓶飞溅 → 纸板味。装瓶管口始终在液面以下\n\n"
                    "每批酿造做好记录——出了问题才能追溯排查。"
                ),
            },
            {
                "q": "我的啤酒发酵温度不小心升到了 26°C 怎么办？",
                "a": (
                    "26°C 对大多数艾尔酵母偏高，具体影响取决于持续时间和酵母菌株：\n\n"
                    "可能影响：高级醇增加（溶剂味/头疼风险）、酯类增加（果香可能过重）\n\n"
                    "处理方法：\n"
                    "1. 尽快降温到酵母推荐范围\n"
                    "2. 发酵完成后先尝再决定是否装瓶——风味可接受就继续\n"
                    "3. 装瓶后适当延长熟成时间，高级醇会随时间部分消散\n\n"
                    "先尝后判，不要直接倒掉。不同酵母对高温耐受性差异很大。"
                ),
            },
        ]

        for item in safety_qa_pairs:
            self.samples.append({
                "instruction": item["q"],
                "input": "",
                "output": item["a"],
                "system": SYSTEM_PROMPT,
            })

        print(f"  生成 {len(safety_qa_pairs)} 条")

    # ---- 批量生成 ----

    def generate_all(self) -> List[Dict]:
        """v4：工艺知识大幅增强（13 个深度主题 × ~15 变体 ≈ 170 条）+ 新增水质/酵母/氧化主题"""
        self.generate_full_recipe_queries(n=5000)
        self.generate_parameter_qa(n=2500)
        self.generate_ingredient_knowledge(n=2000)
        self.generate_process_qa(n=3500)            # 实际生成 ~670（500 风格 + ~170 深度知识）
        self.generate_style_comparison(n=1000)      # 实际生成 ~20（5 组对比 + 5 组推荐）
        self.generate_recipe_creation(n=1000)
        self.generate_safety_qa(n=800)              # 实际生成 17
        return self.samples


# ==============================================================
# 后处理与导出
# ==============================================================

def shuffle_and_split(
    samples: List[Dict], ratios: Dict[str, float]
) -> Dict[str, List[Dict]]:
    """
    打乱样本并按比例分割为训练/验证/测试集。

    参数:
        samples: 所有训练样本列表
        ratios: 分割比例，如 {"train": 0.85, "val": 0.10, "test": 0.05}

    返回:
        {"train": [...], "val": [...], "test": [...]}
    """
    random.shuffle(samples)
    n = len(samples)

    train_end = int(n * ratios["train"])
    val_end = train_end + int(n * ratios["val"])

    return {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:],
    }


def export_samples(splits: Dict[str, List[Dict]], output_dir: str) -> None:
    """
    将训练样本导出为 JSON 文件。

    输出两种格式：
      - Alpaca 格式（instruction, input, output, system）
      - ShareGPT 格式（conversations）

    参数:
        splits: {"train": [...], "val": [...], "test": [...]}
        output_dir: 输出目录路径
    """
    os.makedirs(output_dir, exist_ok=True)

    for split_name, samples in splits.items():
        # Alpaca 格式
        alpaca_path = os.path.join(output_dir, f"beer_{split_name}.json")
        with open(alpaca_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        size_mb = os.path.getsize(alpaca_path) / 1024 / 1024
        print(f"  ✓ {split_name}: {len(samples):,} 条 → {os.path.basename(alpaca_path)} ({size_mb:.1f} MB)")

        # ShareGPT 格式
        sharegpt_samples = []
        for s in samples:
            conv = []
            if s.get("system"):
                conv.append({"role": "system", "content": s["system"]})
            user_content = s["instruction"]
            if s.get("input"):
                user_content += "\n" + s["input"]
            conv.append({"role": "user", "content": user_content})
            conv.append({"role": "assistant", "content": s["output"]})
            sharegpt_samples.append({"conversations": conv})

        sharegpt_path = os.path.join(output_dir, f"beer_{split_name}_sharegpt.json")
        with open(sharegpt_path, "w", encoding="utf-8") as f:
            json.dump(sharegpt_samples, f, ensure_ascii=False, indent=2)
        print(f"             → {os.path.basename(sharegpt_path)} (ShareGPT 格式)")

    # 输出统计
    total = sum(len(v) for v in splits.values())
    print(f"\n  总计: {total:,} 条训练样本")
    print(f"  训练集: {len(splits['train']):,} ({len(splits['train'])/total*100:.1f}%)")
    print(f"  验证集: {len(splits['val']):,} ({len(splits['val'])/total*100:.1f}%)")
    print(f"  测试集: {len(splits['test']):,} ({len(splits['test'])/total*100:.1f}%)")


def main() -> None:
    """主流程"""
    print("=" * 60)
    print("  BeerLLM 训练数据生成")
    print("=" * 60)

    ensure_output_dirs()

    # ---- 步骤1：加载清洗数据 ----
    print("\n【步骤 1/4】加载清洗数据")
    all_recipes, quality_recipes, steps, ingredients = load_clean_data()

    # ---- 步骤2：采样高质量配方用于训练数据生成 ----
    print("\n【步骤 2/4】采样高质量配方")
    sampled_recipes, filt_steps, filt_ingredients = filter_quality_data(
        quality_recipes, steps, ingredients, max_recipes=10000
    )

    # ---- 步骤3：计算风格统计 ----
    print("\n【步骤 3/4】计算风格统计")
    style_stats = compute_style_stats(sampled_recipes, filt_ingredients)

    # ---- 步骤4：生成训练样本 ----
    print("\n【步骤 4/4】生成训练样本 (v2 增强版)")
    generator = TrainingDataGenerator(
        recipes=sampled_recipes,
        steps=filt_steps,
        ingredients=filt_ingredients,
        style_stats=style_stats,
        full_ingredients=ingredients,  # v2: 传入全量原料数据，用于全局统计
    )
    samples = generator.generate_all()
    print(f"\n  总计生成 {len(samples):,} 条训练样本")

    # ---- 分割与导出 ----
    print("\n=== 分割与导出 ===")
    splits = shuffle_and_split(samples, SPLIT_RATIOS)
    export_samples(splits, TRAINING_DIR)

    # ---- 输出数据卡片信息（供 LLaMA-Factory dataset_info.json 使用） ----
    print("\n=== LLaMA-Factory 配置信息 ===")
    print("""
在 LLaMA-Factory 的 data/dataset_info.json 中添加：

{
  "beer_train": {
    "file_name": "beer_train.json",
    "formatting": "alpaca",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output",
      "system": "system"
    }
  },
  "beer_val": {
    "file_name": "beer_val.json"
  },
  "beer_test": {
    "file_name": "beer_test.json"
  }
}
""")

    print("=" * 60)
    print("  生成完成！数据文件位于: data/training/")
    print("  下一步: 使用 LLaMA-Factory 进行 QLoRA 微调")
    print("=" * 60)


if __name__ == "__main__":
    main()
