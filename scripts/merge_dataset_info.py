#!/usr/bin/env python3
"""
合并 BeerLLM 数据集配置到 LLaMA-Factory 的 dataset_info.json。
在 Windows 服务器上执行：
  python scripts\merge_dataset_info.py
"""

import json
import os
import shutil

# 路径
LLAMA_FACTORY_DATA = r"D:\LLaMA-Factory\data"
DATASET_INFO = os.path.join(LLAMA_FACTORY_DATA, "dataset_info.json")
SUPPLEMENT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset_info_补充.json")


def main():
    """将 BeerLLM 数据集注册到 LLaMA-Factory"""
    # 检查文件
    if not os.path.exists(DATASET_INFO):
        print(f"[错误] 找不到 {DATASET_INFO}")
        print("请确认 LLaMA-Factory 已安装在 D:\\LLaMA-Factory")
        return

    if not os.path.exists(SUPPLEMENT):
        print(f"[错误] 找不到 {SUPPLEMENT}")
        return

    # 读取现有配置
    with open(DATASET_INFO, "r", encoding="utf-8") as f:
        dataset_info = json.load(f)

    # 读取补充配置
    with open(SUPPLEMENT, "r", encoding="utf-8") as f:
        supplement = json.load(f)

    # 合并（不覆盖已有）
    added = []
    for key in supplement:
        if key not in dataset_info:
            dataset_info[key] = supplement[key]
            added.append(key)

    # 备份原文件
    backup = DATASET_INFO + ".bak"
    if not os.path.exists(backup):
        shutil.copy(DATASET_INFO, backup)
        print(f"[备份] {DATASET_INFO} → {backup}")

    # 写入
    with open(DATASET_INFO, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    if added:
        print(f"[成功] 已注册数据集: {', '.join(added)}")
    else:
        print("[成功] 数据集已存在，无需添加")

    print(f"[验证] 当前已注册的数据集:")
    for key in ["beer_train", "beer_val", "beer_test"]:
        status = "✓" if key in dataset_info else "✗"
        print(f"  {status} {key}")


if __name__ == "__main__":
    main()
