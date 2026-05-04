#!/usr/bin/env python3
###
###BeerLLM 上传到 ModelScope（魔搭社区）
###用法：
###  1. 先获取 token: https://modelscope.cn/my/myaccesstoken
###  2. 设置环境变量: set MODELSCOPE_TOKEN=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
###  3. 运行前先清理残留临时目录（如果有）:
###       rm -r -force D:\BeerLLM\models\beerllm-v1-merged\._____temp
###  4. 运行: python scripts\upload_to_ms.py
###

import os
import sys
import shutil
from pathlib import Path

# 上传配置——按需修改
MS_MODEL_ID = "kevinix/beerllm-v1"       # ModelScope 仓库名（用户名/模型名）
MS_TOKEN = os.environ.get("MODELSCOPE_TOKEN")
MODEL_DIR = r"D:\BeerLLM\models\beerllm-v1-merged"


def check_prerequisites():
    ###检查 modelscope 是否安装、token 是否配置。###
    try:
        import modelscope
    except ImportError:
        print("需要安装 modelscope:")
        print("  pip install modelscope --break-system-packages")
        sys.exit(1)

    if not MS_TOKEN:
        print("请设置 MODELSCOPE_TOKEN 环境变量:")
        print("  set MODELSCOPE_TOKEN=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx")
        print("获取 token: https://modelscope.cn/my/myaccesstoken")
        sys.exit(1)

    if not Path(MODEL_DIR).exists():
        print(f"模型目录不存在: {MODEL_DIR}")
        sys.exit(1)

    # 清理残留的临时 git 目录（上次 push_model 失败留下的）
    temp_dir = Path(MODEL_DIR) / ".___temp"  # 单下划线变体
    for pattern in ["._____temp", ".___temp"]:
        d = Path(MODEL_DIR) / pattern
        if d.exists():
            print(f"清理残留临时目录: {d}")
            shutil.rmtree(d, ignore_errors=True)


def upload_model():
    ###
    ###先创建模型仓库，再通过 upload_folder 上传文件。

    ###使用 upload_folder（官方推荐，非弃用的 push_model）。
    ###
    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(MS_TOKEN)

    print(f"模型目录: {MODEL_DIR}")
    print(f"目标仓库: {MS_MODEL_ID}")

    # 第一步：确保仓库存在
    try:
        api.create_model(
            model_id=MS_MODEL_ID,
            visibility=5,              # 5=公开, 1=私有
            license="MIT",
            chinese_name="BeerLLM 精酿啤酒助手",
        )
        print(f"仓库已创建: https://modelscope.cn/models/{MS_MODEL_ID}")
    except Exception:
        print(f"仓库已存在（跳过创建）: https://modelscope.cn/models/{MS_MODEL_ID}")

    # 第二步：上传文件
    print("上传中（7.5GB，请耐心等待）...")
    api.upload_folder(
        repo_id=MS_MODEL_ID,
        folder_path=MODEL_DIR,
        commit_message="v1.0.0: BeerLLM 首个版本",
        repo_type="model",
        revision="master",
    )

    print(f"\n上传完成！访问: https://modelscope.cn/models/{MS_MODEL_ID}")


def main():
    check_prerequisites()
    upload_model()


if __name__ == "__main__":
    main()
