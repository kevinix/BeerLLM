#!/usr/bin/env python3

import os
import sys
from pathlib import Path

# 上传配置——按需修改
HF_REPO_ID = "kevinix/beerllm-v1"       # HuggingFace 仓库名（用户名/模型名）
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
MODEL_DIR = r"D:\BeerLLM\models\beerllm-v1-merged"


def check_prerequisites():
    ###检查 huggingface_hub 是否安装、token 是否配置。###
    try:
        import huggingface_hub
    except ImportError:
        print("需要安装 huggingface_hub:")
        print("  pip install huggingface_hub --break-system-packages")
        sys.exit(1)

    if not HF_TOKEN:
        print("请设置 HF_TOKEN 环境变量:")
        print('  set HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxx')
        print("获取 token: https://huggingface.co/settings/tokens")
        sys.exit(1)

    if not Path(MODEL_DIR).exists():
        print(f"模型目录不存在: {MODEL_DIR}")
        sys.exit(1)


def upload_model():

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi(token=HF_TOKEN)

    print(f"模型目录: {MODEL_DIR}")
    print(f"目标仓库: {HF_REPO_ID}")

    # 确保仓库存在（不存在则自动创建）
    try:
        api.create_repo(repo_id=HF_REPO_ID, private=False, exist_ok=True)
        print(f"仓库已就绪: https://huggingface.co/{HF_REPO_ID}")
    except HfHubHTTPError as e:
        print(f"创建仓库失败: {e}")
        sys.exit(1)

    # 上传整个文件夹（自动排除 .git、__pycache__ 等，
    # 大文件自动走 LFS）
    print("上传中...")
    api.upload_folder(
        folder_path=MODEL_DIR,
        repo_id=HF_REPO_ID,
        repo_type="model",
        # 不排除任何文件，Modelfile 上传也无害
    )

    print(f"\n上传完成！访问: https://huggingface.co/{HF_REPO_ID}")


def main():
    check_prerequisites()
    upload_model()


if __name__ == "__main__":
    main()
