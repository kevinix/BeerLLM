@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ============================================================
echo   BeerLLM Windows 环境安装脚本
echo   环境: GTX 4080 + Python 3.12 + CUDA 13.1 / Toolkit 12.4
echo ============================================================
echo.

REM ====== 检查 Python ======
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 Python！请先安装 Python 3.12
    pause
    exit /b 1
)
echo [OK] Python 已就绪

REM ====== 检查 nvidia-smi ======
nvidia-smi >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 nvidia-smi！请安装 NVIDIA 驱动
    pause
    exit /b 1
)
echo [OK] NVIDIA 驱动已就绪

REM ====== 创建虚拟环境 ======
cd /d "%~dp0"
if not exist "venv\" (
    echo [INFO] 创建 Python 虚拟环境...
    python -m venv venv
)
call venv\Scripts\activate.bat
echo [OK] 虚拟环境已激活

REM ====== 升级 pip ======
echo [INFO] 升级 pip...
python -m pip install --upgrade pip -q

REM ====== 安装 PyTorch（CUDA 12.4 版本 — 兼容你的 CUDA 13.1 驱动）======
echo [INFO] 安装 PyTorch + CUDA ...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

REM ====== 验证 CUDA ======
echo [INFO] 验证 CUDA 可用性...
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0))"
if %errorlevel% neq 0 (
    echo [错误] PyTorch CUDA 不可用！请检查安装
    pause
    exit /b 1
)

REM ====== 安装数据处理依赖 ======
echo [INFO] 安装数据处理依赖...
pip install openpyxl pandas numpy -q

REM ====== 安装训练依赖 ======
echo [INFO] 安装 LLM 训练依赖...
pip install transformers datasets accelerate peft trl sentencepiece -q

REM ====== 安装 bitsandbytes (Windows 特殊版本) ======
echo [INFO] 安装 bitsandbytes (Windows 兼容版)...
pip uninstall bitsandbytes -y -q 2>nul
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.43.3-py3-none-win_amd64.whl -q
if %errorlevel% neq 0 (
    echo [警告] bitsandbytes 安装失败，尝试备用源...
    pip install bitsandbytes -q
)

REM ====== 安装 modelscope（国内镜像下载模型）======
echo [INFO] 安装 modelscope...
pip install modelscope -q

REM ====== 克隆 LLaMA-Factory ======
if not exist "D:\LLaMA-Factory\" (
    echo [INFO] 克隆 LLaMA-Factory...
    cd /d D:\
    git clone https://github.com/hiyouga/LLaMA-Factory.git
    cd LLaMA-Factory
    pip install -e ".[torch,metrics]" -q
)

REM ====== 下载 Qwen3-8B ======
if not exist "D:\models\Qwen3-8B\" (
    echo [INFO] 下载 Qwen3-8B 模型（通过 ModelScope）...
    python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-8B', cache_dir='D:/models')"
)
echo [OK] Qwen3-8B 已就绪

REM ====== 注册数据集 ======
echo.
echo ============================================================
echo   环境安装完成！
echo   请手动将 dataset_info_补充.json 的内容合并到
echo   D:\LLaMA-Factory\data\dataset_info.json
echo   或用以下命令自动合并：
echo   python scripts\merge_dataset_info.py
echo ============================================================
echo.

REM ====== 清理缓存 ======
echo [INFO] 清理 pip 缓存...
pip cache purge -q 2>nul

echo.
echo [完成] 所有依赖已安装。现在可以运行 run_pipeline.bat 开始训练！
pause
