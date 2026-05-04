# BeerLLM Windows 服务器执行指南
# 环境: Windows 10 + GTX 4080 16GB + Python 3.12.9 + CUDA 13.1

---

## 一、文件传输（Mac → Windows 服务器）

将 Mac 上的整个 BeerLLM 目录复制到服务器。推荐方式：

```bash
# 在 Mac 终端执行，把整个目录打包
cd /Users/kevinix/Documents/Code
tar -czf BeerLLM.tar.gz BeerLLM/
# 然后通过网盘/SMB/U盘传到服务器，解压到 D:\BeerLLM\
```

服务器上的目录结构应该是：
```
D:\BeerLLM\
├── 01_啤酒配方.xlsx
├── 02_酿造步骤.xlsx
├── 03_原料清单.xlsx
├── s41467-024-46346-0.pdf
├── scripts\
│   ├── data_cleaner.py
│   └── data_builder.py
├── setup_windows.bat        ← 新建（下面写）
├── run_pipeline.bat         ← 新建（下面写）
└── train_config.yaml        ← 新建（下面写）
```

---

## 二、环境安装（一次性）

### 2.1 安装 Git

从 https://git-scm.com/download/win 下载安装，安装时勾选"Add to PATH"。

### 2.2 安装 CUDA Toolkit

需要安装 CUDA Toolkit 12.4（注意：不是 13.1。虽然你的驱动是 13.1，它向下兼容 CUDA 12.x 程序，但 PyTorch 目前只预编译到 CUDA 12.4）。

从以下地址下载安装：
https://developer.nvidia.com/cuda-12-4-0-download-archive

选择：Windows → x86_64 → 10 → exe (local)

### 2.3 验证 CUDA

打开 CMD，执行：
```cmd
nvidia-smi
nvcc --version
```
nvcc 应该显示 CUDA 12.4。

### 2.4 创建 Python 虚拟环境

打开 CMD（管理员）：

```cmd
cd /d D:\BeerLLM
python -m venv venv
venv\Scripts\activate

REM 升级 pip
python -m pip install --upgrade pip

REM 安装 PyTorch (CUDA 12.4 版本)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

REM 验证 CUDA 可用
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"
REM 应该输出: CUDA: True, Device: NVIDIA GeForce RTX 4080

REM 安装数据处理依赖
pip install openpyxl pandas numpy

REM 安装 LLaMA-Factory 训练依赖
pip install transformers datasets accelerate peft bitsandbytes trl sentencepiece
pip install modelscope  REM 用于从国内镜像下载模型（更快）
```

### 2.5 安装 LLaMA-Factory

```cmd
cd /d D:\
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

### 2.6 下载 Qwen3-8B 模型

由于 HuggingFace 在国内可能较慢，使用 ModelScope：

```cmd
cd /d D:\LLaMA-Factory

REM 方式1：通过 modelscope 下载（推荐，国内快）
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-8B', cache_dir='D:/models')"

REM 方式2：通过 HuggingFace（如果网络OK）
REM pip install huggingface_hub
REM huggingface-cli download Qwen/Qwen3-8B --local-dir D:/models/Qwen3-8B
```

---

## 三、每次训练的完整执行流程

```cmd
REM ============================================
REM   BeerLLM 完整训练流程
REM   在服务器 CMD 中逐条执行
REM ============================================

REM ------ 第1步：进入项目目录，激活虚拟环境 ------
cd /d D:\BeerLLM
venv\Scripts\activate

REM ------ 第2步：数据清洗 ------
python scripts\data_cleaner.py
REM 输出：data\processed\recipes_high_quality.csv 等4个文件

REM ------ 第3步：生成训练样本 ------
python scripts\data_builder.py
REM 输出：data\training\beer_train.json 等6个JSON文件

REM ------ 第4步：复制训练数据到 LLaMA-Factory ------
copy data\training\beer_train.json D:\LLaMA-Factory\data\
copy data\training\beer_val.json D:\LLaMA-Factory\data\
copy data\training\beer_test.json D:\LLaMA-Factory\data\

REM ------ 第5步：注册数据集 ------
REM 编辑 D:\LLaMA-Factory\data\dataset_info.json
REM 在文件末尾的最后一个 "}" 之前，添加下面的数据集配置
REM （详见 train_config.yaml 同目录下的 dataset_info 补充说明）

REM ------ 第6步：开始训练 ------
cd /d D:\LLaMA-Factory

REM 使用 LLaMA-Factory CLI 训练
llamafactory-cli train D:\BeerLLM\train_config.yaml

REM 训练完成后，模型保存在 D:\LLaMA-Factory\output\beerllm-v1\
```

---

## 四、训练时间估算

| 参数 | 值 |
|------|-----|
| 模型 | Qwen3-8B (4-bit QLoRA) |
| 训练样本 | ~16,000 条 |
| GPU | RTX 4080 16GB |
| 每轮时间 | ~40-60 分钟 |
| 3轮总时间 | **~2-3 小时** |
| 显存占用 | ~12-14GB / 16GB |

---

## 五、训练后使用模型

```cmd
REM ------ 合并 LoRA 权重到基座模型 ------
llamafactory-cli export D:\BeerLLM\export_config.yaml

REM ------ 或直接加载 LoRA 推理 ------
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained(
    'D:/models/Qwen3-8B',
    device_map='auto',
    load_in_4bit=True,
)
from peft import PeftModel
model = PeftModel.from_pretrained(model, 'D:/LLaMA-Factory/output/beerllm-v1/')
tokenizer = AutoTokenizer.from_pretrained('D:/models/Qwen3-8B')

messages = [{'role': 'user', 'content': '请给我一份美式IPA的配方'}]
inputs = tokenizer.apply_chat_template(messages, return_tensors='pt').to('cuda')
outputs = model.generate(inputs, max_new_tokens=2048)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
"
```

---

## 六、常见问题

**Q: CUDA Out of Memory？**
减小 batch_size。编辑 train_config.yaml：`per_device_train_batch_size: 2`，`gradient_accumulation_steps: 8`

**Q: HuggingFace 下载慢/失败？**
使用 ModelScope 镜像。在 train_config.yaml 中设置环境变量：
```yaml
# 训练前在 CMD 中设置
set HF_ENDPOINT=https://hf-mirror.com
```

**Q: bitsandbytes 报错？**
Windows 上 bitsandbytes 需要特殊版本：
```cmd
pip uninstall bitsandbytes
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.43.3-py3-none-win_amd64.whl
```

**Q: 训练中断了怎么办？**
LLaMA-Factory 会自动保存 checkpoint（每500步），继续训练：
```cmd
llamafactory-cli train D:\BeerLLM\train_config.yaml --resume_from_checkpoint D:\LLaMA-Factory\output\beerllm-v1\checkpoint-xxx
```

---

## 七、检查清单（执行前逐项确认）

- [ ] 文件已传输到 D:\BeerLLM\
- [ ] nvidia-smi 正常，显示 RTX 4080 16GB
- [ ] nvcc --version 显示 CUDA 12.4
- [ ] venv\Scripts\activate 成功
- [ ] python -c "import torch; print(torch.cuda.is_available())" 输出 True
- [ ] Qwen3-8B 模型已下载到 D:\models\Qwen3-8B
- [ ] LLaMA-Factory 已安装到 D:\LLaMA-Factory
