#!/usr/bin/env python3
"""
BeerLLM 推理测试脚本
训练完成后在 Windows 服务器上运行，验证模型效果：
  python scripts\test_inference.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 配置
BASE_MODEL = "D:/models/Qwen/Qwen3-4B"
LORA_PATH = "D:/LLaMA-Factory/output/beerllm-v1"
# 如果存在 checkpoint-best 用最好的: "D:/LLaMA-Factory/output/beerllm-v1/checkpoint-best"

# 测试问题（覆盖 7 类任务）
TEST_QUESTIONS = [
    # 配方查询
    "请给我一份美式IPA（American IPA）的配方，批次20L。",
    # 参数问答
    "American Pale Ale 和 American IPA 的典型IBU范围有什么区别？",
    # 原料知识
    "西楚啤酒花（Citra）有什么特点？适合什么啤酒风格？",
    # 酿造工艺
    "啤酒糖化时，62°C和68°C有什么不同的效果？",
    # 风格对比
    "Stout 世涛和 Porter 波特啤酒有什么区别？",
    # 配方生成
    "我想酿一款IBU 30-40、ABV 5-6%的淡色清爽啤酒，推荐什么风格？",
    # 安全质控
    "自酿啤酒出现酸味是什么原因？如何避免？",
]


def load_model():
    """加载基座模型 + LoRA 适配器"""
    print("加载模型...")

    # fp16 加载基座模型（无量化，兼容 Windows CUDA 13.1）
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    # 加载 LoRA 适配器
    model = PeftModel.from_pretrained(model, LORA_PATH)
    print(f"  LoRA 适配器已加载: {LORA_PATH}")

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

    return model, tokenizer


def generate(model, tokenizer, question: str) -> str:
    """执行一次推理"""
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个专业的啤酒酿造助手 BeerLLM，精通啤酒配方设计、酿造工艺流程、"
                "原料特性分析和风味科学。你的回答基于真实的酿造数据，力求专业、准确、实用。"
            ),
        },
        {"role": "user", "content": question},
    ]

    # 先用 tokenize=False 获取文本，再手动 tokenize（兼容新老 transformers 版本）
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )

    response = tokenizer.decode(
        outputs[0][len(inputs["input_ids"][0]):],
        skip_special_tokens=True,
    )

    return response


def main():
    """主流程：逐一测试"""
    print("=" * 60)
    print("  BeerLLM 推理测试")
    print("=" * 60)

    # 检查显存
    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\nGPU: {torch.cuda.get_device_name(0)} ({gb:.0f}GB)")
        print(f"CUDA: {torch.version.cuda}")

    # 加载模型
    model, tokenizer = load_model()

    # 逐一测试
    print(f"\n{'='*60}")
    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n--- 测试 {i}/{len(TEST_QUESTIONS)} ---")
        print(f"Q: {question}")
        print(f"A: ", end="", flush=True)

        answer = generate(model, tokenizer, question)

        # 截断过长的回答（方便阅读）
        if len(answer) > 1500:
            print(answer[:1500] + "...")
        else:
            print(answer)

        print(f"{'─'*60}")

    print(f"\n{'='*60}")
    print("  测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
