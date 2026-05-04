#!/usr/bin/env python3
"""
BeerLLM 合并模型推理测试脚本
模型已导出合并（LoRA 权重已融入基座），无需加载 PeftModel。
用法：python scripts\test_merged.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 合并后的完整模型路径（导出产物）
MODEL_PATH = "D:/BeerLLM/models/beerllm-v1-merged"

# 测试问题（覆盖 7 类任务）
TEST_QUESTIONS = [
    # 1. 配方查询
    "请给我一份美式IPA（American IPA）的配方，批次20L。",
    # 2. 参数问答
    "American Pale Ale 和 American IPA 的典型IBU范围有什么区别？",
    # 3. 原料知识
    "西楚啤酒花（Citra）有什么特点？适合什么啤酒风格？",
    # 4. 酿造工艺
    "啤酒糖化时，62°C和68°C有什么不同的效果？",
    # 5. 风格对比
    "Stout 世涛和 Porter 波特啤酒有什么区别？",
    # 6. 配方生成
    "我想酿一款IBU 30-40、ABV 5-6%的淡色清爽啤酒，推荐什么风格？",
    # 7. 安全质控
    "自酿啤酒出现酸味是什么原因？如何避免？",
]


def load_model(model_path: str):
    """
    加载合并后的完整模型（无需 LoRA 适配器）。

    参数:
        model_path: 合并模型目录路径
    返回:
        (model, tokenizer)
    """
    print(f"加载合并模型: {model_path}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    return model, tokenizer


def generate(model, tokenizer, question: str) -> str:
    """
    使用合并模型执行一次推理。

    参数:
        model: 已加载的模型
        tokenizer: 已加载的分词器
        question: 用户问题
    返回:
        模型生成的回答文本
    """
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

    # apply_chat_template 生成 prompt 文本，再手动 tokenize（兼容新老 transformers）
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
    """主流程：加载合并模型，逐一测试 7 类任务。"""
    print("=" * 60)
    print("  BeerLLM 合并模型推理测试")
    print("=" * 60)

    # 检查显存
    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\nGPU: {torch.cuda.get_device_name(0)} ({gb:.0f}GB)")
        print(f"CUDA: {torch.version.cuda}")

    # 加载合并模型
    model, tokenizer = load_model(MODEL_PATH)

    # 逐一测试
    print(f"\n{'='*60}")
    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n--- 测试 {i}/{len(TEST_QUESTIONS)} ---")
        print(f"Q: {question}")
        print(f"A: ", end="", flush=True)

        answer = generate(model, tokenizer, question)

        # 截断过长回答（方便阅读）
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
