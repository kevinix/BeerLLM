#!/usr/bin/env python3
"""
BeerLLM 交互式聊天脚本
加载合并后的完整模型，在终端中以对话方式回答酿造问题。
用法：python scripts\chat.py
输入 quit / exit / q 退出。
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 合并后的完整模型路径
MODEL_PATH = "D:/BeerLLM/models/beerllm-v1-merged"

# 系统提示词
SYSTEM_PROMPT = (
    "你是一个专业的啤酒酿造助手 BeerLLM，精通啤酒配方设计、酿造工艺流程、"
    "原料特性分析和风味科学。你的回答基于真实的酿造数据，力求专业、准确、实用。"
)


def load_model(model_path: str):
    """
    加载合并后的完整模型。

    参数:
        model_path: 合并模型目录路径
    返回:
        (model, tokenizer)
    """
    print(f"加载模型: {model_path}")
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


def chat(model, tokenizer, question: str) -> str:
    """
    执行一次聊天推理。

    参数:
        model: 已加载的模型
        tokenizer: 已加载的分词器
        question: 用户输入问题
    返回:
        模型生成的回答文本
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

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
    """主循环：交互式问答。"""
    print("=" * 60)
    print("  BeerLLM 酿造助手")
    print("  输入 quit / exit / q 退出")
    print("=" * 60)

    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {torch.cuda.get_device_name(0)} ({gb:.0f}GB)")

    model, tokenizer = load_model(MODEL_PATH)
    print("\n准备就绪！请输入你的酿造问题。\n")

    while True:
        try:
            question = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        print("", flush=True)
        answer = chat(model, tokenizer, question)
        print(answer)
        print()


if __name__ == "__main__":
    main()
