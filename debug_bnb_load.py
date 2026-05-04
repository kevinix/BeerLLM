import bitsandbytes as bnb
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

print("BNB", bnb.__version__, flush=True)
print("PRE_LOAD", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    r"D:/models/Qwen3-8B",
    trust_remote_code=True,
    device_map={"": "cuda:0"},
    torch_dtype="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_quant_storage=torch.float16,
    ),
)
print(type(model).__name__, flush=True)
print("POST_LOAD", flush=True)
