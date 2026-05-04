import os
import sys
from llamafactory.extras.misc import get_device_count, use_ray, use_kt, is_env_enabled

lines = [
    f"argv={sys.argv}",
    f"device_count={get_device_count()}",
    f"use_ray={use_ray()}",
    f"use_kt={use_kt()}",
    f"FORCE_TORCHRUN={is_env_enabled('FORCE_TORCHRUN')}",
    f"USE_MCA={is_env_enabled('USE_MCA')}",
    f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')}",
]

for line in lines:
    print(line, flush=True)

with open(r"D:\BeerLLM\debug_cli_env_result.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
