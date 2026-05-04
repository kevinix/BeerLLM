import sys
import traceback
from pathlib import Path

from omegaconf import OmegaConf

from llamafactory.hparams.parser import get_infer_args
from llamafactory.train.tuner import export_model


class Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> None:
    log_path = Path(r"D:\BeerLLM\formal_export.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    cfg = OmegaConf.to_container(OmegaConf.load(r"D:\BeerLLM\export_config.yaml"))
    print("FORMAL_EXPORT_START", flush=True)

    model_args, data_args, finetuning_args, generating_args = get_infer_args(cfg)
    print(f"EXPORT_MODEL={model_args.model_name_or_path}", flush=True)
    print(f"EXPORT_ADAPTER={model_args.adapter_name_or_path}", flush=True)
    print(f"EXPORT_DIR={model_args.export_dir}", flush=True)
    print(f"FINETUNING_TYPE={finetuning_args.finetuning_type}", flush=True)

    export_model(cfg)
    print("FORMAL_EXPORT_END", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
