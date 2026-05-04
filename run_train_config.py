import sys
from pathlib import Path

from omegaconf import OmegaConf

from llamafactory.train.tuner import run_exp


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
    log_path = Path(r"D:\BeerLLM\formal_train.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    cfg = OmegaConf.to_container(OmegaConf.load(r"D:\BeerLLM\train_config.yaml"))
    print("FORMAL_TRAIN_START", flush=True)
    run_exp(cfg)
    print("FORMAL_TRAIN_END", flush=True)


if __name__ == "__main__":
    main()
