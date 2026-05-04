from omegaconf import OmegaConf

from llamafactory.train.tuner import run_exp


def main() -> None:
    cfg = OmegaConf.to_container(OmegaConf.load(r"D:\BeerLLM\train_config.yaml"))
    cfg["preprocessing_num_workers"] = 1
    cfg["dataloader_num_workers"] = 0
    cfg["max_steps"] = 1
    cfg["logging_steps"] = 1
    cfg["save_steps"] = 1
    cfg["eval_strategy"] = "no"
    cfg["do_eval"] = False
    cfg["output_dir"] = r"D:/LLaMA-Factory/output/beerllm-v1-debug1"
    cfg["logging_dir"] = r"D:/LLaMA-Factory/output/beerllm-v1-debug1/logs"
    print("DEBUG_TRAIN_START", flush=True)
    run_exp(cfg)
    print("DEBUG_TRAIN_END", flush=True)


if __name__ == "__main__":
    main()
