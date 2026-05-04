from omegaconf import OmegaConf

from llamafactory.hparams.parser import get_train_args


def main() -> None:
    cfg = OmegaConf.to_container(OmegaConf.load(r"D:\BeerLLM\train_config.yaml"))
    model_args, data_args, training_args, finetuning_args, generating_args = get_train_args(cfg)
    lines = [
        "PARSE_OK",
        f"do_train={training_args.do_train}",
        f"do_eval={training_args.do_eval}",
        f"eval_strategy={training_args.eval_strategy}",
        f"output_dir={training_args.output_dir}",
    ]
    for line in lines:
        print(line, flush=True)

    with open(r"D:\BeerLLM\debug_parse_train_config_result.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
