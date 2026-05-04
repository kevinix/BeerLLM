from omegaconf import OmegaConf

from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams.parser import get_train_args
from llamafactory.model import load_model, load_tokenizer


def main() -> None:
    cfg = OmegaConf.to_container(OmegaConf.load(r"D:\BeerLLM\train_config.yaml"))
    print("STAGE: config_loaded", flush=True)
    model_args, data_args, training_args, finetuning_args, generating_args = get_train_args(cfg)
    print("STAGE: args_parsed", flush=True)

    tokenizer_module = load_tokenizer(model_args)
    print("STAGE: tokenizer_loaded", flush=True)

    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    print("STAGE: template_fixed", flush=True)

    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    print("STAGE: dataset_loaded", flush=True)
    print(f"TRAINSET: {len(dataset_module['train_dataset'])}", flush=True)
    if dataset_module.get("eval_dataset") is not None:
        print(f"EVALSET: {len(dataset_module['eval_dataset'])}", flush=True)

    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)
    print("STAGE: model_loaded", flush=True)
    print(type(model).__name__, flush=True)
    print("STAGE: done", flush=True)


if __name__ == "__main__":
    main()
