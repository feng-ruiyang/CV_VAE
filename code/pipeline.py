"""Run the CS4186 experiment from the supplied clean MNIST subset."""
import evaluate
import train
from config import ROOT, load_config


def main():
    config = load_config("pipeline.json")
    run_name = config["RUN_NAME"]
    test_data = evaluate.test_examples(config["source_id"])

    print(f"Training a fresh VAE in {ROOT / 'checkpoints' / run_name}", flush=True)
    training = train.main(run_name)

    evaluate.prepare_noise(run_name, training["seed"])
    evaluate.evaluate(run_name, training, test_data)


if __name__ == "__main__":
    main()
