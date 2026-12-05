import argparse
import json
from pathlib import Path

from src.evaluation.m0 import asset_checks, run_experiment, run_official_example
from src.models.config import ROOT
from src.models.runtime import model_lease


def main():
    parser = argparse.ArgumentParser(description="M0 asset validation and unseen-item experiment")
    parser.add_argument("command", choices=["assets", "official", "run"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--catalog", type=Path, default=ROOT / "fixtures/hhv-small.json")
    parser.add_argument("--output", type=Path, default=Path("data/runs/m0"))
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--intent", default="Dark clothing for everyday city life")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.device:
        config["device"] = args.device
    if args.data_dir:
        config["data_dir"] = str(args.data_dir)
    if args.command == "assets":
        with model_lease(Path(config["data_dir"])):
            report = asset_checks(Path(config["data_dir"]))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "asset-checks.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    elif args.command == "official":
        report = run_official_example(config, args.output)
        print(
            json.dumps(
                {"status": report["status"], "report": str(args.output / "official-example.json")}
            )
        )
    else:
        report = run_experiment(config, args.catalog, args.output, args.intent, args.limit)
        print(json.dumps({"status": report["status"], "report": str(args.output / "report.json")}))


if __name__ == "__main__":
    main()
