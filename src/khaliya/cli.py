"""khaliya fetch | train | train-ensemble"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from khaliya.data import load
from khaliya.experiment import evaluate, save


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="khaliya", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    get = commands.add_parser("fetch", help="load the ELPV cells and cache them at the given size")
    get.add_argument("--data", type=Path, default=Path("data"))
    get.add_argument("--size", type=int, default=128)

    train = commands.add_parser("train", help="train on the training modules and score the held-out modules")
    train.add_argument("--model", choices=["features", "cnn"], default="features")
    train.add_argument("--data", type=Path, default=Path("data"))
    train.add_argument("--size", type=int, default=128)
    train.add_argument("--no-cv", action="store_true", help="skip cross-validation on the training modules")
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--runs", type=Path, default=Path("runs"))
    train.add_argument("--save-model", type=Path)
    ens = commands.add_parser("train-ensemble", help="train one residual network per fold and calibrate them together")
    ens.add_argument("--data", type=Path, default=Path("data"))
    ens.add_argument("--size", type=int, default=128)
    ens.add_argument("--folds", type=int, default=5)
    ens.add_argument("--epochs", type=int, default=30)
    ens.add_argument("--width", type=int, default=16)
    ens.add_argument("--head", choices=["ordinal", "ce"], default="ordinal")
    ens.add_argument("--runs", type=Path, default=Path("runs"))
    ens.add_argument("--save-model", type=Path, default=Path("models/ensemble"))
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    cells = load(args.size, args.data)
    if args.command == "fetch":
        print(json.dumps({"cells": len(cells), "modules": int(len(set(cells.module))), "size": args.size}))
        return 0

    if args.command == "train-ensemble":
        from khaliya.experiment import run_ensemble

        record = run_ensemble(cells, args)
        path = save(record, args.runs, "ensemble")
        print(
            json.dumps(
                {"saved": str(path), **{k: record[k] for k in ("cv", "test", "temperature", "threshold")}}, indent=1
            )
        )
        return 0

    if args.model == "features":
        from khaliya.model import FeatureModel

        def make():
            return FeatureModel()

        suffix = ".joblib"
    else:
        from khaliya.cnn import CellNet, TrainConfig

        config = TrainConfig(epochs=args.epochs)

        def make():
            return CellNet(config)

        suffix = ""
    record, model = evaluate(make, cells, cv=not args.no_cv, folds=args.folds)
    record["model"] = args.model
    if args.save_model:
        model.save(args.save_model.with_suffix(suffix) if suffix else args.save_model)
    path = save(record, args.runs, args.model)
    summary = {k: record[k] for k in ("cv", "test") if k in record}
    print(json.dumps({"saved": str(path), **summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
