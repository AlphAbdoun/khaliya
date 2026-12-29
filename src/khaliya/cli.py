"""khaliya fetch | train | train-ensemble | train-type | predict | sample | evaluate-modules | serve"""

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
    kind = commands.add_parser("train-type", help="train the mono or poly detector on the training modules")
    kind.add_argument("--data", type=Path, default=Path("data"))
    kind.add_argument("--save-model", type=Path, default=Path("models/celltype.joblib"))

    pred = commands.add_parser("predict", help="score a module image")
    pred.add_argument("image", type=Path)
    pred.add_argument("--models", type=Path, default=Path("models"))
    pred.add_argument("--rows", type=int)
    pred.add_argument("--cols", type=int)
    pred.add_argument("--type", choices=["auto", "mono", "poly"], default="auto")
    pred.add_argument("--out", type=Path, help="CSV of cell scores, or PNG of the module with heat maps")

    sample = commands.add_parser("sample", help="write a held-out test module as one image")
    sample.add_argument("module", type=int)
    sample.add_argument("--out", type=Path, required=True)

    check = commands.add_parser("evaluate-modules", help="rebuild the test modules, cut them apart and score them")
    check.add_argument("--data", type=Path, default=Path("data"))
    check.add_argument("--models", type=Path, default=Path("models"))
    check.add_argument("--runs", type=Path, default=Path("runs"))

    serve = commands.add_parser("serve", help="run the HTTP service")
    serve.add_argument("--models", type=Path, default=Path("models"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--cors", default="", help="comma-separated origins allowed to call the service")
    return root


def _predict(args) -> int:
    from PIL import Image

    from khaliya.api import TYPES, to_csv
    from khaliya.module import to_grey
    from khaliya.predictor import Predictor

    with Image.open(args.image) as picture:
        image = to_grey(picture)
    wants_png = args.out is not None and args.out.suffix.lower() == ".png"
    result = Predictor.load(args.models).module(image, args.rows, args.cols, TYPES[args.type], picture=wants_png)
    body = result.as_dict()
    print(f"{body['rows']} x {body['cols']} {body['type']} module; {json.dumps(body['summary'])}")
    for r in range(result.rows):
        row = [c for c in result.cells if c.row == r]
        print(" ".join(f"{c.probability:.2f}{'*' if c.flagged else ' '}" for c in row))
    if wants_png:
        import base64

        args.out.write_bytes(base64.b64decode(result.overlay))
    elif args.out is not None:
        args.out.write_text(to_csv(body))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "predict":
        return _predict(args)
    if args.command == "serve":
        import uvicorn

        from khaliya.api import create_app
        from khaliya.predictor import Predictor

        origins = [o for o in args.cors.split(",") if o]
        uvicorn.run(create_app(Predictor.load(args.models), cors=origins), host=args.host, port=args.port)
        return 0
    if args.command == "sample":
        from PIL import Image

        from khaliya import samples

        found = samples.image(args.module)
        if found is None:
            print("not a held-out test module; choose one of", [s["module"] for s in samples.available()])
            return 1
        Image.fromarray(found[0]).save(args.out)
        return 0
    if args.command == "train-type":
        from khaliya.celltype import TypeDetector
        from khaliya.data import split

        train, test = split(load(128, args.data))
        detector = TypeDetector().fit(train.images, train.mono)
        detector.save(args.save_model)
        accuracy = float(((detector.mono_share(test.images) >= 0.5) == test.mono).mean())
        print(json.dumps({"saved": str(args.save_model), "test_cell_accuracy": round(accuracy, 4)}))
        return 0
    if args.command == "evaluate-modules":
        from khaliya.experiment import run_modules
        from khaliya.predictor import Predictor

        record = run_modules(Predictor.load(args.models), load(300, args.data), load(128, args.data))
        path = save(record, args.runs, "modules")
        print(json.dumps({"saved": str(path), "all": record["all"], "direct": record["direct"]}, indent=1))
        return 0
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
                {"saved": str(path), **{k: record[k] for k in ("cv", "test", "calibration", "threshold")}}, indent=1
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
