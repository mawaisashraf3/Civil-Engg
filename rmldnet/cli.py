"""Command-line workflows for RMLDNet research and media inference."""

import argparse
import json
import os
from importlib.util import find_spec
from pathlib import Path

import cv2
import torch

from .config import load_config
from .datasets import read_splits
from .datasets.convert import convert
from .datasets.integrity import check_splits, group_split
from .datasets.preprocessing import read_rgb
from .datasets.records import write_records
from .demo import prepare_demo
from .evaluation.benchmark import benchmark
from .evaluation.experiments import ablation_plan, domain_test, reproducible_grid
from .evaluation.external import score_external
from .evaluation.manuscript import audit_docx
from .evaluation.official import export
from .evaluation.runner import evaluate, tracking_comparison
from .evaluation.simulation import evaluate_simulation
from .evaluation.tusimple_score import score_tusimple
from .fixtures import make_fixture
from .inference.media import overlay, process_images, process_video
from .inference.predictor import Predictor
from .models import BASELINES
from .training.trainer import train

MODELS = ["rmldnet", *sorted(BASELINES)]


def parser():
    main = argparse.ArgumentParser(prog="rmldnet")
    main.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    main.add_argument("--threads", type=int, help="PyTorch CPU thread count")
    commands = main.add_subparsers(dest="command", required=True)

    def command(name, help_text, config=False, checkpoint=False, report=False):
        child = commands.add_parser(name, help=help_text)
        if config:
            child.add_argument("--config", required=True)
        if checkpoint:
            child.add_argument("--checkpoint", required=True)
        if report:
            child.add_argument("--report", type=Path)
        return child

    child = command(
        "fixture", "Create artificial images, sequence labels, and a smoke configuration"
    )
    child.add_argument("directory", type=Path)
    child.add_argument("--frames", type=int, default=4)
    child = command("demo", "Prepare a synthetic checkpoint and optionally open the workbench")
    child.add_argument("directory", nargs="?", type=Path, default=Path("runs/workbench-demo"))
    child.add_argument("--launch", action="store_true", help="Start the local Streamlit workbench")
    child.add_argument("--port", type=int, default=8501, help="Local workbench port")
    child = command("audit-manuscript", "Check DOCX table calculations", report=True)
    child.add_argument("document", type=Path)
    child = command(
        "audit-data",
        "Validate annotation paths, provenance and duplicate image hashes",
        config=True,
        report=True,
    )
    child.add_argument("--decode", action="store_true")
    child.add_argument("--hash-images", action="store_true")
    child = command(
        "convert", "Convert native annotations and attach acquisition metadata", config=True
    )
    child.add_argument("output", type=Path)
    child.add_argument("--split", default="train", choices=("train", "val", "test"))
    child.add_argument("--provenance", type=Path)
    child.add_argument("--require-source", action="store_true")
    child = command("split", "Split acquisition groups into canonical JSONL files", config=True)
    child.add_argument("output", type=Path)
    child.add_argument("--validation", type=float, default=0.15)
    child.add_argument("--test", type=float, default=0.15)
    child = command("train", "Train or resume from a labeled dataset", config=True)
    recovery = child.add_mutually_exclusive_group()
    recovery.add_argument("--resume")
    recovery.add_argument("--initialize")
    child = command("evaluate", "Evaluate fixed weights on a named split", True, True, True)
    child.add_argument("--split", default="test", choices=("train", "val", "test"))
    child.add_argument("--sequence", action="store_true")
    child.add_argument("--track", action="store_true")
    child.add_argument("--examples", type=Path)
    child.add_argument("--bypass-defog", action="store_true")
    child = command(
        "compare-tracking",
        "Compare identical detections with and without Kalman tracking",
        True,
        True,
        True,
    )
    child.add_argument("--split", default="test", choices=("val", "test"))
    child = command(
        "score-external",
        "Score normalized predictions from an upstream baseline",
        config=True,
        report=True,
    )
    child.add_argument("predictions", type=Path)
    child.add_argument("--model", required=True)
    child.add_argument("--revision", required=True)
    child.add_argument("--split", default="test", choices=("val", "test"))
    child = command(
        "export-official", "Write predictions for TuSimple or CULane official scoring", True, True
    )
    child.add_argument("output")
    child.add_argument("--split", default="test", choices=("val", "test"))
    child = command("score-tusimple", "Score native TuSimple predictions", report=True)
    child.add_argument("--predictions", required=True, type=Path)
    child.add_argument("--labels", required=True, type=Path)
    child = command(
        "domain-test", "Evaluate unchanged weights on a disjoint target dataset", True, True, True
    )
    child.add_argument("--target-config", required=True)
    child = command(
        "experiment", "Train shared configurations over models and seeds", True, report=True
    )
    child.add_argument("--models", nargs="+", choices=MODELS, default=["rmldnet"])
    child.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    child.add_argument("--rates", nargs="+", type=float)
    child.add_argument("--split", default="val", choices=("val", "test"))
    child.add_argument("--ablation", action="store_true")
    child.add_argument("--sequence", action="store_true")
    child.add_argument("--output", default="runs/experiments")
    command("ablation-plan", "Show the factorial design", report=True)
    child = command(
        "simulate-tracking",
        "Measure Kalman response to known synthetic noise and dropout",
        report=True,
    )
    child.add_argument("--seed", default=42, type=int)
    child.add_argument("--frames", default=120, type=int)
    child.add_argument("--sigma", default=0.008, type=float)
    child.add_argument("--dropout", default=0.1, type=float)
    child = command(
        "benchmark", "Measure synchronized frame or batch inference", checkpoint=True, report=True
    )
    child.add_argument("images", nargs="+", type=Path)
    child.add_argument("--repetitions", type=int, default=30)
    child.add_argument("--warmup", type=int, default=5)
    child.add_argument("--track", action="store_true")
    child.add_argument("--render", action="store_true")
    child.add_argument("--profile", action="store_true")
    child.add_argument("--bypass-defog", action="store_true")
    child = command("image", "Process one or more images", checkpoint=True)
    child.add_argument("images", nargs="+", type=Path)
    child.add_argument("--output", required=True)
    child.add_argument("--batch-size", default=1, type=int)
    child.add_argument("--threshold", type=float)
    child.add_argument("--bypass-defog", action="store_true")
    child = command("video", "Process an ordered video", checkpoint=True, report=True)
    child.add_argument("source")
    child.add_argument("output")
    child.add_argument("--frame-only", action="store_true")
    child.add_argument("--side-by-side", action="store_true")
    child.add_argument("--limit", type=int)
    child.add_argument("--bypass-defog", action="store_true")
    child = command("camera", "Open a local OpenCV camera preview", checkpoint=True)
    child.add_argument("--index", type=int, default=0)
    return main


def camera(predictor, index):
    from time import monotonic

    stream = cv2.VideoCapture(index)
    tracker = predictor.new_tracker()
    try:
        if not stream.isOpened():
            raise RuntimeError("The camera could not be opened")
        while True:
            success, image = stream.read()
            if not success:
                break
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            prediction = predictor.predict(rgb, tracker=tracker, timestamp=monotonic())
            canvas = overlay(prediction.enhanced, prediction.lanes)
            try:
                cv2.imshow("RMLDNet camera", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            except cv2.error as error:
                raise RuntimeError(
                    "Use the web camera page or an OpenCV GUI installation"
                ) from error
            if cv2.waitKey(1) & 255 in (27, ord("q")):
                break
    finally:
        stream.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def run(args):
    name = args.command
    config = load_config(args.config) if hasattr(args, "config") else None
    if name == "fixture":
        return {"config": str(make_fixture(args.directory, args.frames))}
    if name == "demo":
        if args.launch and not 1 <= args.port <= 65535:
            raise ValueError("Workbench port must be between 1 and 65535")
        if args.launch and find_spec("streamlit") is None:
            raise ValueError(
                "Install the app extra from the checkout or wheel before using --launch"
            )
        return prepare_demo(args.directory, args.device)
    if name == "audit-manuscript":
        return audit_docx(args.document)
    if name == "audit-data":
        return check_splits(
            read_splits(config.data),
            config.data.root,
            verify=args.decode,
            hash_images=args.hash_images,
        )
    if name == "convert":
        return convert(config.data, args.split, args.output, args.provenance, args.require_source)
    if name == "split":
        loaded = read_splits(config.data)
        if len(loaded) != 1:
            raise ValueError(
                "Partition one unassigned manifest. Keep official test manifests separate."
            )
        partitions = group_split(
            next(iter(loaded.values())), args.validation, args.test, config.training.seed
        )
        audit = check_splits(partitions, config.data.root, hash_images=True)
        if audit["errors"]:
            raise ValueError("; ".join(audit["errors"][:5]))
        for split, records in partitions.items():
            write_records(records, args.output / f"{split}.jsonl")
        return audit
    if name == "train":
        return train(config, args.device, args.resume, args.initialize)
    if name == "evaluate":
        return evaluate(
            args.checkpoint,
            config.data,
            args.split,
            args.device,
            args.sequence,
            args.track,
            args.examples,
            bypass_defog=args.bypass_defog,
        )
    if name == "compare-tracking":
        return tracking_comparison(args.checkpoint, config.data, args.split, args.device)
    if name == "score-external":
        return score_external(args.predictions, config.data, args.split, args.model, args.revision)
    if name == "export-official":
        export(args.checkpoint, config.data, args.split, args.output, args.device)
        return {"output": args.output}
    if name == "score-tusimple":
        return score_tusimple(args.predictions, args.labels)
    if name == "domain-test":
        return domain_test(
            args.checkpoint, config.data, load_config(args.target_config).data, args.device
        )
    if name == "ablation-plan":
        return ablation_plan()
    if name == "simulate-tracking":
        return evaluate_simulation(args.seed, args.frames, args.sigma, args.dropout)
    if name == "experiment":
        if args.ablation and args.models != ["rmldnet"]:
            raise ValueError("Ablations require the RMLDNet model")
        values = [False, True] if args.ablation else None
        return reproducible_grid(
            config,
            models=args.models,
            seeds=args.seeds,
            rates=args.rates or [config.training.lr],
            out=args.output,
            device=args.device,
            evaluate_split=args.split,
            sequence=args.sequence,
            fpn_values=values,
            fog_values=values,
        )
    predictor = Predictor.from_checkpoint(
        args.checkpoint,
        args.device,
        getattr(args, "threshold", None),
        getattr(args, "bypass_defog", False),
    )
    if name == "image":
        return {
            "outputs": [
                str(path)
                for path in process_images(predictor, args.images, args.output, args.batch_size)
            ]
        }
    if name == "video":
        return process_video(
            predictor,
            args.source,
            args.output,
            tracking=not args.frame_only,
            side_by_side=args.side_by_side,
            limit=args.limit,
        )
    if name == "benchmark":
        return benchmark(
            predictor,
            [read_rgb(path) for path in args.images],
            args.repetitions,
            args.warmup,
            tracking=args.track,
            render=args.render,
            profile=args.profile,
        )
    camera(predictor, args.index)
    return {"camera": args.index}


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError) as error:
        command.exit(2, f"rmldnet: {error}\n")
    report = getattr(args, "report", None)
    content = json.dumps(result, indent=2, allow_nan=False)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(content + "\n", encoding="utf8")
    print(content, flush=True)
    if args.command == "demo" and args.launch:
        from .app.launch import main as launch_app

        os.environ["RMLDNET_CHECKPOINT"] = result["checkpoint"]
        os.environ["RMLDNET_DEMO_IMAGE"] = result["sample"]
        launch_app(["--server.address=127.0.0.1", f"--server.port={args.port}"])
    if isinstance(result, dict) and result.get("errors"):
        command.exit(1)


if __name__ == "__main__":
    main()
