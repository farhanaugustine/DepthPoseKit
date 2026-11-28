"""Local project setup, extraction, annotation, training, and video preview."""

import argparse
import json
from pathlib import Path

from .data import prepare
from .model import package_model
from .project import MOUSE, Project, write_json
from .train import fit
from .video import MODES, PALETTES, preview


def setup(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.keypoints:
        project = Project(args.name, args.animal, tuple(x.strip() for x in args.keypoints.split(",")),
                          tuple(tuple(item.split(":")) for item in args.edge), args.max_instances)
    else:
        project = Project(args.name, MOUSE.animal, MOUSE.keypoints, MOUSE.skeleton, args.max_instances)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, json.loads(project.metadata()))


def extract(args):
    print(json.dumps(prepare(args.source, args.out, args.frames_per_video, args.seed, args.group_map)), flush=True)


def app(args):
    from .app import serve

    serve(args.port, args.open, args.project, args.data)


def package(args):
    package_model(args.geometry, args.apple_weights, args.out, focal_weights=args.focal_weights, focal_px=args.focal_px)
    print(args.out.resolve())


def main():
    parser = argparse.ArgumentParser(prog="depthposekit", description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, description in (("app", "Open the local browser app"),
                              ("annotate", "Open the local annotator for a project and image dataset")):
        gui = commands.add_parser(name, help=description)
        gui.add_argument("--port", type=int, default=8766)
        gui.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)
        gui.add_argument("--project", type=Path, required=name == "annotate")
        gui.add_argument("--data", type=Path, required=name == "annotate")
        gui.set_defaults(run=app)

    create = commands.add_parser("init", help="Define an anatomical project")
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--name", required=True)
    create.add_argument("--animal", default="animal")
    create.add_argument("--keypoints", help="Comma-separated landmark names. Default is the mouse template.")
    create.add_argument("--edge", action="append", default=[], metavar="LANDMARK:LANDMARK")
    create.add_argument("--max-instances", type=int, default=2)
    create.set_defaults(run=setup)

    frames = commands.add_parser("extract", help="Split recordings and sample frames")
    frames.add_argument("--source", type=Path, required=True)
    frames.add_argument("--out", type=Path, required=True)
    frames.add_argument("--frames-per-video", type=int, default=24)
    frames.add_argument("--seed", type=int, default=42)
    frames.add_argument("--group-map", type=Path, help="JSON mapping source-relative video paths to recording groups")
    frames.set_defaults(run=extract)

    video = commands.add_parser("preview", help="Preview a single video or export a video folder")
    video.add_argument("--source", type=Path, required=True)
    checkpoint = video.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--model", type=Path, help="Single-file inference checkpoint")
    checkpoint.add_argument("--geometry", type=Path, help="Head-only checkpoint for the separate-weights workflow")
    video.add_argument("--apple-weights", type=Path)
    video.add_argument("--out", type=Path)
    video.add_argument("--device", default="auto")
    video.add_argument("--long-side", type=int)
    focal = video.add_mutually_exclusive_group()
    focal.add_argument("--focal-weights", type=Path)
    focal.add_argument("--focal-px", type=float)
    video.add_argument("--start-frame", type=int, default=0)
    video.add_argument("--frames", type=int, default=0)
    video.add_argument("--display", action=argparse.BooleanOptionalAction, default=True)
    video.add_argument("--mode", choices=MODES, default="combined")
    video.add_argument("--colormap", choices=tuple(PALETTES), default="turbo")
    video.add_argument("--depth-range", type=float, nargs=2)
    video.add_argument("--save-views", choices=("all", "combined", "none"), default="all")
    video.add_argument("--interactive-preview", action="store_true", help="Save a browser-playable depth preview track")
    video.add_argument("--dense-depth-csv", action="store_true", help="Also export the full depth grid as a compressed CSV")
    video.add_argument("--max-display", type=int, default=960)
    video.add_argument("--conf", type=float, default=0.15)
    video.set_defaults(run=preview)

    pack = commands.add_parser("package-model", help="Combine the geometry, Apple S, and focal inputs into one inference file")
    for name in ("geometry", "apple-weights", "out"):
        pack.add_argument(f"--{name}", type=Path, required=True)
    focal = pack.add_mutually_exclusive_group()
    focal.add_argument("--focal-weights", type=Path)
    focal.add_argument("--focal-px", type=float)
    pack.set_defaults(run=package)

    trainer = commands.add_parser("train", help="Fine-tune the box and pose heads")
    for name in ("project", "data", "apple-weights", "out"):
        trainer.add_argument(f"--{name}", type=Path, required=True)
    trainer.add_argument("--labels", type=Path, help="Defaults to annotations.json in the dataset directory")
    trainer.add_argument("--geometry", type=Path, help="Starting head checkpoint")
    trainer.add_argument("--epochs", type=int, default=12)
    trainer.add_argument("--lr", type=float, default=3e-4)
    trainer.add_argument("--device", default="auto")
    trainer.add_argument("--long-side", type=int, default=640)
    trainer.add_argument("--seed", type=int, default=42)
    trainer.set_defaults(run=fit)

    args = parser.parse_args()
    if args.run == preview:
        if args.geometry is not None and args.apple_weights is None:
            parser.error("--geometry requires --apple-weights, or use a single-file --model")
        if args.model is not None and (args.apple_weights is not None or args.focal_weights is not None):
            parser.error("--model already contains its Apple weights")
    if args.run == fit and args.labels is None:
        args.labels = args.data / "annotations.json"
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"depthposekit: {exc}\n")
