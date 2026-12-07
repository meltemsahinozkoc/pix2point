"""Command-line entry point for reusable aligned data generation."""
import argparse
import json
from pathlib import Path

from .cache import export_room_targets
from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate registered 2D-to-3D DINOv2-S targets")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup-teacher", help="Cache and validate pinned DINOv2-S on CPU")
    setup.add_argument("--db-root", required=True)
    area3 = commands.add_parser("area3", help="Generate every room in the complete Area 3 release")
    area3.add_argument("--db-root", required=True)
    area3.add_argument("--device", default="cuda:0")
    prepare = commands.add_parser("prepare", help="Prepare one raw S3DIS annotation room")
    prepare.add_argument("--raw-root", required=True)
    prepare.add_argument("--room-id", required=True)
    prepare.add_argument("--room-cache", required=True, help="Exact output room directory")
    prepare_all = commands.add_parser("prepare-all", help="Prepare the exact full 272-room S3DIS inventory")
    prepare_all.add_argument("--raw-root", required=True)
    prepare_all.add_argument("--room-cache-root", required=True)
    cache_all = commands.add_parser("cache-all", help="Verify all inputs and generate the full teacher index")
    for name in ("raw-root", "registered-root", "room-cache-root", "output-root", "torch-hub"):
        cache_all.add_argument("--" + name, required=True)
    cache_all.add_argument("--device", default="cuda:0")
    cache_all.add_argument("--geometry-device", default="cpu", metavar="cpu|cuda[:N]",
                           help="Projection device; defaults to the CPU reference")
    cache_all.add_argument("--teacher-batch-size", type=int, default=1)
    cache_all.add_argument("--aggregation-device", default="cpu", metavar="cpu|auto|cuda[:N]")
    cache_all.add_argument("--areas", type=int, nargs="+", choices=range(1, 7),
                           help="Areas to cache; omitted means all six")
    for name, help_text in (
            ("geometry", "Project raw points and save visible pixel correspondences"),
            ("features", "Read saved geometry and build frozen teacher targets"),
            ("build", "Run geometry and features")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", required=True)
    verify = commands.add_parser("verify", help="Check source identity, arrays, and feature aggregation")
    verify.add_argument("--cache-root", required=True)
    verify.add_argument("--room-cache", required=True)
    verify.add_argument("--sample-points", type=int, default=128)
    export = commands.add_parser("export-targets", help="Export sparse NPZ targets for the load_targets loader")
    export.add_argument("--cache-root", required=True)
    export.add_argument("--room-cache", required=True)
    export.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "setup-teacher":
            from .teacher import setup_teacher
            result = setup_teacher(args.db_root)
        elif args.command == "area3":
            from .batch import generate_area3
            result = generate_area3(args.db_root, device=args.device)
        elif args.command == "prepare-all":
            from .full import prepare_all
            result = prepare_all(args.raw_root, args.room_cache_root)
        elif args.command == "cache-all":
            from .full import cache_all
            result = cache_all(args.raw_root, args.registered_root, args.room_cache_root,
                               args.output_root, args.torch_hub, device=args.device,
                               geometry_device=args.geometry_device, teacher_batch_size=args.teacher_batch_size,
                               aggregation_device=args.aggregation_device, areas=args.areas)
        elif args.command == "prepare":
            from .rooms import prepare_room
            prepare_room(args.raw_root, args.room_id, args.room_cache)
            result = dict(status="COMPLETE", room_id=args.room_id, room_cache=str(Path(args.room_cache).resolve()))
        elif args.command == "verify":
            from .verify import verify_cache
            result = verify_cache(args.cache_root, args.room_cache, sample_points=args.sample_points)
        elif args.command == "export-targets":
            result = export_room_targets(args.cache_root, args.room_cache, args.output)
        else:
            from .pipeline import build, build_features, build_geometry
            config = load_config(args.config)
            function = {"geometry": build_geometry, "features": build_features, "build": build}[args.command]
            metadata = function(config)
            result = dict(status=metadata["status"], room_id=metadata["room_id"],
                          output_root=config["output_root"], num_points=metadata["num_points"])
            if "coverage" in metadata:
                result["coverage"] = metadata["coverage"]
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"aligned_data: {error}\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
