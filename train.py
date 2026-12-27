"""Train PRISM on prepared slides or cell regions."""
import argparse
from pathlib import Path

from prism.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", required=True, choices=["spot", "cell"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--val", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--check-only", action="store_true", help="Validate sample inputs without training")
    args = parser.parse_args()
    paths = [folder.resolve() for folder in args.train + args.val]
    if len(set(paths)) != len(paths):
        parser.error("Training and validation samples must be distinct and unique")
    if not args.check_only and (not args.output or args.output.exists()):
        parser.error("Provide a new --output directory")
    config = load_config(args.resolution, args.config)
    import torch
    from prism.trainer import fit

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    fit(config, args.train, args.val, args.output, device, args.check_only)


if __name__ == "__main__":
    main()
