"""Build and verify deterministic 4SAIL corpora from the project root."""

import argparse
from pathlib import Path

from .corpus import build, verify
from .languages import DOCS, SPEC


def report(path, manifest):
    print(path, manifest["fingerprint"], flush=True)
    for name, info in manifest["files"].items():
        if name.endswith("/train.txt"):
            mi = info["mutual_information_bits"]
            print(
                f"{name[:3]}  {len(info['documents'])} documents  {info['symbols']:,} symbols  "
                f"oracle {info['oracle_bits_per_symbol']:.4f}  MI(1) {mi['1']:.4f}  MI(128) {mi['128']:.4f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    create = actions.add_parser("build")
    create.add_argument("--scale", choices=SPEC["training_documents"], required=True)
    create.add_argument("--topology", choices=DOCS["topologies"], required=True)
    create.add_argument("--root", type=Path, default=Path("runs/4SAIL/v1"))
    check = actions.add_parser("verify")
    check.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        report(*build(args.root, args.scale, args.topology))
    else:
        report(args.path, verify(args.path))


if __name__ == "__main__":
    main()
