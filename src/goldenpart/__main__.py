"""Command line entry point: bench, figures, inspect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="goldenpart")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("bench", "figures", "inspect"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path.cwd())
        if name == "inspect":
            p.add_argument("image", type=Path)
    args = parser.parse_args()
    if args.cmd == "bench":
        from .bench import run

        r = run(args.root)
        rows = {
            **{n: b["network"] for n, b in r["baselines"].items()},
            "Network alone": r["mean"]["network"],
            "Network + gauge": r["mean"]["station"],
            **r["edge"],
        }
        for name, row in rows.items():
            print(
                f"{name:36s} AUROC {row['auroc']:.3f}   defects caught {row['caught']:6.1%}   "
                f"good parts rejected {row['false_rejects']:5.1%}"
            )
    elif args.cmd == "figures":
        from .figures import write

        write(args.root, json.loads((args.root / "results/metrics.json").read_text()))
    else:
        from .service import inspect

        print(json.dumps(inspect(args.image.read_bytes(), args.root), indent=2))


if __name__ == "__main__":
    main()
