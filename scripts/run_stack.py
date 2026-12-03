"""Build the stacks in a config's `stacks` section from finished component runs.

    python scripts/run_stack.py --config configs/stage5.yaml
    python scripts/run_stack.py --config configs/stage5.yaml --datasets child --n 500 --stacks stack

No training: weights are fit on the components' saved validation NLL (PLAN.md P4). Each
stack is written to results/<stage>/<dataset>/n<n>/<stack>/seed<s>/ like any other run.
A setting whose component runs are not all finished is reported and skipped.
"""

from __future__ import annotations

import argparse
import itertools

from tabstruct.data.splits import make_splits
from tabstruct.stack_runs import build_stack, load_component
from tabstruct.utils import load_config, run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--datasets", nargs="+", help="only these datasets")
    parser.add_argument("--n", nargs="+", dest="ns", help="only these n values, e.g. 500 full")
    parser.add_argument("--seeds", nargs="+", type=int, help="only these seeds")
    parser.add_argument("--stacks", nargs="+", help="only these stacks")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip stacks that already wrote metrics.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    grid, stage, results = cfg["grid"], cfg["stage"], cfg["paths"]["results_dir"]
    stacks = {k: v for k, v in cfg["stacks"].items() if not args.stacks or k in args.stacks}
    clash = set(stacks) & set(grid["variants"])
    if clash:
        raise ValueError(f"stack names collide with grid variants: {sorted(clash)}")

    done = skipped = 0
    for dataset, spec in grid["datasets"].items():
        if args.datasets and dataset not in args.datasets:
            continue
        for n, seed in itertools.product(spec["n"], grid["seeds"]):
            if (args.ns and str(n) not in args.ns) or (args.seeds is not None and seed not in args.seeds):
                continue
            n_value = None if n == "full" else int(n)
            splits = None
            for name, stack in stacks.items():
                out = run_dir(results, stage, dataset, n_value, name, seed, create=False)
                if args.skip_existing and (out / "metrics.json").exists():
                    continue
                try:
                    components = [
                        load_component(run_dir(results, stage, dataset, n_value, v, seed, create=False))
                        for v in stack["components"]
                    ]
                except FileNotFoundError as error:
                    print(f"[skipped] {out}: {error}", flush=True)
                    skipped += 1
                    continue
                if splits is None:
                    splits = make_splits(dataset, n_value, seed, cfg)
                metrics = build_stack(name, components, stack["mode"], splits, cfg, out, seed)
                parts = ", ".join(f"{v} {x:.4f}" for v, x in metrics["component_nll_test"].items())
                print(f"{out}: test NLL {metrics['nll_test']:.4f} ({parts})", flush=True)
                done += 1
    print(f"{done} stacks built, {skipped} skipped")


if __name__ == "__main__":
    main()
