"""Evaluate an exported VLA checkpoint; federation runs through `flwr run`."""

import argparse
import dataclasses
import logging
import time
from pathlib import Path

from decent_vla.model import build_backend_factory, resolve_device
from decent_vla.recipes import load_run_yaml, workdir
from decent_vla.support.eval_runner import run_eval
from decent_vla.support.personalized_eval import run_personalized_eval
from decent_vla.support.results import now_iso
from decent_vla.utils import check_checkpoint_identity


def main():
    """Evaluate the checkpoint `--ckpt` with the eval block of the run YAML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--output-dir", help="evaluation output folder; default <run>/eval"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = load_run_yaml(args.config)
    if cfg.eval is None:
        parser.error("the run YAML needs an eval block")
    if not args.ckpt.is_file():
        parser.error(f"checkpoint does not exist: {args.ckpt}")
    check_checkpoint_identity(cfg, args.ckpt, args.config)
    run_dir = args.ckpt.resolve().parent.parent
    # A relative folder in the run YAML belongs to the site's work folder, as the
    # run's other paths do; one given on the command line, to the shell's.
    configured = cfg.eval.output_dir and str(workdir() / cfg.eval.output_dir)
    cfg.eval.output_dir = args.output_dir or configured or str(run_dir / "eval")
    started, t0 = now_iso(), time.time()
    factory, _ = build_backend_factory(cfg, resolve_device(cfg.device))
    if cfg.eval.personalized:
        result = run_personalized_eval(
            cfg, factory, run_dir, cfg.eval.output_dir, ckpt_path=args.ckpt
        )
    else:
        result = run_eval(
            cfg,
            factory(),
            args.ckpt,
            run_dir,
            started,
            t0,
            dataclasses.asdict(cfg),
            args.config,
        )
    print(result)


if __name__ == "__main__":
    main()
