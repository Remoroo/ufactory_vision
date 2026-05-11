"""Locked dispatcher for the ufactory_vision benchmark.

Modes:
  iterate  (default) — run one full engine iteration: collect → finetune → eval
  collect            — run N jittered training trials, append to replay buffer
  finetune           — heads-only fine-tune of GGCNN on the replay buffer
  eval               — run the locked deterministic panel (currently 20 trials;
                        see `poses.py:N_POSES_PER_OBJECT`), append a row to
                        results.tsv
  demo               — call the original example/zed/run_zed_grasp.py for manual
                       sanity-checking (untouched baseline behaviour)

Usage examples:
  python run.py                                      # one full iteration
  python run.py --mode eval                          # eval only
  python run.py --mode collect --n-trials 200
  python run.py --mode iterate --description "lr=1e-4, freeze=conv-stack"
  python run.py --dry-run                            # no hardware (synthetic)

The engine's per-iteration commit message becomes `--description`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Local-path imports (this folder is the workflow root).
sys.path.insert(0, str(Path(__file__).parent))

from harness import TrialHarness
from policy.ggcnn_head import load_policy

ROOT = Path(__file__).parent


def _make_harness(args) -> TrialHarness:
    return TrialHarness(
        policy_loader=load_policy,
        robot_ip=args.robot_ip,
        camera_sn=args.camera_sn,
        dry_run=args.dry_run,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="ufactory_vision dispatcher")
    p.add_argument("--mode", choices=["iterate", "collect", "finetune", "eval", "demo"],
                   default="iterate")
    p.add_argument("--n-trials", type=int, default=200,
                   help="trials in collect mode (default 200)")
    p.add_argument("--description", type=str, default="",
                   help="appended to results.tsv as the row description")
    p.add_argument("--robot-ip", default="192.168.10.214")
    p.add_argument("--camera-sn", type=int, default=51737264)
    p.add_argument("--dry-run", action="store_true",
                   help="skip hardware; emit synthetic outcomes (plumbing test)")
    args = p.parse_args()

    if args.mode == "demo":
        # Pure pass-through to the bundled demo entry point.
        import runpy
        demo_path = (
            ROOT / "ggcnn_grasping_demo" / "example" / "zed" / "run_zed_grasp.py"
        )
        sys.argv = ["run_zed_grasp.py", args.robot_ip, "--camera-sn", str(args.camera_sn)]
        runpy.run_path(str(demo_path), run_name="__main__")
        return 0

    harness = _make_harness(args)

    try:
        harness.setup()

        if args.mode == "collect":
            from training.collect import collect
            print(f"[run] collect mode: {args.n_trials} trials")
            collect(harness, n_trials=args.n_trials)

        elif args.mode == "finetune":
            from training.finetune import finetune
            print("[run] finetune mode")
            finetune()

        elif args.mode == "eval":
            from eval import run_eval
            run_eval(harness, description=args.description or "eval-only")

        elif args.mode == "iterate":
            from training.collect import collect
            from training.finetune import finetune
            from eval import run_eval

            t0 = time.monotonic()
            print("[run] iterate: collect →", args.n_trials, "trials")
            collect(harness, n_trials=args.n_trials)

            print("[run] iterate: finetune")
            finetune()

            print("[run] iterate: eval (locked panel)")
            outcome = run_eval(
                harness,
                description=args.description or f"iterate at {time.strftime('%Y-%m-%d %H:%M')}",
            )
            print(f"[run] iterate done in {time.monotonic() - t0:.1f}s  "
                  f"status={outcome['status']}  "
                  f"success_rate={outcome['agg']['success_rate']:.3f}")

    finally:
        harness.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
