"""Launch scheduler x seed runs in parallel (one thread each). Finished runs are skipped, so a
sweep interrupted by a crash or reboot can be restarted with the same command.
PYTHONPATH=. python scripts/run_sweep.py --experiment main --schedulers random,uniform --seeds 0,1,2 \
    --parallel 8 --override trainer.total_steps=200000
Use --dry-run to print the commands.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from src.utils.checkpoints import is_done, prune_checkpoints


def plan(experiment, schedulers, seeds, overrides, out_root="results/runs") -> list[dict]:
    jobs = []
    for sched in schedulers:
        for s in seeds:
            out = f"{out_root}/{experiment}/{sched}_s{s}"
            cmd = [sys.executable, "scripts/run_experiment.py", f"scheduler={sched}", f"seed={s}",
                   f"experiment={experiment}", f"out_root={out_root}", *overrides]
            jobs.append({"out": out, "cmd": cmd, "done": is_done(out)})
    return jobs


def run(job: dict, keep_ckpt: bool) -> int:
    os.makedirs(job["out"], exist_ok=True)
    with open(f"{job['out']}/stdout.log", "w") as f:
        rc = subprocess.run(job["cmd"], stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": ".", "PYTHONWARNINGS": "ignore"}).returncode
    if rc == 0 and not keep_ckpt:
        prune_checkpoints(job["out"])
    return rc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--schedulers", required=True)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--out-root", default="results/runs", help="where runs are written and looked for")
    p.add_argument("--override", nargs="*", default=[])
    p.add_argument("--keep-checkpoints", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    jobs = plan(a.experiment, a.schedulers.split(","), [int(s) for s in a.seeds.split(",")], a.override,
                out_root=a.out_root)
    todo = [j for j in jobs if not j["done"]]
    print(f"{len(jobs)} runs planned, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if a.dry_run:
        for j in todo:
            print(" ".join(j["cmd"]))
        return
    with ThreadPoolExecutor(a.parallel) as ex:
        for j, rc in zip(todo, ex.map(lambda j: run(j, a.keep_checkpoints), todo)):
            print(("ok     " if rc == 0 else f"FAILED({rc}) ") + j["out"], flush=True)


if __name__ == "__main__":
    main()
