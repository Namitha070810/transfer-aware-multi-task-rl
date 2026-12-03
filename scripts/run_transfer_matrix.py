"""Run the offline transfer matrix (M7a): pre-train + scratch jobs, then transfer jobs, then summarise.
PYTHONPATH=. python scripts/run_transfer_matrix.py --seeds 0,1,2 --parallel 8
Completed jobs are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.transfer import offline_matrix as om


def cost(j: dict) -> int:
    return om.K_SRC[j["src"]] if j["kind"] == "pretrain" else om.B_TGT[j["tgt"]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--setup", default="A4", choices=sorted(om.SETUPS))
    a = p.parse_args()
    om.use_setup(a.setup)
    tag = "" if a.setup == "A4" else f"_{a.setup.lower()}"
    seeds = [int(s) for s in a.seeds.split(",")]

    if not a.summarize_only:
        p1, p2 = om.jobs(seeds)
        with ProcessPoolExecutor(a.parallel, mp_context=mp.get_context("spawn")) as ex:
            for phase, batch in (("phase 1 (pretrain + scratch)", p1), ("phase 2 (transfer)", p2)):
                t0 = time.time()
                futs = {ex.submit(om.run_job, j): j for j in sorted(batch, key=cost, reverse=True)}
                for n, f in enumerate(as_completed(futs), 1):
                    f.result()
                    print(f"[{phase}] {n}/{len(batch)} done  {(time.time() - t0) / 60:.1f} min", flush=True)

    cells, summary = om.summarize(seeds)
    os.makedirs("reports", exist_ok=True)
    cells.to_csv(f"reports/transfer{tag}_cells_per_seed.csv", index=False)
    summary.to_csv(f"reports/transfer{tag}_matrix_summary.csv", index=False)
    M = om.to_matrix(summary)
    np.save(f"{om.ROOT}/matrix.npy", M)
    json.dump(om.TASKS, open(f"{om.ROOT}/matrix_tasks.json", "w"))
    mat = pd.DataFrame(M, index=om.TASKS, columns=om.TASKS)
    mat.to_csv(f"reports/transfer{tag}_matrix.csv")
    print(mat.round(3).to_string())
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
