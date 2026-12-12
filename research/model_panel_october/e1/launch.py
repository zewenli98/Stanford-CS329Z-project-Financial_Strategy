"""Bound concurrent independent manager runs, retaining separate complete output and logs."""

import argparse
import concurrent.futures
import os
import subprocess
import sys
import time

from design import HERE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["smoke", "full"])
    p.add_argument("models", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[329])
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--retries", type=int, default=0)
    a = p.parse_args()
    if not 1 <= a.parallel <= 16 or not 1 <= a.workers <= 10:
        raise ValueError("Job bounds exceeded")

    def task(job):
        key, seed = job
        path = HERE / "local" / a.phase / key / str(seed)
        path.mkdir(parents=True, exist_ok=True)
        args = [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            "-u",
            str(HERE / "run.py"),
            a.phase,
            key,
            str(seed),
            "--workers",
            str(a.workers),
            "--retries",
            str(a.retries),
        ]
        env = dict(
            os.environ, OPENBLAS_NUM_THREADS="1", POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1"
        )
        start = time.monotonic()
        with (path / "manager.log").open("a", encoding="utf8") as h:
            code = subprocess.run(args, stdout=h, stderr=subprocess.STDOUT, env=env).returncode
        print(a.phase, key, seed, code, round(time.monotonic() - start, 1), flush=True)
        return code

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as pool:
        jobs = [(key, seed) for seed in a.seeds for key in a.models]
        codes = list(pool.map(task, jobs))
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
