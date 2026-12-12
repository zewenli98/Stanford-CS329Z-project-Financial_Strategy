"""Resume full runs stopped by a transient provider response using the original shared hard cap."""

import concurrent.futures
import os
import subprocess
import sys
import time

from design import HERE

TRANSIENT = (
    "http_502_unknown",
    "http_503_unknown",
    "http_429_unknown",
    "http_500_unknown",
    "Earlier request stopped this run",
    "ReadTimeout",
    "RemoteProtocolError",
    "ConnectTimeout",
    "http_200_unknown",
)


def recover(path):
    model, seed = path.parent.parent.name, path.parent.name
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1")
    with path.open("a", encoding="utf8") as out:
        print("RESUME: prior unknown reservations retained", file=out, flush=True)
        command = [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            "-u",
            str(HERE / "run.py"),
            "full",
            model,
            seed,
            "--workers",
            "7",
            "--retries",
            "2",
        ]
        code = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, env=env).returncode
    print("resume", model, seed, code, flush=True)


def main():
    root = HERE / "local/full"
    active = {}
    stopped = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        while True:
            for log in root.glob("*/*/manager.log"):
                if (log.parent / "native.json").exists():
                    continue
                if log in active and not active[log].done():
                    continue
                lines = log.read_text(encoding="utf8", errors="replace").splitlines()
                if not lines or not lines[-1].startswith("HALT"):
                    continue
                if not any(t in lines[-1] for t in TRANSIENT):
                    continue
                if stopped.get(log, 0) >= 3:
                    continue
                stopped[log] = stopped.get(log, 0) + 1
                active[log] = pool.submit(recover, log)
            # Signal is written by the supervisor after all registered jobs have resolved.
            if (root / "stop_recovery").exists():
                break
            time.sleep(25)


if __name__ == "__main__":
    main()
