"""Rebuild the study's auxiliary Python runtime from this repository's Git history."""

import argparse
import io
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIN = "68868a0162d1232eb308f88293703710d97059a7"
DESTINATION = ROOT / "tmp" / "rosina-optimization"


def build(stage):
    archived = subprocess.check_output(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-C",
            str(ROOT),
            "archive",
            "--format=zip",
            PIN,
            "configs",
            "scripts",
            "src",
        ]
    )
    with zipfile.ZipFile(io.BytesIO(archived)) as source:
        source.extractall(stage)

    # A staging directory inside a checkout must still be treated as a plain directory
    # by git apply. Disabling CRLF conversion here makes the patch portable across OSes.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(stage.parent)}
    patch = (HERE / "native-runtime.patch").read_bytes().replace(b"\r\n", b"\n")
    subprocess.run(
        ["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", "-"],
        input=patch,
        cwd=stage,
        env=env,
        check=True,
    )
    # Original archive and config receipts hash the Windows checkout bytes.
    for path in stage.rglob("*"):
        if path.is_file():
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    for path in (HERE / "overlay" / "scripts").glob("*.py"):
        (stage / "scripts" / path.name).write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def install(stage, destination, check_only):
    required = sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())
    missing = []
    for relative in required:
        target = destination / relative
        if not target.exists():
            missing.append(relative)
        elif not target.is_file() or target.read_bytes() != (stage / relative).read_bytes():
            raise SystemExit(f"Existing runtime differs at {target}. No files were installed.")
    if check_only and missing:
        raise SystemExit(f"Runtime is missing {len(missing)} files, including {missing[0]}.")
    for relative in missing:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = (stage / relative).read_bytes()
        # Both operations publish without replacing a concurrent installer's copy.
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            pending = Path(folder) / "pending"
            pending.write_bytes(expected)
            try:
                if os.name == "nt":
                    pending.rename(target)
                else:
                    os.link(pending, target)
            except FileExistsError:
                if target.read_bytes() != expected:
                    raise SystemExit(f"Conflicting runtime file appeared at {target}.") from None
    return len(required), len(missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        default=DESTINATION,
        help="Use a separate directory to inspect the reconstructed runtime.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare existing runtime files without installing any.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder).resolve()
        build(stage)
        checked, added = install(stage, args.destination.resolve(), args.check)
    print(f"Verified {checked} runtime files at {args.destination}. Installed {added}.")


if __name__ == "__main__":
    main()
