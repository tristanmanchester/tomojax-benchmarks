"""Audit the immutable records and regenerate all numerical reports on CPU."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RC = Path("results/rc20")
COMPARISONS = RC / "comparisons/json"


def verify_files():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {name}")


def outputs():
    yield from (ROOT / RC).glob("*.md")
    yield from (ROOT / RC / "figures").glob("*.png")
    yield from (ROOT / "results/supplement").iterdir()
    yield ROOT / RC / "speed.json"
    yield ROOT / COMPARISONS / "summary.json"
    yield ROOT / COMPARISONS / "center-summary.json"
    yield from (ROOT / COMPARISONS / "align-paired").glob("*.json")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the scientific checks execute.")
    verify_files()
    for folder in ("benchmarks", "figures", "results", "reproduce"):
        for script in (ROOT / folder).rglob("*.py"):
            compile(script.read_bytes(), str(script), "exec")
    with tempfile.TemporaryDirectory() as temp:
        sandbox = Path(temp)
        for folder in ("results", "datasets", "figures"):
            shutil.copytree(
                ROOT / folder,
                sandbox / folder,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        targets = {p.relative_to(ROOT) for p in outputs() if p.is_file()}
        for name in targets:
            (sandbox / name).unlink()
        env = dict(
            os.environ,
            PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            C=temp,
            NEXUS=temp,
            HELDOUT=temp,
            PER_MODEL="24",
            MPLCONFIGDIR=temp,
        )
        subprocess.run(
            [sys.executable, ROOT / "benchmarks/comparisons/heldout.py", "plan"],
            env=env,
            cwd=sandbox,
            check=True,
        )
        if (sandbox / "plan.json").read_bytes() != (
            ROOT / "datasets/centers/plan.json"
        ).read_bytes():
            raise SystemExit("Seeded scan settings differ from the frozen plan.")
        subprocess.run(
            ["bash", ROOT / "reproduce/build.sh"], cwd=sandbox, env=env, check=True
        )
        for name in sorted(targets):
            actual = (sandbox / name).read_bytes()
            expected = (ROOT / name).read_bytes()
            if name.suffix == ".png":
                # Rasterization may differ with fonts and system libraries.
                from PIL import Image

                with Image.open(sandbox / name) as image:
                    image.load()
            elif name.suffix == ".json":
                if json.loads(actual) != json.loads(expected):
                    raise SystemExit(f"Derived data differ: {name}")
            elif actual != expected:
                raise SystemExit(f"Report differs: {name}")
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        for name in targets:
            target = build / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sandbox / name, target)
        print(f"Verified checksums and regenerated {len(targets)} files under build/.")
        print(
            "Reports match byte for byte. Derived JSON matches by value. PNGs decoded successfully."
        )


if __name__ == "__main__":
    main()
