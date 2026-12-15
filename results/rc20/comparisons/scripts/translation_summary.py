"""Combine the three interleaved timing blocks and score each saved pose fit."""

import json
from pathlib import Path
from statistics import median

J = Path(__file__).resolve().parents[1] / "json"
OUT = J / "align-paired"


def value(path):
    return json.loads(path.read_text())


def main():
    blocks = [J / f"align-r{i}" for i in (1, 2, 3)]
    tag = "720-256-256.json"
    tj = []
    tp = []
    scores = {}
    for i, base in enumerate(blocks, 1):
        a, b = [value(base / f"{n}-{tag}") for n in ("tomojax", "tomopy")]
        sc = value(base / f"score-{tag}")
        assert [r["cold"] for r in a] == [True, False]
        assert {r["block"] for r in a + b} == {i}
        assert {r["run"] for r in b} == (
            {"joint-default", "seq-default", "joint-demo"}
            if i == 1
            else {"joint-default", "seq-default"}
        )
        for name, val in sc.items():
            scores.setdefault(name, []).append(val)
        tj.extend(a)
        tp.extend(b)
    assert len({r["job"] for r in tj + tp}) == 1
    OUT.mkdir(exist_ok=True)
    for n, d in (
        ("tomojax", tj),
        ("tomopy", tp),
        (
            "score",
            {k: [median(v) for v in zip(*values, strict=True)] for k, values in scores.items()},
        ),
    ):
        (OUT / f"{n}-{tag}").write_text(json.dumps(d, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
