"""List failed parallel-beam launches and whether the same case later completed."""

import json
from pathlib import Path

E = Path(__file__).resolve().parent
folders = ("harness", "tuning", "filters")


def reason(result):
    if "failure_reason" in result:
        return result["failure_reason"]
    trace = "\n".join(result.get("log_tails", []))
    hints = (
        ("works only with equally spaced angles", "LPRec requires uniformly sampled [0°, 180°) views"),
        ("CUFFT_INTERNAL_ERROR", "cuFFT internal error"),
        ("CUFFT_ALLOC_FAILED", "cuFFT allocation failure"),
        ("OutOfMemoryError", "GPU allocation failure"),
        ("out of memory", "out of memory"),
        ("No space left on device", "scratch filesystem full"),
        ("Killed", "worker killed"),
        ("ModuleNotFoundError", "Python module unavailable"),
        ("TypeError", "Python type error"),
        ("RuntimeError", "runtime error"),
        ("ValueError", "worker validation or input error"),
    )
    for term, label in hints:
        if term.lower() in trace.lower():
            return label
    return "Worker exit " + ", ".join(map(str, result.get("exit_codes", [])))


def main():
    print("# Failed parallel-beam launches\n")
    print(
        "The linked records include the failure category extracted from each worker log. The last column counts successful repeats of the same case across all timing series. Pilot runs were scheduled for one repeat.\n"
    )
    print(
        "| Case | Series | Job, repeat | Recorded failure | Successful repeats |\n|---|---|---|---|---:|"
    )
    for folder in folders:
        for p in sorted((E / folder).glob("*/rep*.failed.json")):
            d = json.loads(p.read_bytes())
            case = d["case"]["id"]
            success = {k.stem for f in folders for k in (E / f / case).glob("rep[123].json")}
            print(
                f"| [{case}]({p.relative_to(E)}) | {folder} | {d['slurm_job']}, {d['rep']} | {reason(d)} | {len(success)} |"
            )


if __name__ == "__main__":
    main()
