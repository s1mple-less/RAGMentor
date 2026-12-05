"""Keep the resumable experiment runner alive until every config is complete."""

import json
import subprocess
import sys
from pathlib import Path

COURSE = Path(__file__).resolve().parent
ASSETS = COURSE.parent.parent / "RAGAssets"
RUN = "full3219-ablation-v1"
CONFIGS = ["no_rag", "vector_top4", "hybrid_top4", "hybrid_top1", "hybrid_rerank"]


def main():
    gold = ASSETS / "data" / "cmrc2018" / "eval" / "test.jsonl"
    total = len([line for line in gold.read_text(encoding="utf-8").splitlines() if line.strip()])
    out = ASSETS / "experiments" / RUN
    while True:
        remaining = []
        for name in CONFIGS:
            predictions = out / name / "predictions.jsonl"
            done = 0
            if predictions.exists():
                done = len([line for line in predictions.read_text(encoding="utf-8").splitlines() if line.strip()])
            if done < total:
                remaining.append(name)
        if not remaining:
            print("ALL CONFIGS COMPLETE", flush=True)
            return
        print("Remaining:", remaining, flush=True)
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(COURSE / "run_experiments.py"),
             "--knowledge", "full", "--test-set", "full", "--run-name", RUN,
             "--configs", *remaining],
            cwd=str(COURSE),
        )
        if result.returncode != 0:
            print("Runner exited", result.returncode, "- retrying remaining configs", flush=True)


if __name__ == "__main__":
    main()
