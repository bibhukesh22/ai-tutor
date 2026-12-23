"""Sweep retrieval cutoffs on saved evaluation scores without rerunning Ollama."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import MIN_SIM, MIN_IMAGE_SIM, KEYWORD_GATE


def calibrate(logs):
    suites = json.loads((ROOT / "tests/golden.json").read_text())
    expected = {(name, case["question"]): case for name, cases in suites.items() for case in cases}
    text, images = [], []
    seen = set()
    for path in logs:
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            key = row["book"], row["question"]
            if key in seen:
                raise ValueError(f"Duplicate evaluation: {key}")
            seen.add(key)
            case, debug = expected[key], row["debug"]
            score = debug["top_similarity"]
            if score is None:
                continue
            text.append((score, debug["keyword_hit"], bool(case["fact"])))
            if case["fact"] and row["citation"]:
                images.append((debug.get("candidate_score", -1), debug.get("candidate_id"),
                               case["figures"] or [None]))
    if not text or not images:
        raise ValueError("Run a complete evaluation first")

    def sweep(name, current, total, metric):
        grid = {n / 100 for n in range(50, 96)} | {current}
        best = max(grid, key=lambda t: (metric(t), -abs(t-current), t))
        print(f"{name}={best:.2f} ({metric(best)}/{total}, current {current:.2f}: {metric(current)}/{total})")

    sweep("MIN_SIM", MIN_SIM, len(text), lambda t: sum(
        ((score >= t and (hit or score >= KEYWORD_GATE)) == positive)
        for score, hit, positive in text))
    sweep("MIN_IMAGE_SIM", MIN_IMAGE_SIM, len(images), lambda t: sum(
        (fig if score >= t else None) in allowed for score, fig, allowed in images))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    calibrate(parser.parse_args().logs)
