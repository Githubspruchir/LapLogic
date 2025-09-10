from __future__ import annotations
import json
from pathlib import Path

from .config import MODELS_DIR


def main():
    metrics_file = MODELS_DIR / "metrics.json"
    if not metrics_file.exists():
        print("No metrics.json found. Train first with src.train.")
        return
    metrics = json.loads(metrics_file.read_text())
    print("=== Training Metrics ===")
    for split in ("train", "val"):
        if split in metrics:
            print(f"\n{split.upper()}:")
            for k, v in metrics[split].items():
                print(f"  {k:8s}: {v:.4f}")
    print("\nTargets trained:", metrics.get("targets_trained"))
    print("Best iteration:", metrics.get("best_iteration"))
    print("n_estimators:", metrics.get("n_estimators"))


if __name__ == "__main__":
    main()
