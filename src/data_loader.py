"""
Data Loader — Loads and formats the reasoning dataset for the Latent Bridge.

The JSON dataset format is expected to be:
[
    {
        "prompt_A": "role + context for agent A",
        "prompt_B": "role + context for agent B",
        "target": "correct answer"
    },
    ...
]
"""

import json
import random
from pathlib import Path


def load_data(
    source: str = "reasoning_dataset.json",
    max_samples: int = None,
    role_A: str = "",
    role_B: str = "",
    shuffle: bool = True,
    seed: int = 42,
) -> list[dict]:
    """
    Loads the custom JSON dataset.

    Args:
        source: Path to the JSON file
        max_samples: Maximum number of samples
        role_A: Agent A role (system prompt)
        role_B: Agent B role (system prompt)
        shuffle: If True, shuffles the examples
        seed: Seed for reproducibility
    """
    if not Path(source).exists():
        raise FileNotFoundError(f"Dataset '{source}' not found.")

    with open(source, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for item in data:
        prompt_A = item.get("input_A", item.get("prompt_A", ""))
        prompt_B = item.get("input_B", item.get("prompt_B", ""))
        target = item["target"]

        if role_A:
            prompt_A = f"{role_A}\n\n{prompt_A}"
        if role_B:
            prompt_B = f"{role_B}\n\n{prompt_B}"

        samples.append({
            "prompt_A": prompt_A,
            "prompt_B": prompt_B,
            "target": target,
        })

    if max_samples:
        samples = samples[:max_samples]

    if shuffle:
        random.seed(seed)
        random.shuffle(samples)

    print(f"[DataLoader] Loaded {len(samples)} samples from {source}")
    return samples


def preview_dataset(data: list[dict], n: int = 3):
    """Shows N samples from the dataset for verification."""
    print(f"\n{'=' * 60}")
    print(f"  DATASET PREVIEW ({len(data)} total samples)")
    print(f"{'=' * 60}")

    for i, sample in enumerate(data[:n]):
        print(f"\n--- Sample {i + 1} ---")
        print(f"  AGENT A: {sample['prompt_A'][:200]}...")
        print(f"  AGENT B: {sample['prompt_B'][:200]}...")
        print(f"  TARGET:   {sample['target'][:100]}...")
    print()


if __name__ == "__main__":
    # Quick test
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="reasoning_dataset.json")
    parser.add_argument("--max-samples", type=int, default=10)
    args = parser.parse_args()

    data = load_data(
        source=args.source,
        max_samples=args.max_samples,
    )
    preview_dataset(data)
