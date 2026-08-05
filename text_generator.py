"""Character-level text generation with a compact n-gram Markov model."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path


Model = dict[str, list[str]]


def build_model(text: str, order: int = 3) -> Model:
    if order < 1:
        raise ValueError("order must be at least 1")
    if len(text) <= order:
        raise ValueError("corpus must be longer than the model order")

    model: dict[str, list[str]] = defaultdict(list)
    padded = (" " * order) + text
    for index in range(len(padded) - order):
        context = padded[index:index + order]
        next_char = padded[index + order]
        model[context].append(next_char)
    return dict(model)


def weighted_choice(options: list[str], temperature: float) -> str:
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")

    counts: dict[str, int] = {}
    for option in options:
        counts[option] = counts.get(option, 0) + 1

    characters = list(counts.keys())
    weights = [count ** (1 / temperature) for count in counts.values()]
    return random.choices(characters, weights=weights, k=1)[0]


def generate_text(
    model: Model,
    seed: str,
    length: int = 300,
    order: int = 3,
    temperature: float = 1.0,
) -> str:
    if length < 0:
        raise ValueError("length must not be negative")

    output = seed
    context = ((" " * order) + seed)[-order:]
    for _ in range(length):
        options = model.get(context)
        if not options:
            context = random.choice(list(model.keys()))
            options = model[context]
        next_char = weighted_choice(options, temperature)
        output += next_char
        context = output[-order:]
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with a character-level Markov model.")
    parser.add_argument("--corpus", default="sample_corpus.txt", help="Path to a text corpus.")
    parser.add_argument("--seed", default="", help="Initial text prompt.")
    parser.add_argument("--length", type=int, default=300, help="Number of characters to generate.")
    parser.add_argument("--order", type=int, default=3, help="Number of context characters.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_path = Path(args.corpus)
    text = corpus_path.read_text(encoding="utf-8")
    model = build_model(text, order=args.order)
    print(generate_text(model, args.seed, args.length, args.order, args.temperature))


if __name__ == "__main__":
    main()
