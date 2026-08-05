# Character-Level Text Generation

A lightweight character-level text generation project that learns transition probabilities from a training corpus and generates new text one character at a time. It is intentionally dependency-light so the project is easy to run, inspect, and discuss in a portfolio.

## Features

- Cleans and tokenizes raw text at the character level.
- Trains an n-gram Markov model from a local corpus.
- Generates configurable text from a seed prompt.
- Includes a Jupyter Notebook version for walkthroughs and experimentation.

## Tech Stack

- Python 3.10+
- Standard library implementation
- Jupyter Notebook

## Quick Start

```bash
python text_generator.py --corpus sample_corpus.txt --seed "The " --length 300
```

Example output will vary because generation is probabilistic.

## Optional Arguments

```text
--corpus      Path to a plain text training file.
--seed        Starting text used to warm up generation.
--length      Number of characters to generate.
--order       Number of prior characters used as model context.
--temperature Higher values increase variety; lower values make output more conservative.
```

## Project Structure

```text
text_generator.py
sample_corpus.txt
notebooks/character_level_text_generation.ipynb
requirements.txt
```

## Notes

This project uses a transparent Markov model rather than a neural network so the core character-generation mechanics are visible in a compact portfolio project. The same README can be extended later if a TensorFlow or Keras LSTM version is added.
