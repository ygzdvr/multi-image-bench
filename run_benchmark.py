#!/usr/bin/env python3
"""
Main script to run multi-image benchmarking.

Usage examples:

# Run with default settings (gpt-4o-mini and claude-3-haiku-20240307)
python run_benchmark.py

# Run specific models
python run_benchmark.py --models gpt-4o claude-3-sonnet-20240229

# Filter by categories
python run_benchmark.py --categories "image_reference" "spatial_reasoning"

# Filter by image count
python run_benchmark.py --max_image_count 3

# Limit datapoints for testing
python run_benchmark.py --max_datapoints 10

# Use different evaluator model
python run_benchmark.py --evaluator_model gpt-4o

# Adjust concurrency
python run_benchmark.py --max_concurrent 10

# Custom output directory
python run_benchmark.py --output_dir results/experiment_1

# Combine multiple options
python run_benchmark.py \
    --models gpt-4o-mini claude-3-haiku-20240307 \
    --categories image_reference \
    --max_image_count 5 \
    --max_datapoints 50 \
    --max_concurrent 3 \
    --output_dir results/pilot_study
"""

import sys
import asyncio
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from benchmarking.benchmark import main

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))