#!/usr/bin/env python3
"""
Multi-Image Benchmarking Script

This script evaluates vision-language models on multi-image reference resolution tasks.
It loads datapoints with multiple images and questions, runs inference with specified models,
and evaluates the correctness of responses using LLM-based comparison.
"""

import asyncio
import logging
from pathlib import Path
import sys
from typing import List, Dict, Any
from datetime import datetime

from simple_parsing import ArgumentParser

# Setup path to allow imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from safetytooling.utils import utils
from src.benchmarking.config import BenchmarkConfig
from src.benchmarking.data_loading import (
    load_data_file,
    filter_datapoints,
    validate_datapoints_images,
    print_data_summary
)
from src.benchmarking.models import get_available_models, validate_model_for_images, get_model_config
from src.benchmarking.inference import MultiImageInference
from src.benchmarking.evaluation import CorrectnessEvaluator, print_evaluation_summary
from src.benchmarking.output import (
    create_result_row,
    save_results_to_csv,
    generate_output_filename,
    save_config_summary,
    save_summary_statistics,
    print_results_preview
)

logger = logging.getLogger(__name__)


async def run_benchmark(config: BenchmarkConfig) -> List[Dict[str, Any]]:
    """Run the full benchmarking pipeline."""

    # Initialize APIs
    logger.info("Initializing inference API...")
    inference_api = config.api

    logger.info("Initializing evaluation API...")
    evaluator = CorrectnessEvaluator(inference_api, config.evaluator_model)

    inference_engine = MultiImageInference(inference_api)

    # Load data
    logger.info("Loading benchmark data...")
    datapoints = load_data_file(config.data_file)
    print_data_summary(datapoints)

    # Filter data
    logger.info("Filtering datapoints...")
    filtered_datapoints = filter_datapoints(
        datapoints,
        categories=config.get_filtered_categories(),
        dataset_ids=config.get_filtered_dataset_ids(),
        max_image_count=config.max_image_count,
        max_datapoints=config.max_datapoints
    )

    # Validate images exist
    logger.info("Validating image files...")
    valid_datapoints = validate_datapoints_images(filtered_datapoints, config.data_dir)

    if not valid_datapoints:
        logger.error("No valid datapoints found after filtering!")
        return []

    logger.info(f"Running benchmark on {len(valid_datapoints)} datapoints with {len(config.models)} models")

    all_results = []

    # Process each model
    for model_id in config.models:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running inference with model: {model_id}")
        logger.info(f"{'='*60}")

        # Validate model support
        model_config = get_model_config(model_id)
        logger.info(f"Model config: {model_config}")

        # Filter datapoints by model's image capacity
        model_datapoints = [
            dp for dp in valid_datapoints
            if validate_model_for_images(model_id, dp.image_count)
        ]

        if len(model_datapoints) < len(valid_datapoints):
            skipped = len(valid_datapoints) - len(model_datapoints)
            logger.warning(f"Skipping {skipped} datapoints that exceed model's image limit")

        if not model_datapoints:
            logger.warning(f"No valid datapoints for model {model_id}")
            continue

        # Run inference
        logger.info(f"Running inference on {len(model_datapoints)} datapoints...")
        inference_results = await inference_engine.batch_infer(
            model_id=model_id,
            datapoints=model_datapoints,
            data_dir=config.data_dir,
            max_concurrent=config.max_concurrent,
            max_tokens=model_config.max_tokens,
            temperature=0.0
        )

        # Prepare evaluation data
        logger.info("Preparing evaluation data...")
        evaluation_data = []
        for datapoint, inference_answer, metadata in inference_results:
            evaluation_data.append((
                datapoint.question,
                inference_answer,
                datapoint.answer,
                f"Category: {datapoint.category}, Dataset: {datapoint.dataset_id}"
            ))

        # Run evaluation
        logger.info(f"Evaluating {len(evaluation_data)} responses...")
        evaluation_results = await evaluator.batch_evaluate(
            evaluation_data,
            max_concurrent=config.max_concurrent
        )

        # Combine results
        for (datapoint, inference_answer, metadata), (is_correct, reasoning) in zip(
            inference_results, evaluation_results
        ):
            result_row = create_result_row(
                datapoint=datapoint,
                model_id=model_id,
                inference_answer=inference_answer,
                is_correct=is_correct,
                reasoning=reasoning,
                metadata=metadata
            )
            all_results.append(result_row)

        # Print intermediate summary
        model_results = [r for r in all_results if r['model'] == model_id]
        model_accuracy = sum(1 for r in model_results if r['iscorrect']) / len(model_results) * 100
        logger.info(f"Model {model_id} accuracy: {model_accuracy:.1f}% ({sum(1 for r in model_results if r['iscorrect'])}/{len(model_results)})")

    return all_results


def setup_logging(config: BenchmarkConfig):
    """Setup logging configuration."""
    log_dir = config.output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"benchmark_{timestamp}.log"

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger.info(f"Logging to {log_file}")


def validate_config(config: BenchmarkConfig):
    """Validate the benchmark configuration."""
    # Check if models are supported
    available_models = get_available_models()
    invalid_models = [m for m in config.models if m not in available_models]

    if invalid_models:
        logger.error(f"Unsupported models: {invalid_models}")
        logger.error(f"Available models: {available_models}")
        raise ValueError(f"Unsupported models: {invalid_models}")

    # Check evaluator model
    if config.evaluator_model not in available_models:
        logger.error(f"Unsupported evaluator model: {config.evaluator_model}")
        raise ValueError(f"Unsupported evaluator model: {config.evaluator_model}")

    logger.info(f"Configuration validated successfully")
    logger.info(f"Models to test: {config.models}")
    logger.info(f"Evaluator model: {config.evaluator_model}")


async def main():
    """Main entry point for the benchmarking script."""

    # Parse command line arguments
    parser = ArgumentParser(description="Multi-Image Vision-Language Model Benchmark")
    parser.add_arguments(BenchmarkConfig, dest="config")
    args = parser.parse_args()
    config: BenchmarkConfig = args.config

    # Setup logging
    setup_logging(config)
    logger.info("Starting Multi-Image Benchmarking")

    # Setup environment (API keys, etc.)
    logger.info("Setting up environment...")
    utils.setup_environment(logging_level="info")

    # Setup experiment
    config.setup_experiment("multi_image_benchmark")

    # Validate configuration
    validate_config(config)

    # Save configuration
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_path = save_config_summary(config.to_dict(), config.output_dir, timestamp)

    try:
        # Run the benchmark
        logger.info("Starting benchmark execution...")
        results = await run_benchmark(config)

        if not results:
            logger.error("No results generated!")
            return 1

        # Print summary
        print_evaluation_summary(results)

        # Save results
        output_filename = generate_output_filename(
            prefix=config.output_csv_prefix,
            model_ids=config.models,
            suffix=""
        )
        output_path = config.output_dir / output_filename

        save_results_to_csv(
            results,
            output_path,
            include_reasoning=config.include_reasoning
        )

        # Save summary statistics
        save_summary_statistics(results, config.output_dir, timestamp)

        # Print preview of results
        print_results_preview(results)

        # Log final summary
        logger.info(f"\n{'='*60}")
        logger.info("BENCHMARK COMPLETED SUCCESSFULLY")
        logger.info(f"{'='*60}")
        logger.info(f"Total results: {len(results)}")
        logger.info(f"Models tested: {config.models}")
        logger.info(f"Results saved to: {output_path}")
        logger.info(f"Configuration saved to: {config_path}")

        # Log API costs if available
        if hasattr(config, 'api'):
            config.log_api_cost(metadata={"stage": "benchmark_completion"})

        return 0

    except Exception as e:
        logger.error(f"Benchmark failed with error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())