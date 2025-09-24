"""Output utilities for benchmarking results."""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

from .data_loading import DataPoint

logger = logging.getLogger(__name__)


def create_result_row(
    datapoint: DataPoint,
    model_id: str,
    inference_answer: str,
    is_correct: bool,
    reasoning: str,
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Create a result row for CSV output."""
    row = {
        'datapoint_id': datapoint.id,
        'image_count': datapoint.image_count,
        'dataset_id': datapoint.dataset_id,
        'question': datapoint.question,
        'inference_answer': inference_answer,
        'correct_answer': datapoint.answer,
        'category': datapoint.category,
        'model': model_id,
        'iscorrect': is_correct,
        'reasoning': reasoning,
    }

    # Add metadata fields if provided
    if metadata:
        # Add cost information
        if 'cost' in metadata and metadata['cost'] is not None:
            row['cost'] = metadata['cost']
        else:
            row['cost'] = 0.0

        # Add stop reason
        if 'stop_reason' in metadata:
            row['stop_reason'] = metadata['stop_reason']

        # Add error information if present
        if 'error' in metadata:
            row['error'] = metadata['error']

    return row


def save_results_to_csv(
    results: List[Dict[str, Any]],
    output_path: Path,
    include_reasoning: bool = True
) -> None:
    """Save results to CSV file."""
    if not results:
        logger.warning("No results to save")
        return

    # Define column order
    columns = [
        'datapoint_id',
        'image_count',
        'dataset_id',
        'question',
        'inference_answer',
        'correct_answer',
        'category',
        'model',
        'iscorrect',
        'cost',
        'stop_reason'
    ]

    if include_reasoning:
        columns.append('reasoning')

    # Add any additional columns present in the data
    additional_columns = set()
    for result in results:
        additional_columns.update(result.keys())
    additional_columns = additional_columns - set(columns)
    columns.extend(sorted(additional_columns))

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write CSV
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=columns)
        writer.writeheader()

        for result in results:
            # Only include columns that exist in the result
            filtered_result = {col: result.get(col, '') for col in columns}
            writer.writerow(filtered_result)

    logger.info(f"Results saved to {output_path}")
    logger.info(f"Total results: {len(results)}")


def generate_output_filename(
    prefix: str = "benchmark_results",
    model_ids: Optional[List[str]] = None,
    suffix: str = ""
) -> str:
    """Generate timestamped output filename."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename_parts = [prefix, timestamp]

    if model_ids:
        # Include model names in filename (shortened)
        model_str = "_".join(model_ids)
        # Shorten model names for filename
        model_str = model_str.replace("claude-3-", "c3-")
        model_str = model_str.replace("-20240229", "")
        model_str = model_str.replace("-20240307", "")
        model_str = model_str.replace("-20241022", "")
        model_str = model_str.replace("gpt-4o-mini", "gpt4om")
        model_str = model_str.replace("gpt-4o", "gpt4o")
        model_str = model_str.replace("gemini-1.5-", "gem15-")

        if len(model_str) > 50:  # Truncate if too long
            model_str = model_str[:47] + "..."

        filename_parts.append(model_str)

    if suffix:
        filename_parts.append(suffix)

    return "_".join(filename_parts) + ".csv"


def save_config_summary(
    config_dict: Dict[str, Any],
    output_dir: Path,
    timestamp: Optional[str] = None
) -> Path:
    """Save configuration summary to JSON file."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    config_filename = f"config_{timestamp}.json"
    config_path = output_dir / config_filename

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2, default=str)

    logger.info(f"Configuration saved to {config_path}")
    return config_path


def save_summary_statistics(
    results: List[Dict[str, Any]],
    output_dir: Path,
    timestamp: Optional[str] = None
) -> Path:
    """Save summary statistics to JSON file."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    from .evaluation import (
        calculate_overall_accuracy,
        calculate_accuracy_by_category,
        calculate_accuracy_by_image_count
    )

    # Calculate statistics
    stats = {
        'total_datapoints': len(results),
        'overall_accuracy': calculate_overall_accuracy(results),
        'accuracy_by_category': calculate_accuracy_by_category(results),
        'accuracy_by_image_count': calculate_accuracy_by_image_count(results),
        'models_tested': list(set(result.get('model', '') for result in results)),
        'categories_tested': list(set(result.get('category', '') for result in results)),
        'image_count_range': {
            'min': min(result.get('image_count', 0) for result in results) if results else 0,
            'max': max(result.get('image_count', 0) for result in results) if results else 0
        }
    }

    # Add cost information if available
    costs = [result.get('cost', 0) for result in results if result.get('cost') is not None]
    if costs:
        stats['total_cost'] = sum(costs)
        stats['average_cost_per_datapoint'] = sum(costs) / len(costs)

    # Add error analysis
    errors = [result for result in results if result.get('error')]
    stats['error_count'] = len(errors)
    stats['error_rate'] = (len(errors) / len(results)) * 100 if results else 0

    summary_filename = f"summary_{timestamp}.json"
    summary_path = output_dir / summary_filename

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(summary_path, 'w') as f:
        json.dump(stats, f, indent=2, default=str)

    logger.info(f"Summary statistics saved to {summary_path}")
    return summary_path


def print_results_preview(results: List[Dict[str, Any]], num_examples: int = 5):
    """Print a preview of results."""
    if not results:
        logger.info("No results to preview")
        return

    logger.info(f"Results preview (showing first {min(num_examples, len(results))} examples):")

    for i, result in enumerate(results[:num_examples]):
        logger.info(f"\nExample {i+1}:")
        logger.info(f"  ID: {result.get('datapoint_id', 'N/A')}")
        logger.info(f"  Model: {result.get('model', 'N/A')}")
        logger.info(f"  Category: {result.get('category', 'N/A')}")
        logger.info(f"  Images: {result.get('image_count', 'N/A')}")
        logger.info(f"  Correct: {result.get('iscorrect', 'N/A')}")
        logger.info(f"  Question: {result.get('question', 'N/A')[:100]}...")
        logger.info(f"  Model Answer: {result.get('inference_answer', 'N/A')[:100]}...")
        logger.info(f"  Expected: {result.get('correct_answer', 'N/A')[:100]}...")

    if len(results) > num_examples:
        logger.info(f"\n... and {len(results) - num_examples} more results")