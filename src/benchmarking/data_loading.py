"""Data loading utilities for multi-image benchmarking."""

import json
import jsonlines
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DataPoint:
    """Represents a single benchmark datapoint."""
    id: str
    dataset_id: str
    image_count: int
    image_ids: List[str]
    question: str
    answer: str
    category: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DataPoint':
        """Create DataPoint from dictionary."""
        return cls(
            id=data["id"],
            dataset_id=data["dataset_id"],
            image_count=data["image_count"],
            image_ids=data["image_ids"],
            question=data["question"],
            answer=data["answer"],
            category=data["category"]
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert DataPoint to dictionary."""
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "image_count": self.image_count,
            "image_ids": self.image_ids,
            "question": self.question,
            "answer": self.answer,
            "category": self.category
        }

    def get_image_paths(self, data_dir: Path) -> List[Path]:
        """Get full paths to images for this datapoint."""
        return [data_dir / f"{image_id}" for image_id in self.image_ids]

    def validate_images_exist(self, data_dir: Path) -> bool:
        """Check if all images for this datapoint exist."""
        image_paths = self.get_image_paths(data_dir)
        missing_images = []

        for image_path in image_paths:
            # Check with common image extensions
            found = False
            for ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']:
                if (image_path.parent / f"{image_path.name}{ext}").exists():
                    found = True
                    break
                # Also check if the path itself exists (in case it already has extension)
                if image_path.exists():
                    found = True
                    break
            if not found:
                missing_images.append(image_path)

        if missing_images:
            logger.warning(f"Missing images for datapoint {self.id}: {missing_images}")
            return False
        return True


def load_data_file(data_file: Path) -> List[DataPoint]:
    """Load data from JSONL file."""
    datapoints = []

    logger.info(f"Loading data from {data_file}")

    try:
        with jsonlines.open(data_file, 'r') as reader:
            for line_num, obj in enumerate(reader, 1):
                try:
                    datapoint = DataPoint.from_dict(obj)
                    datapoints.append(datapoint)
                except Exception as e:
                    logger.error(f"Error parsing line {line_num} in {data_file}: {e}")
                    logger.error(f"Line content: {obj}")
                    continue

    except Exception as e:
        logger.error(f"Error reading data file {data_file}: {e}")
        raise

    logger.info(f"Loaded {len(datapoints)} datapoints")
    return datapoints


def filter_datapoints(
    datapoints: List[DataPoint],
    categories: Optional[Set[str]] = None,
    dataset_ids: Optional[Set[str]] = None,
    max_image_count: Optional[int] = None,
    max_datapoints: Optional[int] = None
) -> List[DataPoint]:
    """Filter datapoints based on criteria."""

    filtered = datapoints
    original_count = len(filtered)

    # Filter by categories
    if categories:
        filtered = [dp for dp in filtered if dp.category in categories]
        logger.info(f"After category filter: {len(filtered)}/{original_count} datapoints")

    # Filter by dataset IDs
    if dataset_ids:
        filtered = [dp for dp in filtered if dp.dataset_id in dataset_ids]
        logger.info(f"After dataset ID filter: {len(filtered)}/{original_count} datapoints")

    # Filter by max image count
    if max_image_count:
        filtered = [dp for dp in filtered if dp.image_count <= max_image_count]
        logger.info(f"After max image count filter: {len(filtered)}/{original_count} datapoints")

    # Limit total datapoints
    if max_datapoints:
        filtered = filtered[:max_datapoints]
        logger.info(f"After max datapoints limit: {len(filtered)}/{original_count} datapoints")

    return filtered


def validate_datapoints_images(datapoints: List[DataPoint], data_dir: Path) -> List[DataPoint]:
    """Filter out datapoints with missing images."""
    valid_datapoints = []

    for dp in datapoints:
        if dp.validate_images_exist(data_dir):
            valid_datapoints.append(dp)
        else:
            logger.warning(f"Skipping datapoint {dp.id} due to missing images")

    logger.info(f"Valid datapoints after image validation: {len(valid_datapoints)}/{len(datapoints)}")
    return valid_datapoints


def get_unique_categories(datapoints: List[DataPoint]) -> List[str]:
    """Get list of unique categories in the dataset."""
    categories = set(dp.category for dp in datapoints)
    return sorted(list(categories))


def get_unique_dataset_ids(datapoints: List[DataPoint]) -> List[str]:
    """Get list of unique dataset IDs in the dataset."""
    dataset_ids = set(dp.dataset_id for dp in datapoints)
    return sorted(list(dataset_ids))


def get_image_count_distribution(datapoints: List[DataPoint]) -> Dict[int, int]:
    """Get distribution of image counts."""
    distribution = {}
    for dp in datapoints:
        count = dp.image_count
        distribution[count] = distribution.get(count, 0) + 1
    return dict(sorted(distribution.items()))


def print_data_summary(datapoints: List[DataPoint]):
    """Print summary statistics about the loaded data."""
    logger.info(f"Total datapoints: {len(datapoints)}")
    logger.info(f"Categories: {get_unique_categories(datapoints)}")
    logger.info(f"Dataset IDs: {get_unique_dataset_ids(datapoints)}")
    logger.info(f"Image count distribution: {get_image_count_distribution(datapoints)}")

    if datapoints:
        min_images = min(dp.image_count for dp in datapoints)
        max_images = max(dp.image_count for dp in datapoints)
        avg_images = sum(dp.image_count for dp in datapoints) / len(datapoints)
        logger.info(f"Image count range: {min_images}-{max_images} (avg: {avg_images:.1f})")