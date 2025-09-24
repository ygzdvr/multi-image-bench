"""Configuration for multi-image benchmarking."""

import dataclasses
import json
from pathlib import Path
from typing import List, Optional, Set
from safetytooling.utils.experiment_utils import ExperimentConfigBase


@dataclasses.dataclass
class BenchmarkConfig(ExperimentConfigBase):
    """Configuration for multi-image benchmarking experiments."""

    # Data configuration
    data_file: Path = Path("data_structure.jsonl")
    data_dir: Path = Path("data")

    # Model configuration
    models: List[str] = dataclasses.field(default_factory=lambda: ["gpt-4o-mini", "claude-3-haiku-20240307"])

    # Filtering configuration
    categories: Optional[List[str]] = None  # If None, run all categories
    max_image_count: Optional[int] = None  # Filter by maximum image count
    dataset_ids: Optional[List[str]] = None  # Filter by dataset IDs

    # Evaluation configuration
    evaluator_model: str = "gpt-4o-mini"  # Model to use for correctness evaluation

    # Performance configuration
    max_concurrent: int = 5  # Maximum concurrent inference requests
    batch_size: int = 10  # Batch size for processing

    # Output configuration
    output_csv_prefix: str = "benchmark_results"
    include_reasoning: bool = True  # Include evaluator reasoning in CSV

    # Filtering limits
    max_datapoints: Optional[int] = None  # Limit total datapoints for testing

    def __post_init__(self):
        super().__post_init__()

        # Convert string paths to Path objects
        if isinstance(self.data_file, str):
            self.data_file = Path(self.data_file)
        if isinstance(self.data_dir, str):
            self.data_dir = Path(self.data_dir)

        # Validate data files exist
        if not self.data_file.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_file}")
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

    def get_filtered_categories(self) -> Optional[Set[str]]:
        """Get the set of categories to filter by, if any."""
        return set(self.categories) if self.categories else None

    def get_filtered_dataset_ids(self) -> Optional[Set[str]]:
        """Get the set of dataset IDs to filter by, if any."""
        return set(self.dataset_ids) if self.dataset_ids else None

    def to_dict(self) -> dict:
        """Convert config to dictionary for logging."""
        config_dict = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Path):
                config_dict[field.name] = str(value)
            elif isinstance(value, list):
                config_dict[field.name] = value.copy()
            else:
                config_dict[field.name] = value
        return config_dict

    def save_config(self, output_path: Path):
        """Save configuration to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)