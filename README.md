# Multi-Image Benchmarking System

A comprehensive benchmarking framework for evaluating vision-language models on multi-image reference resolution tasks. This system addresses the challenge where models struggle to correctly bind references to specific images when presented with multiple images simultaneously.

## Overview

Modern vision-language models often fail at multi-image reference resolution - when given multiple images and questions that reference specific images by index or description (e.g., "What's the color of the cat in the 4th image?"), they frequently mis-bind the reference and answer using content from the wrong image.

This benchmarking system provides:
- 📊 Standardized evaluation across multiple VLM providers (OpenAI, Anthropic, Google)
- 🔄 Parallel processing for efficient evaluation
- 📈 LLM-based correctness evaluation with detailed reasoning
- 📁 Comprehensive result tracking and analysis
- ⚙️ Flexible configuration for different experimental setups

## Features

### Supported Models
- **OpenAI**: GPT-4o, GPT-4o-mini, GPT-4-turbo
- **Anthropic**: Claude-3 (Opus, Sonnet, Haiku), Claude-3.5-Sonnet
- **Google**: Gemini-1.5-pro, Gemini-1.5-flash

### Key Capabilities
- Multi-image inference with up to 10 images per datapoint
- Automated correctness evaluation using LLM comparison
- Parallel processing with configurable concurrency
- Comprehensive result tracking (CSV output with timestamps)
- Flexible filtering by categories, datasets, and image counts
- Cost tracking and performance monitoring
- Detailed logging and configuration management

## Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd multi-image-bench

# Set up the safety-tooling environment
cd safety-tooling
uv venv --python=python3.11
source .venv/bin/activate
uv pip install -e .

# Return to main directory
cd ..

# Copy and configure environment variables
cp .env.example .env
# Edit .env with your API keys
```

### 2. Configure API Keys

Edit the `.env` file with your API keys:

```bash
OPENAI_API_KEY=sk-your-openai-key-here
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key-here
GOOGLE_API_KEY=your-google-ai-studio-key-here
```

### 3. Prepare Your Data

Ensure your data follows the expected structure:

**Data Structure (`data_structure.jsonl`):**
```jsonl
{
    "id": "datapoint_id",
    "dataset_id": "dataset_name",
    "image_count": 3,
    "image_ids": ["image_id1", "image_id2", "image_id3"],
    "question": "What's the color of the cat in the 3rd image?",
    "answer": "brown",
    "category": "image_reference"
}
```

**Directory Structure:**
```
multi-image-bench/
├── data/                          # Images directory
│   ├── image_id1.jpg
│   ├── image_id2.png
│   └── image_id3.jpg
├── data_structure.jsonl           # Benchmark data
└── ...
```

### 4. Run Benchmarks

```bash
# Activate the environment
cd safety-tooling && source .venv/bin/activate && cd ..

# Basic benchmark with default models
python run_benchmark.py

# Advanced usage with specific configuration
python run_benchmark.py \
    --models gpt-4o-mini claude-3-haiku-20240307 \
    --categories image_reference spatial_reasoning \
    --max_concurrent 5 \
    --output_dir results/experiment_1
```

## Configuration Options

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--models` | List of model IDs to evaluate | `["gpt-4o-mini", "claude-3-haiku-20240307"]` |
| `--categories` | Filter by specific categories | All categories |
| `--dataset_ids` | Filter by specific dataset IDs | All datasets |
| `--max_image_count` | Maximum images per datapoint | No limit |
| `--max_datapoints` | Limit total datapoints (for testing) | No limit |
| `--evaluator_model` | Model for correctness evaluation | `"gpt-4o-mini"` |
| `--max_concurrent` | Maximum concurrent requests | `5` |
| `--output_dir` | Output directory for results | `"results"` |
| `--data_file` | Path to data file | `"data_structure.jsonl"` |
| `--data_dir` | Directory containing images | `"data"` |

### Usage Examples

```bash
# Test with limited data
python run_benchmark.py --max_datapoints 10 --max_concurrent 2

# Compare specific models
python run_benchmark.py --models gpt-4o claude-3-opus-20240229 gemini-1.5-pro

# Focus on specific categories
python run_benchmark.py --categories "spatial_reasoning" "object_counting"

# Filter by image complexity
python run_benchmark.py --max_image_count 3

# High-throughput evaluation
python run_benchmark.py --max_concurrent 10 --evaluator_model gpt-4o-mini
```

## Output Format

### CSV Results

The system generates timestamped CSV files with comprehensive results:

| Column | Description |
|--------|-------------|
| `datapoint_id` | Unique identifier for the test case |
| `image_count` | Number of images in the datapoint |
| `dataset_id` | Source dataset identifier |
| `question` | The original question |
| `inference_answer` | Model's response |
| `correct_answer` | Expected correct answer |
| `category` | Task category |
| `model` | Model identifier |
| `iscorrect` | Boolean correctness result |
| `reasoning` | Evaluator's reasoning (optional) |
| `cost` | API cost for this datapoint |

### Additional Outputs

- **Configuration JSON**: Complete experimental setup
- **Summary Statistics**: Accuracy by category, model, image count
- **Detailed Logs**: Full execution logs with timestamps

## Architecture

### Core Components

1. **Data Loading** (`data_loading.py`): Handles JSONL data parsing and validation
2. **Model Management** (`models.py`): Defines supported models and capabilities
3. **Inference Engine** (`inference.py`): Multi-image VLM inference with parallel processing
4. **Evaluation System** (`evaluation.py`): LLM-based correctness assessment
5. **Output Management** (`output.py`): Result formatting and statistics
6. **Configuration** (`config.py`): Experiment configuration and validation

### Data Flow

```
Data Loading → Filtering → Image Validation → Inference → Evaluation → Output
     ↓            ↓           ↓              ↓           ↓         ↓
  JSONL       Categories   Image Files    API Calls   LLM Judge  CSV Results
```

## Advanced Usage

### Custom Model Support

To add support for additional models:

1. Update `models.py` with new model configuration
2. Ensure the model is supported by safety-tooling
3. Test with a small subset of data

### Evaluation Customization

The correctness evaluator can be customized by:
- Changing the evaluator model (`--evaluator_model`)
- Modifying evaluation prompts in `evaluation.py`
- Adding domain-specific evaluation logic

### Performance Tuning

Optimize performance by:
- Adjusting `--max_concurrent` based on API rate limits
- Using faster models for evaluation (e.g., `gpt-4o-mini`)
- Implementing caching for repeated evaluations
- Batching similar datapoints together

## Troubleshooting

### Common Issues

**API Key Errors:**
- Ensure all required API keys are set in `.env`
- Verify API keys have sufficient credits/permissions
- Check that `utils.setup_environment()` is called

**Image Loading Errors:**
- Verify image files exist in the `data/` directory
- Check image formats are supported (jpg, png, etc.)
- Ensure image IDs match filenames

**Memory Issues:**
- Reduce `--max_concurrent` for large images
- Consider image resizing in `inference.py`
- Monitor system memory usage

**Rate Limiting:**
- Decrease `--max_concurrent`
- Add delays between requests if needed
- Use different API keys for different models

### Debugging

Enable verbose logging:
```bash
# Check the logs directory for detailed execution logs
ls results/logs/

# Monitor API usage
python -c "from safetytooling.utils import utils; utils.setup_environment(logging_level='debug')"
```

## Contributing

### Development Setup

```bash
# Install development dependencies
cd safety-tooling
uv pip install -r requirements_dev.txt

# Run tests
python -m pytest

# Code formatting
ruff check .
black .
```

### Adding Features

1. Fork the repository
2. Create a feature branch
3. Implement changes with tests
4. Ensure code passes linting
5. Submit a pull request

## Research Applications

This benchmarking system is designed for research into:

- **Multi-image reasoning capabilities** of vision-language models
- **Reference resolution** across multiple visual contexts
- **Cross-image interference** and attention mechanisms
- **Index grounding** in vision-language tasks
- **Comparative evaluation** of VLM architectures

## Citation

If you use this benchmarking system in your research, please cite:

```bibtex
@software{multi_image_benchmark,
    title={Multi-Image Benchmarking System for Vision-Language Models},
    author={Your Name},
    year={2024},
    url={https://github.com/your-username/multi-image-bench}
}
```

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Acknowledgments

- Built on top of [safety-tooling](https://github.com/safety-research/safety-tooling) for robust LLM API management
- Inspired by research on multi-image reasoning in vision-language models
- Thanks to the open-source community for model access and tooling