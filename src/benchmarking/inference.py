"""Multi-image inference pipeline."""

import asyncio
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import base64
from PIL import Image
import io

from safetytooling.apis import InferenceAPI
from safetytooling.data_models import ChatMessage, MessageRole, Prompt
from .data_loading import DataPoint
from .models import get_model_config, validate_model_for_images

logger = logging.getLogger(__name__)


class MultiImageInference:
    """Handles multi-image inference for vision language models."""

    def __init__(self, api: InferenceAPI):
        self.api = api

    async def infer_single(
        self,
        model_id: str,
        datapoint: DataPoint,
        data_dir: Path,
        max_tokens: int = 4000,
        temperature: float = 0.0
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Run inference on a single datapoint.

        Returns:
            Tuple of (completion_text, metadata)
        """
        # Validate model can handle this number of images
        if not validate_model_for_images(model_id, datapoint.image_count):
            config = get_model_config(model_id)
            raise ValueError(
                f"Model {model_id} can only handle up to {config.max_images} images, "
                f"but datapoint {datapoint.id} has {datapoint.image_count} images"
            )

        # Load and encode images
        image_messages = await self._prepare_image_messages(datapoint, data_dir)

        # Create the prompt with images and question
        # Safety-tooling requires alternating image/user message pairs
        # Each image message must be followed by a user message
        messages = []

        if image_messages:
            # Create alternating image/user message pairs
            for i, image_message in enumerate(image_messages[:-1]):
                messages.append(image_message)
                # Add a brief user message after each image except the last
                messages.append(ChatMessage(
                    role=MessageRole.user,
                    content=f"This is image {i+1}."
                ))

            # Add the last image message
            if image_messages:
                messages.append(image_messages[-1])

            # Add final user message with the actual question
            messages.append(ChatMessage(
                role=MessageRole.user,
                content=datapoint.question
            ))
        else:
            # No images, just add the user question
            messages = [
                ChatMessage(
                    role=MessageRole.user,
                    content=datapoint.question
                )
            ]

        prompt = Prompt(messages=messages)

        try:
            # Run inference
            responses = await self.api(
                model_id=model_id,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                n=1
            )

            if not responses:
                raise RuntimeError("No response from model")

            response = responses[0]
            completion = response.completion

            # Prepare metadata
            metadata = {
                "model_id": model_id,
                "datapoint_id": datapoint.id,
                "image_count": datapoint.image_count,
                "stop_reason": str(response.stop_reason) if response.stop_reason else None,
                "cost": response.cost if hasattr(response, 'cost') else None,
            }

            logger.debug(f"Completed inference for {datapoint.id} with {model_id}")
            return completion, metadata

        except Exception as e:
            logger.error(f"Error during inference for datapoint {datapoint.id} with model {model_id}: {e}")
            raise

    async def _prepare_image_messages(
        self,
        datapoint: DataPoint,
        data_dir: Path
    ) -> List[ChatMessage]:
        """Prepare image messages for the prompt."""
        image_messages = []
        image_paths = datapoint.get_image_paths(data_dir)

        for i, image_path_base in enumerate(image_paths):
            # Find the actual image file (try common extensions)
            image_path = None
            for ext in ['', '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']:
                candidate_path = Path(str(image_path_base) + ext) if ext else image_path_base
                if candidate_path.exists():
                    image_path = candidate_path
                    break

            if image_path is None:
                raise FileNotFoundError(f"Image not found: {image_path_base} (tried common extensions)")

            # Create image message
            image_message = ChatMessage(
                role=MessageRole.image,
                content=str(image_path)  # safetytooling handles image loading
            )
            image_messages.append(image_message)

        return image_messages

    async def _load_and_encode_image(self, image_path: Path) -> str:
        """Load image and encode as base64."""
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # Resize if too large (optional optimization)
                max_size = 1024
                if max(img.width, img.height) > max_size:
                    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

                # Convert to base64
                buffer = io.BytesIO()
                img.save(buffer, format='JPEG', quality=85)
                image_data = buffer.getvalue()
                return base64.b64encode(image_data).decode('utf-8')

        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise

    async def batch_infer(
        self,
        model_id: str,
        datapoints: List[DataPoint],
        data_dir: Path,
        max_concurrent: int = 5,
        max_tokens: int = 4000,
        temperature: float = 0.0
    ) -> List[Tuple[DataPoint, str, Dict[str, Any]]]:
        """
        Run inference on multiple datapoints with concurrency control.

        Returns:
            List of tuples: (datapoint, completion, metadata)
        """
        logger.info(f"Starting batch inference for {len(datapoints)} datapoints with model {model_id}")

        semaphore = asyncio.Semaphore(max_concurrent)

        async def infer_with_semaphore(dp: DataPoint) -> Tuple[DataPoint, str, Dict[str, Any]]:
            async with semaphore:
                try:
                    completion, metadata = await self.infer_single(
                        model_id=model_id,
                        datapoint=dp,
                        data_dir=data_dir,
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
                    return (dp, completion, metadata)
                except Exception as e:
                    logger.error(f"Failed inference for datapoint {dp.id}: {e}")
                    # Return error information
                    error_metadata = {
                        "model_id": model_id,
                        "datapoint_id": dp.id,
                        "image_count": dp.image_count,
                        "error": str(e),
                        "cost": None,
                    }
                    return (dp, f"ERROR: {str(e)}", error_metadata)

        # Run all inference tasks
        tasks = [infer_with_semaphore(dp) for dp in datapoints]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out exceptions and log them
        valid_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Task failed for datapoint {datapoints[i].id}: {result}")
                # Create error result
                error_metadata = {
                    "model_id": model_id,
                    "datapoint_id": datapoints[i].id,
                    "image_count": datapoints[i].image_count,
                    "error": str(result),
                    "cost": None,
                }
                valid_results.append((datapoints[i], f"ERROR: {str(result)}", error_metadata))
            else:
                valid_results.append(result)

        logger.info(f"Completed batch inference: {len(valid_results)} results")
        return valid_results