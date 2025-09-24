"""Evaluation utilities for multi-image benchmarking."""

import asyncio
import logging
from typing import List, Dict, Any, Tuple, Optional
import json

from safetytooling.apis import InferenceAPI
from safetytooling.data_models import ChatMessage, MessageRole, Prompt

logger = logging.getLogger(__name__)


class CorrectnessEvaluator:
    """Evaluates correctness of model responses using LLM-based comparison."""

    def __init__(self, api: InferenceAPI, evaluator_model: str = "gpt-4o-mini"):
        self.api = api
        self.evaluator_model = evaluator_model

    async def evaluate_single(
        self,
        question: str,
        inference_answer: str,
        correct_answer: str,
        context: Optional[str] = None
    ) -> Tuple[bool, str]:
        """
        Evaluate if an inference answer is correct.

        Args:
            question: The original question
            inference_answer: The model's answer
            correct_answer: The expected correct answer
            context: Optional context information

        Returns:
            Tuple of (is_correct: bool, reasoning: str)
        """

        if inference_answer.startswith("ERROR:"):
            return False, f"Inference failed: {inference_answer}"

        # Create evaluation prompt
        evaluation_prompt = self._create_evaluation_prompt(
            question, inference_answer, correct_answer, context
        )

        try:
            responses = await self.api(
                model_id=self.evaluator_model,
                prompt=evaluation_prompt,
                temperature=0.0,
                max_tokens=500,
                n=1
            )

            if not responses:
                raise RuntimeError("No response from evaluator model")

            response_text = responses[0].completion.strip()

            # Parse the response
            is_correct, reasoning = self._parse_evaluation_response(response_text)

            logger.debug(f"Evaluation result: {is_correct}, Reasoning: {reasoning[:100]}...")
            return is_correct, reasoning

        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            return False, f"Evaluation error: {str(e)}"

    def _create_evaluation_prompt(
        self,
        question: str,
        inference_answer: str,
        correct_answer: str,
        context: Optional[str] = None
    ) -> Prompt:
        """Create the evaluation prompt."""

        system_message = """You are an expert evaluator for multi-image vision-language tasks. Your job is to determine if a model's answer to a question is correct by comparing it with the expected answer.

You should consider an answer correct if:
1. It conveys the same factual information as the expected answer
2. It answers the specific question being asked
3. Minor variations in wording, phrasing, or format are acceptable
4. It demonstrates understanding of the visual content

You should consider an answer incorrect if:
1. It provides factually wrong information
2. It fails to address the question being asked
3. It demonstrates misunderstanding of the visual content
4. It provides irrelevant or off-topic information

Respond in the following JSON format:
{
    "is_correct": true/false,
    "reasoning": "Brief explanation of your evaluation"
}"""

        context_text = f"\nAdditional context: {context}" if context else ""

        user_message = f"""Question: {question}

Model's Answer: {inference_answer}

Expected Answer: {correct_answer}{context_text}

Please evaluate if the model's answer is correct."""

        return Prompt(messages=[
            ChatMessage(role=MessageRole.system, content=system_message),
            ChatMessage(role=MessageRole.user, content=user_message)
        ])

    def _parse_evaluation_response(self, response_text: str) -> Tuple[bool, str]:
        """Parse the evaluation response."""
        try:
            # Try to parse as JSON
            if response_text.strip().startswith('{'):
                result = json.loads(response_text.strip())
                is_correct = result.get("is_correct", False)
                reasoning = result.get("reasoning", "No reasoning provided")
                return bool(is_correct), reasoning

            # Fallback: look for keywords in the response
            response_lower = response_text.lower()

            if "true" in response_lower or "correct" in response_lower:
                is_correct = True
            elif "false" in response_lower or "incorrect" in response_lower:
                is_correct = False
            else:
                # Default to incorrect if we can't parse
                is_correct = False

            return is_correct, response_text

        except Exception as e:
            logger.warning(f"Failed to parse evaluation response: {e}")
            return False, f"Parse error: {response_text}"

    async def batch_evaluate(
        self,
        evaluations: List[Tuple[str, str, str, Optional[str]]],
        max_concurrent: int = 5
    ) -> List[Tuple[bool, str]]:
        """
        Batch evaluate multiple question-answer pairs.

        Args:
            evaluations: List of (question, inference_answer, correct_answer, context) tuples
            max_concurrent: Maximum concurrent evaluations

        Returns:
            List of (is_correct, reasoning) tuples
        """
        logger.info(f"Starting batch evaluation of {len(evaluations)} responses")

        semaphore = asyncio.Semaphore(max_concurrent)

        async def evaluate_with_semaphore(
            question: str, inference_answer: str, correct_answer: str, context: Optional[str]
        ) -> Tuple[bool, str]:
            async with semaphore:
                return await self.evaluate_single(question, inference_answer, correct_answer, context)

        tasks = [
            evaluate_with_semaphore(question, inference_answer, correct_answer, context)
            for question, inference_answer, correct_answer, context in evaluations
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle exceptions
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Evaluation task {i} failed: {result}")
                final_results.append((False, f"Evaluation failed: {str(result)}"))
            else:
                final_results.append(result)

        logger.info(f"Completed batch evaluation: {len(final_results)} results")
        return final_results


def calculate_accuracy_by_category(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Calculate accuracy statistics by category."""
    category_stats = {}

    for result in results:
        category = result['category']
        is_correct = result['iscorrect']

        if category not in category_stats:
            category_stats[category] = {'correct': 0, 'total': 0}

        category_stats[category]['total'] += 1
        if is_correct:
            category_stats[category]['correct'] += 1

    # Calculate percentages
    accuracy_by_category = {}
    for category, stats in category_stats.items():
        accuracy = (stats['correct'] / stats['total']) * 100 if stats['total'] > 0 else 0
        accuracy_by_category[category] = accuracy

    return accuracy_by_category


def calculate_accuracy_by_image_count(results: List[Dict[str, Any]]) -> Dict[int, float]:
    """Calculate accuracy statistics by image count."""
    image_count_stats = {}

    for result in results:
        image_count = result['image_count']
        is_correct = result['iscorrect']

        if image_count not in image_count_stats:
            image_count_stats[image_count] = {'correct': 0, 'total': 0}

        image_count_stats[image_count]['total'] += 1
        if is_correct:
            image_count_stats[image_count]['correct'] += 1

    # Calculate percentages
    accuracy_by_image_count = {}
    for count, stats in image_count_stats.items():
        accuracy = (stats['correct'] / stats['total']) * 100 if stats['total'] > 0 else 0
        accuracy_by_image_count[count] = accuracy

    return accuracy_by_image_count


def calculate_overall_accuracy(results: List[Dict[str, Any]]) -> float:
    """Calculate overall accuracy."""
    if not results:
        return 0.0

    correct_count = sum(1 for result in results if result['iscorrect'])
    return (correct_count / len(results)) * 100


def print_evaluation_summary(results: List[Dict[str, Any]]):
    """Print a summary of evaluation results."""
    if not results:
        logger.info("No results to summarize")
        return

    overall_accuracy = calculate_overall_accuracy(results)
    accuracy_by_category = calculate_accuracy_by_category(results)
    accuracy_by_image_count = calculate_accuracy_by_image_count(results)

    logger.info(f"Overall Accuracy: {overall_accuracy:.1f}%")

    logger.info("Accuracy by Category:")
    for category, accuracy in sorted(accuracy_by_category.items()):
        logger.info(f"  {category}: {accuracy:.1f}%")

    logger.info("Accuracy by Image Count:")
    for count, accuracy in sorted(accuracy_by_image_count.items()):
        logger.info(f"  {count} images: {accuracy:.1f}%")