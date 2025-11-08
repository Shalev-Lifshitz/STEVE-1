"""Custom exceptions for STEVE-1.

This module defines a comprehensive exception hierarchy for STEVE-1,
providing clear error messages and context for debugging.
"""

from pathlib import Path
from typing import Any


class STEVE1Error(Exception):
    """Base exception for all STEVE-1 errors.

    All custom exceptions in STEVE-1 inherit from this base class,
    allowing for easy catching of all STEVE-1-specific errors.
    """

    pass


class EnvironmentError(STEVE1Error):
    """Raised when environment configuration or validation fails.

    This exception is raised when the Minecraft environment is not
    configured correctly or fails validation checks.

    Attributes:
        setting: The environment setting that caused the error
        expected: The expected value
        actual: The actual value
    """

    def __init__(self, setting: str, expected: Any, actual: Any) -> None:
        """Initialize EnvironmentError.

        Args:
            setting: Name of the environment setting
            expected: Expected value for the setting
            actual: Actual value found
        """
        self.setting = setting
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Environment setting '{setting}' is {actual!r}, expected {expected!r}. "
            f"Fix: Set env.task.{setting} = {expected!r}"
        )


class ModelLoadError(STEVE1Error):
    """Raised when model weights fail to load.

    This exception is raised when loading model weights from disk fails,
    either due to missing files, corrupted data, or incompatible formats.

    Attributes:
        path: Path to the model file
        reason: Description of why loading failed
    """

    def __init__(self, path: str | Path, reason: str) -> None:
        """Initialize ModelLoadError.

        Args:
            path: Path to the model file that failed to load
            reason: Human-readable reason for the failure
        """
        self.path = Path(path)
        self.reason = reason
        super().__init__(
            f"Failed to load model from {self.path}: {reason}\n"
            f"Verify that:\n"
            f"  1. File exists at {self.path}\n"
            f"  2. File is not corrupted\n"
            f"  3. File format matches expected format"
        )


class InferenceError(STEVE1Error):
    """Raised when agent inference fails.

    This exception is raised during agent action generation when
    the model fails to process an observation or generate an action.

    Attributes:
        step: The step number where inference failed (if available)
        original_error: The underlying exception that caused the failure
    """

    def __init__(
        self,
        message: str,
        step: int | None = None,
        original_error: Exception | None = None,
    ) -> None:
        """Initialize InferenceError.

        Args:
            message: Human-readable error message
            step: Step number where error occurred (optional)
            original_error: Original exception that caused this error (optional)
        """
        self.step = step
        self.original_error = original_error

        full_message = f"Agent inference failed: {message}"
        if step is not None:
            full_message += f" (at step {step})"
        if original_error is not None:
            full_message += f"\nCaused by: {type(original_error).__name__}: {original_error}"

        super().__init__(full_message)


class DatasetError(STEVE1Error):
    """Raised when dataset loading or processing fails.

    This exception is raised when the Minecraft dataset cannot be loaded,
    is corrupted, or contains invalid data.

    Attributes:
        dataset_path: Path to the dataset
        reason: Description of the error
    """

    def __init__(self, dataset_path: str | Path, reason: str) -> None:
        """Initialize DatasetError.

        Args:
            dataset_path: Path to the dataset directory or file
            reason: Human-readable reason for the failure
        """
        self.dataset_path = Path(dataset_path)
        self.reason = reason
        super().__init__(
            f"Dataset error at {self.dataset_path}: {reason}\n"
            f"Check that:\n"
            f"  1. Dataset exists and is readable\n"
            f"  2. Dataset format is correct\n"
            f"  3. Required files are present"
        )


class EmbeddingError(STEVE1Error):
    """Raised when MineCLIP embedding generation fails.

    This exception is raised when text or visual embeddings cannot
    be generated using MineCLIP.

    Attributes:
        input_type: Type of input ("text" or "visual")
        input_value: The input that failed to embed
    """

    def __init__(self, input_type: str, input_value: str, reason: str) -> None:
        """Initialize EmbeddingError.

        Args:
            input_type: Type of input ("text" or "visual")
            input_value: The input that failed (prompt text or path)
            reason: Human-readable reason for the failure
        """
        self.input_type = input_type
        self.input_value = input_value
        self.reason = reason
        super().__init__(
            f"Failed to generate {input_type} embedding for '{input_value}': {reason}"
        )


class VideoGenerationError(STEVE1Error):
    """Raised when video generation fails.

    This exception is raised when generating gameplay videos fails,
    either during frame capture or video encoding.

    Attributes:
        output_path: Intended output path for the video
        frame_count: Number of frames generated before failure
    """

    def __init__(
        self,
        output_path: str | Path,
        reason: str,
        frame_count: int | None = None,
    ) -> None:
        """Initialize VideoGenerationError.

        Args:
            output_path: Intended output path for the video
            reason: Human-readable reason for the failure
            frame_count: Number of frames successfully generated before error
        """
        self.output_path = Path(output_path)
        self.reason = reason
        self.frame_count = frame_count

        message = f"Video generation failed for {output_path}: {reason}"
        if frame_count is not None:
            message += f" ({frame_count} frames generated)"

        super().__init__(message)


class ConfigurationError(STEVE1Error):
    """Raised when configuration is invalid.

    This exception is raised when STEVE-1 configuration parameters
    are invalid or inconsistent.

    Attributes:
        config_key: The configuration key that is invalid
        reason: Why the configuration is invalid
    """

    def __init__(self, config_key: str, reason: str) -> None:
        """Initialize ConfigurationError.

        Args:
            config_key: Name of the invalid configuration parameter
            reason: Why the configuration is invalid
        """
        self.config_key = config_key
        self.reason = reason
        super().__init__(f"Invalid configuration for '{config_key}': {reason}")


__all__ = [
    "STEVE1Error",
    "EnvironmentError",
    "ModelLoadError",
    "InferenceError",
    "DatasetError",
    "EmbeddingError",
    "VideoGenerationError",
    "ConfigurationError",
]
