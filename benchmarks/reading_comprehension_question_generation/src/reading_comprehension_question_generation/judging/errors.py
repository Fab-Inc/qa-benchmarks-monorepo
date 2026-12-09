"""The judging step's error type, shared by every module in the package."""


class JudgingError(ValueError):
    """Raised when a run cannot be judged.
    Use the message to state the file and problem."""
