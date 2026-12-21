class DataValidationError(ValueError):
    """Raised when a dataset violates the input data contract."""


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact cannot be loaded or used."""
