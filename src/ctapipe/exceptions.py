"""Exceptions for missing inputs, optional dependencies, and data compatibility."""


class CTAPipeException(Exception):
    """Common base class for ctapipe-specific exceptions."""

    pass


class TooFewEvents(CTAPipeException):
    """Raised if something that needs a minimum number of event gets fewer"""


class OptionalDependencyMissing(ModuleNotFoundError):
    """
    Indicate that an optional dependency required by a feature is missing.

    Parameters
    ----------
    module
        Import name of the optional dependency required by the requested feature.
    """

    def __init__(self, module: str) -> None:
        self.module = module
        msg = f"'{module}' is required for this functionality of ctapipe"
        super().__init__(msg)


class InputMissing(ValueError):
    """Raised in case an input was not specified."""


class UnknownSubarray(CTAPipeException):
    """Raised if a subarray id is not found in the service data."""


class UnknownTelescopeID(KeyError):
    """Raised when an unknown telescope id is encountered"""


class IncompatibleDataModelVersion(CTAPipeException):
    """Raised when data model version is not compatible"""
