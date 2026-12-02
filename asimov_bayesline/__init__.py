"""BayesLine PSD estimation pipeline specification for Asimov."""

import importlib.resources
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("asimov-bayesline")
except PackageNotFoundError:  # pragma: no cover - not installed
    __version__ = "0+unknown"

from .bayesline import BayesLine

__all__ = ["BayesLine", "vocabulary"]


def vocabulary():
    """
    Return this plugin's ledger vocabulary.

    Registered through the ``asimov.vocabulary`` entry point, so that
    ``asimov vocabulary check --pipeline bayesline`` knows the terms under
    ``bayesline:`` and the ``sampler:`` terms this plugin adds.

    Returns
    -------
    importlib.abc.Traversable
        The bundled ``vocabulary.yaml``.
    """
    return importlib.resources.files(__name__).joinpath("vocabulary.yaml")
