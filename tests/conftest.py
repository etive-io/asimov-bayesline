"""Pytest configuration and fixtures."""

import os
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mock_config(monkeypatch):
    """Mock the asimov config object."""
    values = {
        ("pipelines", "environment"): "/opt/conda",
        ("storage", "directory"): "/tmp/storage",
        ("condor", "user"): "test.user",
    }

    def mock_get(section, key, **kwargs):
        if (section, key) in values:
            return values[(section, key)]
        if "fallback" in kwargs:
            return kwargs["fallback"]
        return ""

    module = MagicMock()
    module.get = mock_get
    monkeypatch.setattr("asimov_bayesline.bayesline.config", module)
    return module


@pytest.fixture
def mock_production(tmp_path):
    """A mock production with a two-detector configuration."""
    production = MagicMock()
    production.name = "generate-psd"
    production.pipeline = "bayesline"
    production.category = "analyses"
    production.rundir = str(tmp_path / "rundir")
    production.status = "wait"
    production.job_id = None

    production.event = MagicMock()
    production.event.name = "GW150914"
    production.event.repository = MagicMock()
    production.event.repository.directory = str(tmp_path / "repo")
    production.event.repository.find_prods.return_value = ["generate-psd.ini"]

    production.meta = {
        "event time": 1126259462.4,
        "interferometers": ["H1", "L1"],
        "likelihood": {
            "sample rate": 2048,
            "segment length": 8,
            "segment start": 1126259458.4,
            "minimum frequency": {"H1": 20, "L1": 25},
        },
        "data": {
            "channels": {
                "H1": "H1:GDS-CALIB_STRAIN_CLEAN_AR",
                "L1": "L1:GDS-CALIB_STRAIN_CLEAN_AR",
            },
        },
        "sampler": {"chains": 4},
        "scheduler": {"accounting group": "ligo.dev.o4.cbc.pe.bayeswave"},
    }
    production.get_meta = lambda key: production.meta.get(key)
    return production


@pytest.fixture
def pipeline(mock_production, mock_config):
    from asimov_bayesline import BayesLine

    return BayesLine(mock_production)


def write_outputs(
    directory, tag="", psd=True, frequency_data=True, rows=5, marker=True
):
    """
    Write the files ``bayesline`` writes into a job directory, and (unless
    ``marker`` is False) the ``.complete`` marker the job script adds.
    """
    import numpy as np

    os.makedirs(directory, exist_ok=True)
    freq = np.linspace(0, 1024, rows)
    if psd:
        np.savetxt(
            os.path.join(directory, f"BWpsd{tag}.dat"),
            np.column_stack([freq, np.full(rows, 1e-46)]),
        )
        # Not the PSD, but shares its prefix.
        np.savetxt(
            os.path.join(directory, "BWpsd_components.dat"),
            np.column_stack([freq, freq, freq, freq]),
        )
    if frequency_data:
        np.savetxt(
            os.path.join(directory, f"frequency_data{tag}.dat"),
            np.column_stack([freq, freq, freq]),
        )
    if marker:
        open(os.path.join(directory, ".complete"), "w").close()


@pytest.fixture(autouse=True)
def no_real_credentials(monkeypatch):
    """Submission tests must not ask a real access point for credentials."""
    monkeypatch.setattr(
        "asimov_bayesline.bayesline.issue_credentials", lambda description: None
    )
