"""Guards for the data and blueprints the end-to-end workflow uses."""

import os

import numpy as np
import yaml

HERE = os.path.dirname(__file__)
STRAIN = os.path.join(HERE, "data", "H1-GW150914-4096Hz-12s.txt")


def test_strain_file_is_a_clean_4096_hz_series():
    """bayesline infers the sample rate from the time column, so its
    precision matters: times rounded to 6 decimals read as 4100 Hz."""
    data = np.loadtxt(STRAIN)
    assert data.shape == (12 * 4096, 2)
    np.testing.assert_allclose(np.diff(data[:, 0]), 1 / 4096, rtol=0, atol=1e-9)
    assert np.all(np.isfinite(data[:, 1]))
    # Centred on the event, because bayesline takes a file's midpoint as the
    # trigger.
    assert abs(data[:, 0].mean() - 1126259462.4) < 0.01


def test_blueprints_describe_the_same_analysis():
    with open(os.path.join(HERE, "e2e", "event.yaml")) as handle:
        event = yaml.safe_load(handle)
    with open(os.path.join(HERE, "e2e", "production.yaml")) as handle:
        production = yaml.safe_load(handle)
    assert production["pipeline"] == "bayesline"
    assert event["data"]["data files"]["H1"] == "H1_STRAIN_FILE_PLACEHOLDER"
    # The trigger must be inside the segment, 2 s before its end, and
    # bayesline's wavelet cleaning needs a segment longer than 4 s.
    likelihood = event["likelihood"]
    assert likelihood["segment length"] > 4
    assert likelihood["segment length"] + likelihood["segment start"] == 2
