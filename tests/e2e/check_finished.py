"""Check the end-to-end production finished and handed on the final PSD."""

import os

from asimov import current_ledger as ledger

event = ledger.get_event("FAKE_BAYESLINE_TEST_EVENT")[0]
production = next(p for p in event.productions if p.name == "generate-psd")
status = str(production.status).lower()
print("generate-psd status:", status)
assert status == "finished", f"Unexpected status: {status}"
# The PSD later analyses use is the one committed to the event repository,
# not bayesline's raw output in the run directory.
psds = production.pipeline.collect_assets()["psds"]
print("PSDs handed on:", psds)
assert set(psds) == {"H1"}, f"wrong detectors: {set(psds)}"
for ifo, path in psds.items():
    assert os.path.exists(path), f"{ifo}: {path} does not exist"
    assert path.endswith(
        "analyses/psds/2048/H1-psd.dat"
    ), f"{ifo}: not the repository PSD: {path}"
# Nothing derived is written into the ledger.
assert "psds" not in production.meta, "psds were written into the ledger"
