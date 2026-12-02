"""Check the end-to-end production finished and handed on the final PSD."""

import os

from asimov import current_ledger as ledger

event = ledger.get_event("FAKE_BAYESLINE_TEST_EVENT")[0]
production = next(p for p in event.productions if p.name == "generate-psd")
status = str(production.status).lower()
print("generate-psd status:", status)
assert status == "finished", f"Unexpected status: {status}"
# The PSD handed on is this production's own final copy (suppression
# applied), not bayesline's raw output nor the repository copy shared by
# every production of the event.
psds = production.pipeline.collect_assets()["psds"]
print("PSDs handed on:", psds)
assert set(psds) == {"H1"}, f"wrong detectors: {set(psds)}"
for ifo, path in psds.items():
    assert os.path.exists(path), f"{ifo}: {path} does not exist"
    assert path.endswith(
        "asimov-psds/H1-psd.dat"
    ), f"{ifo}: not the production's final PSD: {path}"
# The final PSD was also committed to the event repository.
repository = os.path.join(
    event.repository.directory, "analyses", "psds", "2048", "H1-psd.dat"
)
assert os.path.exists(repository), f"{repository} was not committed"
# Nothing derived is written into the ledger.
assert "psds" not in production.meta, "psds were written into the ledger"
