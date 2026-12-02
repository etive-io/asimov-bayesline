"""Run `asimov monitor` until the end-to-end production finishes.

asimov's monitor sees the job leave the scheduler and calls
detect_completion() and after_completion(). Retry for a while: the job can
still be in the queue the moment its output appears.
"""

import subprocess
import time

from asimov import current_ledger as ledger


def status():
    event = ledger.get_event("FAKE_BAYESLINE_TEST_EVENT")[0]
    production = next(p for p in event.productions if p.name == "generate-psd")
    return str(production.status).lower()


for attempt in range(20):
    subprocess.run(["asimov", "monitor"], check=True)
    print("attempt", attempt, "status:", status(), flush=True)
    if status() in ("finished", "uploaded"):
        break
    time.sleep(15)
else:
    raise SystemExit("generate-psd never reached finished")
