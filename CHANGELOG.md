# Changelog

## Unreleased

- Initial `bayesline` pipeline for asimov >= 0.8.2. One job runs `bayesline` for
  each interferometer side by side and fails if any does.
- PSDs are committed to `<category>/psds/<sample rate>/<ifo>-psd.dat`, stored in
  the asimov store and returned by `collect_assets()`, so `needs:` dependents
  consume them as they do BayesWave's. `supress` is honoured.
- Registers its ledger vocabulary: `bayesline: source`, `sampler: chains` and
  `sampler: iterations` (BayesWave's `likelihood: chains/iterations` are also
  accepted).
- End-to-end CI workflow on HTCondor, using real GW150914 H1 strain
  (`tests/data/`, `tests/e2e/`).
- End-to-end CI workflow on Slurm, against a real slurmctld/slurmd/slurmdbd; the
  HTCondor and Slurm workflows share their checks (`tests/e2e/*.py`).
- A memory unit asimov's Slurm scheduler rejects is now reported as a failed
  submission, not an unhandled `ValueError`.
