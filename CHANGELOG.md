# Changelog

## Unreleased

- Initial `bayesline` pipeline for asimov >= 0.8.2: one `bayesline` job per
  interferometer, run through a DAG on asimov's scheduler (HTCondor or Slurm).
- PSDs are committed to `<category>/psds/<sample rate>/<ifo>-psd.dat`, stored
  in the asimov store, and recorded in `meta["psds"]`, so `needs:` dependents
  consume them exactly as they do BayesWave's. `quality.supress` is honoured.
