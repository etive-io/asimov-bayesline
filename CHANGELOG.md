# Changelog

## Unreleased

- XML copies of the final PSDs, for RIFT, if `convert_psd_ascii2xml` is installed.
- `scheduler: container` runs the job in an apptainer image, with file transfer,
  and `scheduler: osg` allows it onto the Open Science Grid.
- Jobs no longer set `getenv = true` on HTCondor, which LIGO Data Grid pools
  refuse.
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
- Completion needs a per-detector `.complete` marker written by the job script
  on success; `build_dag` clears markers and `asimov-psds/`, so stale output no
  longer makes a running job look finished.
- `after_completion` marks the production `stuck` (and does not finish it) if a
  detector has no PSD or a repository commit fails.
- Default `request cpus` is `interferometers * chains` (8 chains unless set).
- No `accounting_group` on Slurm; `[condor] user` is optional.
- Reaching the resurrection limit now raises, so asimov marks the production
  stuck.
- `data files`: binary formats are rejected, and the file's midpoint must match
  `event time` (as `bayesline` uses the midpoint as the trigger).
- An `executable:` which cannot be found is an error; extra options cannot
  override flags the plugin sets; bad `supress` bands are rejected.
- `collect_assets()` returns only `<rundir>/asimov-psds/<ifo>-psd.dat`.
- Sample rates appear as integers in paths and names; the job script forwards
  termination to `bayesline`; `interferometers` may be a single string;
  `__version__` is read from package metadata.
- Extra `bayesline` options move from the shared `sampler: sampler kwargs` to
  `bayesline: options`, so other pipelines' sampler settings never reach
  `bayesline`.
- CI: vocabulary lint is blocking apart from the two known duplicate terms.
- README: top-level `supress` is flagged `[foreign]` by asimov's vocabulary check.
- A memory unit asimov's Slurm scheduler rejects is now reported as a failed
  submission, not an unhandled `ValueError`.
