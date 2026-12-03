# asimov-bayesline

[BayesLine](https://pypi.org/project/bayesline/) PSD estimation for
[Asimov](https://git.ligo.org/asimov/asimov) 0.8.2 and above.

BayesLine estimates the power spectral density of gravitational-wave strain
data with a spline, Lorentzian lines and (optionally) Gaussian bumps, sampled by
a parallel-tempered RJMCMC. This plugin runs it for each interferometer and
publishes the PSDs where other analyses expect them, as `asimov-bayeswave` does
for BayesWave. It only produces PSDs: for signal/glitch reconstructions use
`asimov-bayeswave`.

## Installation

```bash
pip install asimov-bayesline
```

The `bayesline` executable (`pip install "bayesline[all]"`) must be in the
environment the jobs run in: on the `PATH`, in `<[pipelines] environment>/bin`,
or named by `executable:` in the analysis. The plugin does not depend on it.

## Usage

The ledger `pipeline:` name is `bayesline`.

```yaml
kind: analysis
name: generate-psd
pipeline: bayesline
status: ready
```

See [`examples/bayesline-analysis.yaml`](examples/bayesline-analysis.yaml) for a
fuller blueprint, which is checked in CI with
`asimov vocabulary check --pipeline bayesline examples/*.yaml`.

### Standard ledger keys

| key | used for |
| --- | --- |
| `event time` | trigger time |
| `interferometers` | one `bayesline` run for each |
| `likelihood: segment length` (or `data: segment length`) | analysed duration |
| `likelihood: segment start` | where the trigger sits in the segment (`--post-trigger`): an absolute GPS time, or an offset from the trigger. The trigger must lie inside the segment |
| `likelihood: sample rate` | `--nyquist` (half of it) |
| `likelihood: minimum frequency` | `--fmin`. A per-detector dict: each detector's run uses its own value |
| `likelihood: roll off time` | `--tukey-roll` (optional) |
| `data: channels: <ifo>` | `--channel` (optional) |
| `data: data files: <ifo>` | a two-column (time, strain) text file, used instead of fetching (`.gwf`/`.h5`/`.hdf5`/`.hdf` are rejected). `bayesline` takes the file's midpoint as the trigger and ignores `event time`, so `asimov manage build` checks (when the file is visible there; otherwise it warns) that the midpoint is within 0.01 s of `event time`, and the file must extend beyond the segment on both sides |
| `sampler: seed` | `--seed` |
| `supress: <ifo>` | bands (`lower`/`upper`, Hz, `lower` < `upper`; one or a list) set to 1 in the final PSD. Core asimov's vocabulary marks top-level `supress` as owned by BayesWave, so `asimov vocabulary check --pipeline bayesline` reports it as `[foreign]` until asimov shares the term; it is read regardless. `quality: supress:` is also read, as in BayesWave ledgers |
| `executable` | the `bayesline` executable. If set it must exist: a mistyped path is an error, not a fall back to the `PATH` |
| `scheduler: request cpus / memory / disk`, `accounting group` | resources. Defaults: one CPU per `bayesline` process, i.e. `chains` (8 unless set) for each interferometer, and 4 GB per interferometer. `accounting group` is HTCondor-only and is ignored on Slurm; `[condor] user` is optional |

`likelihood: segment length`, `segment start`, `sample rate`, `minimum frequency`,
`event time` and `interferometers` have no defaults: `asimov manage build` stops
with a clear error if one is missing.

### The `bayesline:` namespace, and `sampler:` terms this plugin registers

Registered through the `asimov.vocabulary` entry point
([`vocabulary.yaml`](asimov_bayesline/vocabulary.yaml)).

| key | meaning |
| --- | --- |
| `bayesline: source` | where `bayesline` fetches strain from when no data file is given: `cluster` (LVK frames; its default) or `open` (GWOSC) |
| `bayesline: options` | any other `bayesline` option, e.g. `psd-range: true`; `true` or an empty value is a bare switch, `false` omits it. Options the plugin sets itself (`file`, `duration`, `ifo`, `source`, `channel`, `post-trigger`, `nyquist`, `fmin`, `tukey-roll`, `chains`, `rjmcmc-steps`, `seed`) are rejected. `sampler: sampler kwargs` is not read: it is shared with other pipelines, whose settings would reach `bayesline` through inheritance |
| `sampler: chains` | parallel-tempered chains (`--chains`; bayesline's default is 8) |
| `sampler: iterations` | RJMCMC iterations per chain (`--rjmcmc-steps`) |

For ledgers written for BayesWave, `likelihood: chains` and `likelihood:
iterations` are accepted too; `sampler:` wins if both are set.

`asimov vocabulary lint` reports `sampler.chains` and `sampler.iterations` as
duplicates of the `likelihood` terms owned by BayesWave. That is deliberate: the
proper fix is for asimov to promote them to shared `sampler` terms. CI ignores
those two findings, and fails on any other, until it does.

## How it runs

`bayesline` handles one interferometer per invocation, and the detectors are
independent, so there is no DAG. `asimov manage build` renders a config holding
the command line for each detector (`[bayesline]` section); `manage submit`
turns it into `run_bayesline.sh` and submits that as **one job** through asimov's
scheduler (HTCondor or Slurm), which runs the detectors side by side and fails if
any does. Output is in `<rundir>/<ifo>/`, with logs `bayesline_<ifo>.out/.err` in
`<rundir>`.

**No checkpointing.** `bayesline` has no checkpoint: if a job leaves the
scheduler unfinished it is resubmitted (at most five times) and starts again from
the beginning. After the fifth the production is marked stuck.

A run is complete once every interferometer has a `.complete` marker (which the
job script writes only when that detector's `bayesline` exits 0) *and* a finite
two-column `BWpsd*.dat` *and* its `frequency_data*.dat`. The marker means output
left over from an earlier submission is never mistaken for a finished run (asimov
checks for completion while a job is still running); `manage build`/`submit`
also clears the markers and `<rundir>/asimov-psds/`.

**Below `minimum frequency`.** `bayesline` fills every bin below `--fmin` with a
constant placeholder (0.5926), not an estimate; only bins at and above `fmin` are
meaningful. Analyses should use the same `minimum frequency`.

## Containers and the Open Science Grid

Set `scheduler: container` to run the job in an apptainer image which provides
`bayesline` (with `bayesline[all]`); it need not be installed on the submit
host. HTCondor only.

```yaml
scheduler:
  container: osdf:///igwn/cit/staging/<user>/<image>.sif
  osg: true
```

| key | effect |
| --- | --- |
| `container` | the image. A `/cvmfs/...` path is used in place; anything else is transferred with the job |
| `osg` | allow the job to run away from the local pool (needs `container`). Otherwise `MY.DESIRED_Sites = "nogrid"` |
| `desired sites` | the OSG sites to use |
| `environment variables` | passed to the job. `GWDATAFIND_SERVER` defaults to `https://datafind.igwn.org` when data is fetched |
| `scitoken issuer` | `use_oauth_services`; `scitokens` is used automatically for `osdf://` images and when data is fetched |
| `additional files` | extra files to transfer |
| `analysis executable` | the name of `bayesline` inside the image, if not `bayesline` |

Inputs and outputs are transferred, so nothing relies on a shared filesystem.
Fetching LVK frames from inside a job on the OSG has not yet been tested.

Without a container the job no longer uses `getenv = true`, which LIGO Data Grid
pools refuse; it takes `PATH`, `HOME`, `GWDATAFIND_SERVER`, `LAL_DATA_PATH` and
`NDSSERVER` from the submitting shell.

## Outputs, and using them

When a run completes, the PSD for each interferometer is written (with any
suppression applied) to `<rundir>/asimov-psds/<ifo>-psd.dat`, committed to
`<category>/psds/<sample rate>/<ifo>-psd.dat` in the event repository, copied to
the asimov store, and the production is marked `finished`. If any detector has no
PSD or a commit fails, the production is marked `stuck` instead.

`collect_assets()["psds"]` returns only this production's own
`<rundir>/asimov-psds/<ifo>-psd.dat`. The repository path is shared by every
production of the event (a later production would overwrite it), so it is not
used to hand PSDs on.

Post-processing and anything which uses the PSDs is a separate production with
a `needs:` dependency, which finds them through `production.psds`:

```yaml
kind: analysis
name: bilby-run
pipeline: bilby
needs:
  - generate-psd
```

## XML PSDs

If `convert_psd_ascii2xml` (from RIFT) is installed on the submit host, XML
copies of the final PSDs are made when the job completes, and returned as the
`xml psds` asset which RIFT analyses use.

## Not yet done

- A direct comparison with BayesWave's `glitch_median_PSD_forLI_*.dat` on the
  same data, before mixing the two in one project. On real GW150914 H1 strain
  `BWpsd.dat` agrees with a Welch estimate to within about 10-40% where the
  spectrum is smooth, so it is a physical one-sided PSD.

## Testing

`pytest` runs the unit tests, which mock the scheduler.

Two end-to-end workflows run the real thing, on each scheduler asimov supports:
`asimov init`, apply an event and a production, `asimov manage build submit`, wait
for real `bayesline` output, run `asimov monitor`, and check the production is
`finished` with a physical PSD committed to the event repository and stored.

| workflow | scheduler |
| --- | --- |
| `.github/workflows/e2e.yml` | HTCondor (`htcondor/mini`) |
| `.github/workflows/e2e-slurm.yml` | Slurm: a real `slurmctld`, `slurmd` and `slurmdbd` with a MariaDB accounting database, in an `ubuntu:24.04` container (`.github/scripts/setup-slurm.sh`) |

Both run the same checks (`tests/e2e/*.py`), on 12 s of real GW150914 H1 strain
from GWOSC, vendored as text in `tests/data/` so the tests need no network or
data service.

`setup-slurm.sh` can also be run on any Debian/Ubuntu machine without systemd, to
try the plugin against a local single-node Slurm. Accounting has to be real:
with `accounting_storage/none`, Slurm 23.11 leaves every job pending as
`InvalidAccount`.

asimov's Slurm scheduler accepts only `MB` or `GB` memory units (`request memory:
4096MB`); anything else is reported as a submission error.
