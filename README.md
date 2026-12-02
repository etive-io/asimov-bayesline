# asimov-bayesline

[BayesLine](https://pypi.org/project/bayesline/) PSD estimation for
[Asimov](https://git.ligo.org/asimov/asimov) 0.8.2 and above.

BayesLine estimates the power spectral density of gravitational-wave strain
data with a spline, Lorentzian lines and (optionally) Gaussian bumps, sampled by
a parallel-tempered RJMCMC. This plugin runs it once per interferometer and
publishes the PSDs where other analyses expect them, as `asimov-bayeswave` does
for BayesWave. It only produces PSDs: for signal/glitch reconstructions use
`asimov-bayeswave`.

## Installation

```bash
pip install asimov-bayesline
```

The `bayesline` executable (`pip install "bayesline[all]"`) must be on the
`PATH` of the jobs, or `scheduler.executable`/the asimov `[pipelines]
environment` must point at it.

## Usage

```yaml
kind: analysis
name: generate-psd
pipeline: bayesline
status: ready
sampler:
  chains: 8
  iterations: 100000      # per chain; `--rjmcmc-steps`
  kwargs:                 # any other bayesline option; empty value = switch
    psd-range: ""
```

The data and segment come from the event, as for other pipelines:

| ledger key | used for |
| --- | --- |
| `event time` | trigger time |
| `likelihood.segment length` (or `data.segment length`) | analysed duration |
| `likelihood.segment start` | where the trigger sits in the segment (`--post-trigger`); absolute GPS or an offset from the trigger |
| `likelihood.sample rate` | `--nyquist` (half of it) |
| `likelihood.minimum frequency` | `--fmin`, per interferometer |
| `likelihood.roll off time` | `--tukey-roll` |
| `data.channels.<ifo>` | `--channel` |
| `data.source` | `cluster` (default) or `open` (GWOSC) |
| `data.strain files.<ifo>` | a two-column strain file, used instead of fetching; its midpoint is taken as the trigger, so it must extend beyond the segment |
| `quality.supress.<ifo>` | bands to set to 1 in the final PSD |
| `scheduler.*` | `request cpus`, `request memory`, `request disk`, `accounting group` |

## Outputs

`<category>/psds/<sample rate>/<ifo>-psd.dat` in the event repository, a copy in
the asimov store, and `meta["psds"]`. A run is complete once every
interferometer has a finite two-column `BWpsd*.dat` *and* its
`frequency_data*.dat` (which `bayesline` writes afterwards).

## Not yet done

- XML-format PSDs (`convert_psd_ascii2xml`), which `asimov-bayeswave` also offers.
- An end-to-end test against real data (the unit tests use fake outputs).
- Checking that `BWpsd.dat` has the same normalisation as BayesWave's
  `glitch_median_PSD_forLI_*.dat` before mixing the two in one project.
