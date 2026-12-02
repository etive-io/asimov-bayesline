"""Tests for the BayesLine pipeline."""

import copy
import os
import sys
import shlex
import stat
from importlib.metadata import entry_points

from unittest.mock import MagicMock

import numpy as np
import pytest
from asimov.pipeline import PipelineException
from liquid import Liquid

from asimov_bayesline import BayesLine
from asimov_bayesline.condor import issue_credentials
from asimov_bayesline.bayesline import BAYESLINE_DEFAULT_CHAINS
from tests.conftest import write_outputs


def render(pipeline, production):
    """Render the real bundled template, as `asimov manage build` does."""
    return Liquid(pipeline.config_template).render(
        production=production, analysis=production, pipeline=pipeline, config={}
    )


@pytest.fixture
def config_file(pipeline, mock_production, tmp_path):
    """The rendered config, where `find_prods` says it is."""
    directory = tmp_path / "repo" / "analyses"
    directory.mkdir(parents=True)
    (directory / "generate-psd.ini").write_text(render(pipeline, mock_production))
    return str(directory / "generate-psd.ini")


@pytest.fixture
def fake_executable(pipeline, monkeypatch, tmp_path):
    exe = tmp_path / "bayesline"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setattr(pipeline, "_executable", lambda: str(exe))
    return str(exe)


def args_of(pipeline, ifo):
    return shlex.split(pipeline.command_line(ifo))


class TestInit:
    def test_wrong_pipeline_is_rejected(self, mock_production, mock_config):
        mock_production.pipeline = "bayeswave"
        with pytest.raises(PipelineException):
            BayesLine(mock_production)

    def test_entry_points_are_registered(self):
        pipelines = {e.name: e.value for e in entry_points(group="asimov.pipelines")}
        vocabularies = {
            e.name: e.value for e in entry_points(group="asimov.vocabulary")
        }
        assert pipelines["bayesline"] == "asimov_bayesline:BayesLine"
        assert vocabularies["bayesline"] == "asimov_bayesline:vocabulary"

    def test_declares_psd_output(self, pipeline):
        assert "psd" in pipeline.available_outputs

    def test_template_exists(self, pipeline):
        assert os.path.exists(pipeline.config_template)


class TestBeforeConfig:
    def test_complete_ledger_passes(self, pipeline):
        pipeline.before_config()

    @pytest.mark.parametrize(
        "path",
        [
            ("event time",),
            ("interferometers",),
            ("likelihood", "sample rate"),
            ("likelihood", "minimum frequency"),
            ("likelihood", "segment start"),
            ("likelihood", "segment length"),
        ],
    )
    def test_missing_input_raises(self, pipeline, mock_production, path):
        target = mock_production.meta
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]
        with pytest.raises(PipelineException) as error:
            pipeline.before_config()
        assert path[-1] in str(error.value)

    def test_segment_length_may_come_from_data(self, pipeline, mock_production):
        del mock_production.meta["likelihood"]["segment length"]
        mock_production.meta["data"]["segment length"] = 8
        pipeline.before_config()

    def test_a_detector_without_a_minimum_frequency(self, pipeline, mock_production):
        del mock_production.meta["likelihood"]["minimum frequency"]["L1"]
        with pytest.raises(PipelineException, match="L1"):
            pipeline.before_config()

    def test_trigger_outside_the_segment(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["segment start"] = 1126259400
        with pytest.raises(PipelineException, match="not inside"):
            pipeline.before_config()

    def test_does_not_write_to_the_ledger(self, pipeline, mock_production):
        before = copy.deepcopy(mock_production.meta)
        pipeline.before_config()
        assert mock_production.meta == before


DATA_FILE = os.path.join(
    os.path.dirname(__file__), "data", "H1-GW150914-4096Hz-12s.txt"
)


class TestDataFiles:
    def test_the_vendored_file_is_centred_on_the_event(self, pipeline, mock_production):
        mock_production.meta["data"]["data files"] = {"H1": DATA_FILE}
        pipeline.before_config()

    @pytest.mark.parametrize("suffix", [".gwf", ".h5", ".hdf5", ".hdf", ".GWF"])
    def test_binary_formats_are_rejected(self, pipeline, mock_production, suffix):
        mock_production.meta["data"]["data files"] = {"H1": f"/data/H1{suffix}"}
        with pytest.raises(PipelineException, match="two-column text"):
            pipeline.before_config()

    def test_midpoint_must_match_the_event_time(self, pipeline, mock_production):
        mock_production.meta["data"]["data files"] = {"H1": DATA_FILE}
        mock_production.meta["event time"] = 1126259462.0
        mock_production.meta["likelihood"]["segment start"] = -4
        with pytest.raises(PipelineException, match="midpoint"):
            pipeline.before_config()

    def test_a_file_which_is_not_there_is_skipped(
        self, pipeline, mock_production, caplog
    ):
        mock_production.meta["data"]["data files"] = {"H1": "/nowhere/H1.txt"}
        pipeline.before_config()
        assert "cannot be checked" in caplog.text

    def test_an_unreadable_file_is_rejected(self, pipeline, mock_production, tmp_path):
        bad = tmp_path / "bad.txt"
        bad.write_text("# nothing\nnot numbers\n")
        mock_production.meta["data"]["data files"] = {"H1": str(bad)}
        with pytest.raises(PipelineException, match="readable"):
            pipeline.before_config()

    def test_a_short_file_is_rejected(self, pipeline, mock_production, tmp_path):
        bad = tmp_path / "short.txt"
        bad.write_text("1126259462.4 1e-20\n")
        mock_production.meta["data"]["data files"] = {"H1": str(bad)}
        with pytest.raises(PipelineException, match="readable"):
            pipeline.before_config()


class TestSegment:
    def test_post_trigger_from_absolute_start(self, pipeline):
        assert pipeline.post_trigger == pytest.approx(4.0)

    def test_post_trigger_from_relative_start(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["segment start"] = -6
        assert pipeline.post_trigger == pytest.approx(2.0)

    def test_minimum_frequency_is_per_detector(self, pipeline):
        assert pipeline.minimum_frequency("H1") == 20
        assert pipeline.minimum_frequency("L1") == 25

    def test_scalar_minimum_frequency(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["minimum frequency"] = 30
        assert pipeline.minimum_frequency("H1") == 30


class TestCommandLine:
    def test_fetching_data(self, pipeline):
        args = args_of(pipeline, "L1")
        assert args[:2] == ["1126259462.4", "8"]
        assert args[args.index("--ifo") + 1] == "L1"
        assert args[args.index("--channel") + 1] == "L1:GDS-CALIB_STRAIN_CLEAN_AR"
        assert float(args[args.index("--post-trigger") + 1]) == 4.0
        assert args[args.index("--nyquist") + 1] == "1024"
        assert args[args.index("--fmin") + 1] == "25"
        assert args[args.index("--chains") + 1] == "4"

    def test_source_is_only_passed_when_set(self, pipeline, mock_production):
        assert "--source" not in args_of(pipeline, "H1")
        mock_production.meta["bayesline"] = {"source": "open"}
        args = args_of(pipeline, "H1")
        assert args[args.index("--source") + 1] == "open"

    def test_data_files_replace_fetching(self, pipeline, mock_production):
        mock_production.meta["data"]["data files"] = {"H1": "/data/H1.txt"}
        args = args_of(pipeline, "H1")
        assert args[:4] == ["--file", "/data/H1.txt", "--duration", "8"]
        assert "--ifo" not in args
        assert float(args[args.index("--post-trigger") + 1]) == 4.0
        # L1 has no file, so still fetches.
        assert args_of(pipeline, "L1")[0] == "1126259462.4"

    def test_roll_off_and_seed(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["roll off time"] = 0.4
        mock_production.meta["sampler"]["seed"] = 7
        args = args_of(pipeline, "H1")
        assert args[args.index("--tukey-roll") + 1] == "0.4"
        assert args[args.index("--seed") + 1] == "7"

    def test_sampler_settings_from_the_sampler_section(self, pipeline, mock_production):
        mock_production.meta["sampler"] = {"chains": 2, "iterations": 5000}
        args = args_of(pipeline, "H1")
        assert args[args.index("--chains") + 1] == "2"
        assert args[args.index("--rjmcmc-steps") + 1] == "5000"

    def test_sampler_settings_fall_back_to_likelihood(self, pipeline, mock_production):
        # BayesWave's ledgers.
        mock_production.meta["sampler"] = {}
        mock_production.meta["likelihood"].update(chains=6, iterations=9000)
        args = args_of(pipeline, "H1")
        assert args[args.index("--chains") + 1] == "6"
        assert args[args.index("--rjmcmc-steps") + 1] == "9000"

    def test_sampler_wins_over_likelihood(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["chains"] = 6
        mock_production.meta["sampler"]["chains"] = 3
        args = args_of(pipeline, "H1")
        assert args[args.index("--chains") + 1] == "3"

    def test_unset_sampler_settings_are_left_to_bayesline(
        self, pipeline, mock_production
    ):
        mock_production.meta["sampler"] = {}
        args = args_of(pipeline, "H1")
        assert "--chains" not in args and "--rjmcmc-steps" not in args

    def test_pass_through_options(self, pipeline, mock_production):
        mock_production.meta["bayesline"] = {
            "options": {
                "psd-range": True,
                "write-glitch": "",
                "linecut": 0.5,
                "no-tukey": False,
            }
        }
        args = args_of(pipeline, "H1")
        assert "--psd-range" in args and "--write-glitch" in args
        assert args[args.index("--linecut") + 1] == "0.5"
        assert "--no-tukey" not in args

    def test_sampler_kwargs_are_not_passed_to_bayesline(
        self, pipeline, mock_production
    ):
        # `sampler kwargs` is shared: bilby's settings can be inherited here.
        mock_production.meta["sampler"]["sampler kwargs"] = {"nlive": 1000}
        assert "--nlive" not in args_of(pipeline, "H1")
        pipeline.before_config()

    @pytest.mark.parametrize(
        "key",
        ["chains", "--chains", "rjmcmc_steps", "post-trigger", "ifo", "file", "seed"],
    )
    def test_managed_flags_cannot_be_overridden(self, pipeline, mock_production, key):
        mock_production.meta["bayesline"] = {"options": {key: 3}}
        with pytest.raises(PipelineException, match="override"):
            pipeline.command_line("H1")
        with pytest.raises(PipelineException, match="override"):
            pipeline.before_config()

    @pytest.mark.parametrize(
        "key",
        ["duration", "source", "channel", "nyquist", "fmin", "tukey-roll"],
    )
    def test_every_managed_flag_is_rejected(self, pipeline, mock_production, key):
        mock_production.meta["bayesline"] = {"options": {key: 1}}
        with pytest.raises(PipelineException):
            pipeline.before_config()

    def test_a_single_detector_string(self, pipeline, mock_production):
        mock_production.meta["interferometers"] = "H1"
        assert pipeline._ifos == ["H1"]


class TestConfigRendering:
    def test_one_command_per_detector(self, pipeline, mock_production):
        text = render(pipeline, mock_production)
        assert "[bayesline]" in text
        assert f"H1 = {pipeline.command_line('H1')}" in text
        assert f"L1 = {pipeline.command_line('L1')}" in text

    def test_rendering_does_not_write_to_the_ledger(self, pipeline, mock_production):
        before = copy.deepcopy(mock_production.meta)
        render(pipeline, mock_production)
        assert mock_production.meta == before

    def test_values_with_percent_signs_survive(self, pipeline, mock_production):
        mock_production.meta["data"]["channels"]["H1"] = "H1:100%_CHANNEL"
        text = render(pipeline, mock_production)
        assert "100%_CHANNEL" in text


class TestBuildDag:
    def test_writes_a_script_for_every_detector(
        self, pipeline, mock_production, config_file, fake_executable
    ):
        script = pipeline.build_dag()
        rundir = mock_production.rundir
        assert script == os.path.join(rundir, "run_bayesline.sh")
        assert os.stat(script).st_mode & stat.S_IXUSR
        text = open(script).read()
        for ifo in ("H1", "L1"):
            assert f"cd {rundir}/{ifo} && {fake_executable}" in text
            assert os.path.isdir(os.path.join(rundir, ifo))
        assert "--channel L1:GDS-CALIB_STRAIN_CLEAN_AR" in text
        assert "wait" in text and "exit $status" in text
        assert "trap" in text and "kill 0" in text

    def test_script_is_valid_shell(
        self, pipeline, mock_production, config_file, fake_executable
    ):
        import subprocess

        script = pipeline.build_dag()
        subprocess.run(["bash", "-n", script], check=True)

    def test_script_fails_if_any_detector_fails(
        self, pipeline, mock_production, config_file, tmp_path, monkeypatch
    ):
        import subprocess

        exe = tmp_path / "flaky"
        exe.write_text('#!/bin/bash\n[[ "$*" == *--ifo\\ L1* ]] && exit 3\nexit 0\n')
        exe.chmod(0o755)
        monkeypatch.setattr(pipeline, "_executable", lambda: str(exe))
        script = pipeline.build_dag()
        assert subprocess.run([script]).returncode == 1
        # Only the detector which succeeded is marked complete.
        rundir = mock_production.rundir
        assert os.path.exists(os.path.join(rundir, "H1", ".complete"))
        assert not os.path.exists(os.path.join(rundir, "L1", ".complete"))

    def test_script_marks_every_detector_when_all_succeed(
        self, pipeline, mock_production, config_file, tmp_path, monkeypatch
    ):
        import subprocess

        exe = tmp_path / "fine"
        exe.write_text("#!/bin/bash\nexit 0\n")
        exe.chmod(0o755)
        monkeypatch.setattr(pipeline, "_executable", lambda: str(exe))
        assert subprocess.run([pipeline.build_dag()]).returncode == 0
        for ifo in ("H1", "L1"):
            assert os.path.exists(
                os.path.join(mock_production.rundir, ifo, ".complete")
            )

    def test_rebuilding_clears_stale_completion(
        self, pipeline, mock_production, config_file, fake_executable
    ):
        rundir = mock_production.rundir
        for ifo in ("H1", "L1"):
            write_outputs(os.path.join(rundir, ifo))
        os.makedirs(os.path.join(rundir, "asimov-psds"))
        open(os.path.join(rundir, "asimov-psds", "H1-psd.dat"), "w").close()
        assert pipeline.detect_completion()
        pipeline.build_dag()
        assert not pipeline.detect_completion()
        assert not os.path.exists(os.path.join(rundir, "H1", ".complete"))
        assert not os.path.exists(os.path.join(rundir, "asimov-psds"))
        assert pipeline.collect_assets() == {"psds": {}}

    def test_dryrun_leaves_completion_alone(
        self, pipeline, mock_production, config_file, fake_executable
    ):
        for ifo in ("H1", "L1"):
            write_outputs(os.path.join(mock_production.rundir, ifo))
        pipeline.build_dag(dryrun=True)
        assert pipeline.detect_completion()

    def test_script_succeeds_if_all_succeed(
        self, pipeline, mock_production, config_file, tmp_path, monkeypatch
    ):
        import subprocess

        exe = tmp_path / "fine"
        exe.write_text("#!/bin/bash\nexit 0\n")
        exe.chmod(0o755)
        monkeypatch.setattr(pipeline, "_executable", lambda: str(exe))
        assert subprocess.run([pipeline.build_dag()]).returncode == 0

    def test_missing_rundir_raises(self, pipeline, mock_production):
        mock_production.rundir = None
        with pytest.raises(PipelineException, match="run directory"):
            pipeline.build_dag()

    def test_missing_config_raises(self, pipeline, mock_production):
        mock_production.event.repository.find_prods.return_value = []
        with pytest.raises(PipelineException, match="No configuration file"):
            pipeline.build_dag()

    def test_config_from_another_pipeline_raises(
        self, pipeline, mock_production, config_file
    ):
        open(config_file, "w").write("[engine]\nx = 1\n")
        with pytest.raises(PipelineException, match="not a BayesLine configuration"):
            pipeline.build_dag()

    def test_stale_config_missing_a_detector_raises(
        self, pipeline, mock_production, config_file
    ):
        text = open(config_file).read().split("L1 =")[0]
        open(config_file, "w").write(text)
        with pytest.raises(PipelineException, match="L1"):
            pipeline.build_dag()

    def test_dryrun_creates_nothing(
        self, pipeline, mock_production, config_file, fake_executable, capsys
    ):
        pipeline.build_dag(dryrun=True)
        assert not os.path.exists(mock_production.rundir)
        assert "--ifo H1" in capsys.readouterr().out

    def test_missing_executable(self, pipeline, monkeypatch, mock_config):
        monkeypatch.setattr("asimov_bayesline.bayesline.shutil.which", lambda *_: None)
        with pytest.raises(PipelineException, match="bayesline executable"):
            pipeline._executable()

    def test_a_mistyped_explicit_executable_does_not_fall_back(
        self, pipeline, mock_production, monkeypatch, mock_config
    ):
        mock_production.meta["executable"] = "/nowhere/bayesline"
        monkeypatch.setattr(
            "asimov_bayesline.bayesline.shutil.which",
            lambda name: None if name.startswith("/nowhere") else "/usr/bin/bayesline",
        )
        with pytest.raises(PipelineException, match="/nowhere/bayesline"):
            pipeline._executable()

    def test_explicit_executable_is_used(
        self, pipeline, mock_production, monkeypatch, mock_config, tmp_path
    ):
        exe = tmp_path / "mine"
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)
        mock_production.meta["executable"] = str(exe)
        assert pipeline._executable() == str(exe)

    def test_environment_is_the_default(self, pipeline, monkeypatch, mock_config):
        monkeypatch.setattr(
            "asimov_bayesline.bayesline.shutil.which",
            lambda name: name if name == "/opt/conda/bin/bayesline" else None,
        )
        assert pipeline._executable() == "/opt/conda/bin/bayesline"


class RecordingScheduler:
    def __init__(self, job_id=42, error=None):
        self.jobs, self.job_id, self.error = [], job_id, error

    def submit(self, job):
        if self.error:
            raise self.error
        self.jobs.append(job)
        return self.job_id


class TestSubmit:
    def test_submits_one_job_through_the_scheduler(
        self, pipeline, mock_production, config_file, fake_executable, monkeypatch
    ):
        scheduler = RecordingScheduler()
        monkeypatch.setattr(pipeline, "_scheduler", scheduler)
        assert pipeline.submit_dag() == 42
        assert len(scheduler.jobs) == 1
        job = scheduler.jobs[0]
        assert job.executable == os.path.join(
            mock_production.rundir, "run_bayesline.sh"
        )
        assert mock_production.job_id == 42
        assert mock_production.status == "running"

    def test_resources_default_per_chain_and_detector(
        self, pipeline, mock_production, config_file, fake_executable, monkeypatch
    ):
        scheduler = RecordingScheduler()
        monkeypatch.setattr(pipeline, "_scheduler", scheduler)
        pipeline.submit_dag()
        kwargs = scheduler.jobs[0].kwargs
        # Two detectors, four chains (from the ledger) each.
        assert kwargs["cpus"] == "8"
        assert kwargs["memory"] == "8192MB"
        assert kwargs["batch_name"] == "BayesLine/GW150914/generate-psd"

    def test_cpus_default_to_bayesline_default_chains(
        self, pipeline, mock_production, config_file, fake_executable, monkeypatch
    ):
        del mock_production.meta["sampler"]["chains"]
        scheduler = RecordingScheduler()
        monkeypatch.setattr(pipeline, "_scheduler", scheduler)
        pipeline.submit_dag()
        assert BAYESLINE_DEFAULT_CHAINS == 8
        assert scheduler.jobs[0].kwargs["cpus"] == str(2 * BAYESLINE_DEFAULT_CHAINS)

    def test_scheduler_resources_and_accounting_passthrough(
        self, pipeline, mock_production, config_file, fake_executable, monkeypatch
    ):
        mock_production.meta["scheduler"].update(
            {"request cpus": 8, "request memory": "1GB", "request disk": "2GB"}
        )
        scheduler = RecordingScheduler()
        monkeypatch.setattr(pipeline, "_scheduler", scheduler)
        pipeline.submit_dag()
        kwargs = scheduler.jobs[0].kwargs
        assert kwargs["cpus"] == "8"
        assert kwargs["memory"] == "1GB"
        assert kwargs["disk"] == "2GB"
        assert kwargs["accounting_group"] == "ligo.dev.o4.cbc.pe.bayeswave"
        assert kwargs["accounting_group_user"] == "test.user"

    def test_slurm_gets_no_accounting_group(
        self, pipeline, mock_production, config_file, fake_executable, monkeypatch
    ):
        from asimov.scheduler import Slurm

        class RecordingSlurm(RecordingScheduler, Slurm):
            def __init__(self):
                RecordingScheduler.__init__(self)

        monkeypatch.setattr(pipeline, "_scheduler", RecordingSlurm())
        pipeline.submit_dag()
        kwargs = pipeline.scheduler.jobs[0].kwargs
        assert "accounting_group" not in kwargs
        assert "accounting_group_user" not in kwargs

    def test_no_condor_user_omits_only_the_user(
        self,
        pipeline,
        mock_production,
        config_file,
        fake_executable,
        monkeypatch,
        mock_config,
    ):
        monkeypatch.setattr(
            "asimov_bayesline.bayesline.config.get",
            lambda section, key, **kw: kw.get("fallback"),
        )
        scheduler = RecordingScheduler()
        monkeypatch.setattr(pipeline, "_scheduler", scheduler)
        pipeline.submit_dag()
        kwargs = scheduler.jobs[0].kwargs
        assert kwargs["accounting_group"] == "ligo.dev.o4.cbc.pe.bayeswave"
        assert "accounting_group_user" not in kwargs

    def test_dryrun_skips_submission(
        self,
        pipeline,
        mock_production,
        config_file,
        fake_executable,
        monkeypatch,
        capsys,
    ):
        scheduler = RecordingScheduler()
        monkeypatch.setattr(pipeline, "_scheduler", scheduler)
        assert pipeline.submit_dag(dryrun=True) is None
        assert scheduler.jobs == []
        assert not os.path.exists(mock_production.rundir)
        assert "SUBMIT DESCRIPTION" in capsys.readouterr().out
        assert mock_production.status == "wait"

    @pytest.mark.parametrize(
        "error",
        [RuntimeError("no schedd"), FileNotFoundError("x"), ValueError("memory unit")],
    )
    def test_scheduler_failure(
        self, pipeline, config_file, fake_executable, monkeypatch, error
    ):
        monkeypatch.setattr(pipeline, "_scheduler", RecordingScheduler(error=error))
        with pytest.raises(PipelineException, match="could not be submitted"):
            pipeline.submit_dag()

    def test_does_not_write_to_the_ledger(
        self, pipeline, mock_production, config_file, fake_executable, monkeypatch
    ):
        before = copy.deepcopy(mock_production.meta)
        monkeypatch.setattr(pipeline, "_scheduler", RecordingScheduler())
        pipeline.submit_dag()
        assert mock_production.meta == before


class TestContainer:
    """``scheduler: container``, on the local pool and on the OSG."""

    IMAGE = "osdf:///igwn/cit/staging/someone/psd.sif"

    @pytest.fixture
    def submit(self, pipeline, mock_production, config_file, monkeypatch):
        def go(**scheduler):
            mock_production.meta["scheduler"].update(scheduler)
            recorder = RecordingScheduler()
            monkeypatch.setattr(pipeline, "_scheduler", recorder)
            pipeline.submit_dag()
            return recorder.jobs[0].to_htcondor()

        return go

    def test_image_is_transferred_and_selected(self, submit, mock_production):
        description = submit(container=self.IMAGE)
        assert description["MY.SingularityImage"] == '"./psd.sif"'
        assert description["transfer_input_files"].split(",")[0] == self.IMAGE
        assert description["requirements"] == "(HAS_SINGULARITY=?=True)"
        assert description["should_transfer_files"] == "YES"
        assert description["use_oauth_services"] == "scitokens"
        assert description["initialdir"] == mock_production.rundir
        assert "getenv" not in description
        assert description["MY.DESIRED_Sites"] == '"nogrid"'

    def test_outputs_come_back(self, submit):
        outputs = submit(container=self.IMAGE)["transfer_output_files"].split(",")
        assert {"H1", "L1", "bayesline_H1.out", "bayesline_L1.err"} <= set(outputs)

    def test_cvmfs_image_is_not_transferred(self, submit, mock_production):
        mock_production.meta["bayesline"] = {"source": "open"}
        image = "/cvmfs/singularity.opensciencegrid.org/x/y:latest"
        description = submit(container=image)
        assert description["MY.SingularityImage"] == f'"{image}"'
        assert "transfer_input_files" not in description
        assert "use_oauth_services" not in description

    def test_osg_with_desired_sites_and_environment(self, submit):
        description = submit(
            container=self.IMAGE,
            osg=True,
            **{
                "desired sites": ["CIT", "NIKHEF"],
                "environment variables": {"OMP_NUM_THREADS": 1},
            },
        )
        assert description["MY.DESIRED_Sites"] == '"CIT,NIKHEF"'
        assert "OMP_NUM_THREADS=1" in description["environment"]
        assert (
            "GWDATAFIND_SERVER=https://datafind.igwn.org" in description["environment"]
        )

    def test_osg_without_sites_is_unrestricted(self, submit):
        assert "MY.DESIRED_Sites" not in submit(container=self.IMAGE, osg=True)

    def test_osg_needs_a_container(self, pipeline, mock_production):
        mock_production.meta["scheduler"]["osg"] = True
        with pytest.raises(PipelineException, match="needs `scheduler: container`"):
            pipeline.before_config()

    def test_script_uses_nothing_from_the_submit_host(
        self, pipeline, mock_production, config_file
    ):
        mock_production.meta["scheduler"]["container"] = self.IMAGE
        text = open(pipeline.build_dag()).read()
        assert mock_production.rundir not in text
        assert "(cd H1 && bayesline " in text

    def test_script_runs_in_a_bare_directory(
        self, pipeline, mock_production, config_file, tmp_path
    ):
        import shutil
        import subprocess

        strain = tmp_path / "strain.txt"
        strain.write_text("0 0\n1 0\n")
        mock_production.meta["data"]["data files"] = {
            "H1": str(strain),
            "L1": str(strain),
        }
        with open(config_file, "w") as handle:
            handle.write(render(pipeline, mock_production))
        mock_production.meta["scheduler"]["container"] = self.IMAGE
        script = pipeline.build_dag()

        # What the execute node sees: the script and the transferred inputs.
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        shutil.copy(script, scratch)
        shutil.copytree(
            os.path.join(mock_production.rundir, "inputs"), scratch / "inputs"
        )
        bin_directory = tmp_path / "bin"
        bin_directory.mkdir()
        stand_in = bin_directory / "bayesline"
        stand_in.write_text('#!/bin/bash\ntest -f "$2"\n')
        stand_in.chmod(0o755)
        environment = dict(os.environ, PATH=f"{bin_directory}:{os.environ['PATH']}")
        subprocess.run(["./run_bayesline.sh"], cwd=scratch, env=environment, check=True)
        for ifo in ("H1", "L1"):
            assert (scratch / ifo / ".complete").exists()

    def test_missing_data_file(self, pipeline, mock_production, config_file):
        mock_production.meta["data"]["data files"] = {"H1": "/nowhere/H1.txt"}
        with open(config_file, "w") as handle:
            handle.write(render(pipeline, mock_production))
        mock_production.meta["scheduler"]["container"] = self.IMAGE
        with pytest.raises(PipelineException, match="/nowhere/H1.txt"):
            pipeline.build_dag()

    def test_without_a_container_no_blanket_getenv(self, fake_executable, submit):
        description = submit()
        assert description["getenv"] != "true"
        assert "GWDATAFIND_SERVER" in description["getenv"]
        assert "MY.SingularityImage" not in description


class TestCredentials:
    """The bindings submit doesn't get credentials, so the plugin asks."""

    def test_requested_for_the_named_services(self, monkeypatch):
        bindings = MagicMock()
        bindings.Submit.return_value.issue_credentials.return_value = None
        monkeypatch.setitem(sys.modules, "htcondor2", bindings)
        issue_credentials({"executable": "x", "use_oauth_services": "scitokens"})
        bindings.Submit.assert_called_once_with({"use_oauth_services": "scitokens"})

    def test_not_requested_without_services(self, monkeypatch):
        bindings = MagicMock()
        monkeypatch.setitem(sys.modules, "htcondor2", bindings)
        issue_credentials({"executable": "x"})
        bindings.Submit.assert_not_called()

    def test_needing_authorisation_is_an_error(self, monkeypatch):
        bindings = MagicMock()
        bindings.Submit.return_value.issue_credentials.return_value = "https://x/y"
        monkeypatch.setitem(sys.modules, "htcondor2", bindings)
        with pytest.raises(RuntimeError, match="https://x/y"):
            issue_credentials({"use_oauth_services": "scitokens"})


class TestResurrect:
    def test_resubmits_then_gives_up(self, pipeline, mock_production, monkeypatch):
        os.makedirs(mock_production.rundir)
        submitted = []
        monkeypatch.setattr(pipeline, "submit_dag", lambda: submitted.append(1))
        before = copy.deepcopy(mock_production.meta)
        for _ in range(BayesLine.MAX_RESURRECTIONS):
            pipeline.resurrect()
        with pytest.raises(
            PipelineException, match=f"{BayesLine.MAX_RESURRECTIONS} attempts"
        ):
            pipeline.resurrect()
        assert len(submitted) == BayesLine.MAX_RESURRECTIONS
        assert mock_production.meta == before


class TestCompletion:
    def test_not_complete_without_outputs(self, pipeline, mock_production):
        os.makedirs(mock_production.rundir)
        assert not pipeline.detect_completion()

    def test_no_rundir(self, pipeline, mock_production):
        mock_production.rundir = None
        assert not pipeline.detect_completion()

    def test_needs_every_detector(self, pipeline, mock_production):
        write_outputs(os.path.join(mock_production.rundir, "H1"), "_H1_1126259462")
        assert not pipeline.detect_completion()
        write_outputs(os.path.join(mock_production.rundir, "L1"), "_L1_1126259462")
        assert pipeline.detect_completion()

    def test_untagged_output_names(self, pipeline, mock_production):
        for ifo in ("H1", "L1"):
            write_outputs(os.path.join(mock_production.rundir, ifo))
        assert pipeline.detect_completion()

    def test_psd_without_frequency_data_is_still_being_written(
        self, pipeline, mock_production
    ):
        for ifo in ("H1", "L1"):
            write_outputs(
                os.path.join(mock_production.rundir, ifo), frequency_data=False
            )
        assert not pipeline.detect_completion()

    def test_components_file_is_not_the_psd(self, pipeline, mock_production):
        d = os.path.join(mock_production.rundir, "H1")
        write_outputs(d, psd=False)
        np.savetxt(os.path.join(d, "BWpsd_components.dat"), np.ones((4, 4)))
        assert pipeline._original_psds() == {}

    def test_old_outputs_without_the_marker_are_not_complete(
        self, pipeline, mock_production
    ):
        for ifo in ("H1", "L1"):
            write_outputs(os.path.join(mock_production.rundir, ifo), marker=False)
        assert not pipeline.detect_completion()
        open(os.path.join(mock_production.rundir, "H1", ".complete"), "w").close()
        assert not pipeline.detect_completion()
        open(os.path.join(mock_production.rundir, "L1", ".complete"), "w").close()
        assert pipeline.detect_completion()

    def test_truncated_psd_is_not_complete(self, pipeline, mock_production):
        for ifo in ("H1", "L1"):
            write_outputs(os.path.join(mock_production.rundir, ifo))
        with open(os.path.join(mock_production.rundir, "L1", "BWpsd.dat"), "w") as f:
            f.write("0.0 1e-46\n8.0 nan\n")
        assert not pipeline.detect_completion()


class TestPSDs:
    def _finish(self, mock_production):
        for ifo in ("H1", "L1"):
            write_outputs(
                os.path.join(mock_production.rundir, ifo), f"_{ifo}_1126259462", rows=9
            )

    def test_finalise_commits_psds_to_the_repository(self, pipeline, mock_production):
        self._finish(mock_production)
        final = pipeline.finalise_psds()
        assert set(final) == {"H1", "L1"}
        calls = mock_production.event.repository.add_file.call_args_list
        assert sorted(c.args[1] for c in calls) == [
            "analyses/psds/2048/H1-psd.dat",
            "analyses/psds/2048/L1-psd.dat",
        ]
        np.testing.assert_allclose(np.loadtxt(final["H1"])[:, 1], 1e-46)

    @pytest.mark.parametrize("where", ["top", "quality"])
    def test_suppression(self, pipeline, mock_production, where):
        self._finish(mock_production)
        bands = {"H1": [{"lower": 100, "upper": 600}, {"lower": 1000, "upper": 1024}]}
        if where == "top":
            mock_production.meta["supress"] = bands
        else:
            mock_production.meta["quality"] = {"supress": bands}
        final = pipeline.finalise_psds()
        h1 = np.loadtxt(final["H1"])
        suppressed = ((h1[:, 0] >= 100) & (h1[:, 0] <= 600)) | (h1[:, 0] >= 1000)
        assert suppressed.any() and (~suppressed).any()
        assert np.all(h1[suppressed, 1] == 1.0)
        np.testing.assert_allclose(h1[~suppressed, 1], 1e-46)
        np.testing.assert_allclose(np.loadtxt(final["L1"])[:, 1], 1e-46)

    def test_a_single_band_need_not_be_a_list(self, pipeline, mock_production):
        self._finish(mock_production)
        mock_production.meta["supress"] = {"H1": {"lower": 0, "upper": 1024}}
        h1 = np.loadtxt(pipeline.finalise_psds()["H1"])
        assert np.all(h1[:, 1] == 1.0)

    def test_xml_psds(self, pipeline, mock_production, monkeypatch, tmp_path):
        self._finish(mock_production)
        converter = tmp_path / "convert_psd_ascii2xml"
        converter.write_text('#!/bin/bash\ntouch "${@: -1}-psd.xml.gz"\n')
        converter.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
        pipeline.convert_psds(pipeline.finalise_psds())
        assets = pipeline.collect_assets()
        assert sorted(assets["xml psds"]) == sorted(assets["psds"])
        assert assets["xml psds"]["H1"].endswith("asimov-psds/H1-psd.xml.gz")

        # A converter which fails is an error, and its old output goes.
        converter.write_text("#!/bin/bash\necho broken >&2; exit 1\n")
        with pytest.raises(PipelineException, match="broken"):
            pipeline.convert_psds(pipeline.collect_assets()["psds"])
        assert "xml psds" not in pipeline.collect_assets()

    def test_no_xml_converter(self, pipeline, mock_production, monkeypatch):
        self._finish(mock_production)
        monkeypatch.setattr("shutil.which", lambda name: None)
        pipeline.convert_psds(pipeline.finalise_psds())
        assert "xml psds" not in pipeline.collect_assets()

    def test_collect_assets_ignores_raw_output(self, pipeline, mock_production):
        self._finish(mock_production)
        assert pipeline.collect_assets() == {"psds": {}}
        pipeline.finalise_psds()
        psds = pipeline.collect_assets()["psds"]
        assert set(psds) == {"H1", "L1"}
        assert psds["H1"].endswith("asimov-psds/H1-psd.dat")

    def test_collect_assets_ignores_the_shared_repository_copy(
        self, pipeline, mock_production
    ):
        self._finish(mock_production)
        repo = os.path.join(
            mock_production.event.repository.directory, "analyses", "psds", "2048"
        )
        os.makedirs(repo)
        np.savetxt(os.path.join(repo, "H1-psd.dat"), np.ones((3, 2)))
        assert pipeline.collect_assets() == {"psds": {}}

    def test_integral_float_sample_rate_is_an_int_in_names(
        self, pipeline, mock_production
    ):
        self._finish(mock_production)
        mock_production.meta["likelihood"]["sample rate"] = 2048.0
        pipeline.finalise_psds()
        calls = mock_production.event.repository.add_file.call_args_list
        assert calls[0].args[1] == "analyses/psds/2048/H1-psd.dat"

    def test_store_assets_names_use_the_integer_rate(
        self, pipeline, mock_production, monkeypatch
    ):
        self._finish(mock_production)
        pipeline.finalise_psds()
        mock_production.meta["likelihood"]["sample rate"] = 2048.0
        names = []

        class FakeStore:
            def __init__(self, root):
                pass

            def add_file(self, event, production, file, new_name):
                names.append(new_name)

        monkeypatch.setattr("asimov_bayesline.bayesline.Store", FakeStore)
        pipeline.store_assets()
        assert sorted(names) == ["H1-2048-psd.dat", "L1-2048-psd.dat"]

    @pytest.mark.parametrize(
        "band",
        [
            {"lower": 10},
            {"upper": 10},
            {"lower": 20, "upper": 20},
            {"lower": 30, "upper": 20},
            {"lower": "a", "upper": 20},
        ],
    )
    def test_bad_suppression_bands_are_rejected(self, pipeline, mock_production, band):
        self._finish(mock_production)
        mock_production.meta["supress"] = {"H1": [band]}
        with pytest.raises(PipelineException):
            pipeline.finalise_psds()

    def test_finalise_fails_for_a_detector_without_a_psd(
        self, pipeline, mock_production
    ):
        write_outputs(os.path.join(mock_production.rundir, "H1"), "_H1_1126259462")
        with pytest.raises(PipelineException, match="L1 has no PSD"):
            pipeline.finalise_psds()

    def test_finalise_fails_if_a_commit_fails(self, pipeline, mock_production):
        self._finish(mock_production)
        mock_production.event.repository.add_file.side_effect = RuntimeError("git")
        with pytest.raises(PipelineException, match="could not be committed"):
            pipeline.finalise_psds()

    def test_collect_assets_before_anything_has_run(self, pipeline):
        assert pipeline.collect_assets() == {"psds": {}}

    def test_collect_logs(self, pipeline, mock_production):
        os.makedirs(mock_production.rundir)
        for name in ("bayesline_H1.out", "bayesline_H1.err", "x.txt"):
            with open(os.path.join(mock_production.rundir, name), "w") as f:
                f.write(name)
        assert pipeline.collect_logs() == {
            "bayesline_H1.err": "bayesline_H1.err",
            "bayesline_H1.out": "bayesline_H1.out",
        }

    def test_after_completion_marks_the_production_finished(
        self, pipeline, mock_production, monkeypatch
    ):
        self._finish(mock_production)
        stored = []
        monkeypatch.setattr(pipeline, "store_assets", lambda: stored.append(1))
        before = copy.deepcopy(mock_production.meta)
        pipeline.after_completion()
        assert stored == [1]
        assert mock_production.status == "finished"
        assert mock_production.meta == before

    def test_after_completion_is_stuck_on_a_repository_failure(
        self, pipeline, mock_production, monkeypatch
    ):
        self._finish(mock_production)
        mock_production.event.repository.add_file.side_effect = RuntimeError("git")
        stored = []
        monkeypatch.setattr(pipeline, "store_assets", lambda: stored.append(1))
        mock_production.status = "finished"
        pipeline.after_completion()
        assert mock_production.status == "stuck"
        assert stored == []

    def test_after_completion_is_stuck_on_a_missing_detector(
        self, pipeline, mock_production, monkeypatch
    ):
        write_outputs(os.path.join(mock_production.rundir, "H1"), "_H1_1126259462")
        monkeypatch.setattr(pipeline, "store_assets", lambda: None)
        mock_production.status = "finished"
        pipeline.after_completion()
        assert mock_production.status == "stuck"

    def test_after_completion_survives_a_store_failure(
        self, pipeline, mock_production, monkeypatch
    ):
        self._finish(mock_production)

        def fail():
            raise RuntimeError("store")

        monkeypatch.setattr(pipeline, "store_assets", fail)
        pipeline.after_completion()
        assert mock_production.status == "finished"
