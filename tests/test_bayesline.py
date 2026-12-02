"""Tests for the BayesLine pipeline."""

import configparser
import os

import numpy as np
import pytest
from asimov.pipeline import PipelineException
from liquid import Liquid

from asimov_bayesline import BayesLine
from tests.conftest import write_outputs


def render(pipeline, production, mock_config):
    """Render the real bundled ini template, as `asimov manage build` does."""
    return Liquid(pipeline.config_template).render(
        production=production,
        analysis=production,
        pipeline=pipeline,
        config=mock_config,
    )


def parse(text):
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read_string(text)
    return parser


@pytest.fixture
def ini(pipeline, mock_production):
    """The rendered ini, with a real `config['condor']['user']`."""
    cfg = {"condor": {"user": "test.user"}}
    return parse(
        Liquid(pipeline.config_template).render(
            production=mock_production,
            analysis=mock_production,
            pipeline=pipeline,
            config=cfg,
        )
    )


class TestPlugin:
    def test_wrong_pipeline_is_rejected(self, mock_production, mock_config):
        mock_production.pipeline = "bayeswave"
        with pytest.raises(PipelineException):
            BayesLine(mock_production)

    def test_entry_point_is_registered(self):
        from importlib.metadata import entry_points

        names = {e.name: e.value for e in entry_points(group="asimov.pipelines")}
        assert names["bayesline"] == "asimov_bayesline:BayesLine"

    def test_declares_psd_output(self, pipeline):
        assert "psd" in pipeline.available_outputs

    def test_template_exists(self, pipeline):
        assert os.path.exists(pipeline.config_template)


class TestSegment:
    def test_post_trigger_from_absolute_start(self, pipeline):
        # start 1126259458.4, 8 s long, trigger at ...462.4 => 4 s remain.
        assert pipeline.post_trigger == pytest.approx(4.0)

    def test_post_trigger_from_relative_start(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["segment start"] = -6
        assert pipeline.post_trigger == pytest.approx(2.0)

    def test_post_trigger_unset(self, pipeline, mock_production):
        del mock_production.meta["likelihood"]["segment start"]
        assert pipeline.post_trigger is None

    def test_trigger_outside_segment(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["segment start"] = 1126259400
        with pytest.raises(PipelineException):
            pipeline.post_trigger

    def test_missing_segment_length(self, pipeline, mock_production):
        del mock_production.meta["likelihood"]["segment length"]
        with pytest.raises(PipelineException):
            pipeline.segment_length

    def test_flows_per_detector(self, pipeline):
        assert pipeline.flows == {"H1": 20, "L1": 25}

    def test_flows_scalar_and_default(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["minimum frequency"] = 30
        assert pipeline.flows == {"H1": 30, "L1": 30}
        del mock_production.meta["likelihood"]["minimum frequency"]
        assert pipeline.flows == {"H1": 20, "L1": 20}


class TestConfigAndArguments:
    def test_template_renders_options(self, ini):
        assert ini["input"]["seglen"] == "8"
        assert ini["input"]["srate"] == "2048"
        assert float(ini["input"]["post-trigger"]) == pytest.approx(4.0)
        assert ini["flow"]["L1"] == "25"
        assert ini["channels"]["H1"] == "H1:GDS-CALIB_STRAIN_CLEAN_AR"
        assert ini["bayesline_options"]["chains"] == "4"
        assert ini["condor"]["accounting-group"] == "ligo.dev.o4.cbc.pe.bayeswave"

    def test_cluster_arguments(self, pipeline, ini):
        args = pipeline.ifo_arguments("L1", ini)
        assert args[:2] == ["1126259462.4", "8"]
        assert args[args.index("--source") + 1] == "cluster"
        assert args[args.index("--ifo") + 1] == "L1"
        assert args[args.index("--channel") + 1] == "L1:GDS-CALIB_STRAIN_CLEAN_AR"
        assert float(args[args.index("--post-trigger") + 1]) == 4.0
        assert args[args.index("--nyquist") + 1] == "1024"
        assert args[args.index("--fmin") + 1] == "25"
        assert args[args.index("--chains") + 1] == "4"

    def test_strain_file_arguments(self, pipeline, mock_production):
        mock_production.meta["data"]["strain files"] = {"H1": "/data/H1.txt"}
        cfg = {"condor": {"user": "u"}}
        ini = parse(
            Liquid(pipeline.config_template).render(
                production=mock_production, pipeline=pipeline, config=cfg
            )
        )
        args = pipeline.ifo_arguments("H1", ini)
        assert args[:4] == ["--file", "/data/H1.txt", "--duration", "8"]
        assert "--source" not in args
        assert float(args[args.index("--post-trigger") + 1]) == 4.0
        # L1 has no file, so still fetches.
        assert pipeline.ifo_arguments("L1", ini)[0] == "1126259462.4"

    def test_passthrough_kwargs_and_switches(self, pipeline, mock_production):
        mock_production.meta["sampler"]["kwargs"] = {"psd-range": "", "linecut": 0.5}
        cfg = {"condor": {"user": "u"}}
        ini = parse(
            Liquid(pipeline.config_template).render(
                production=mock_production, pipeline=pipeline, config=cfg
            )
        )
        args = pipeline.ifo_arguments("H1", ini)
        assert "--psd-range" in args
        assert args[args.index("--psd-range") + 1].startswith("--")
        assert args[args.index("--linecut") + 1] == "0.5"

    def test_rolloff_and_open_data(self, pipeline, mock_production):
        mock_production.meta["likelihood"]["roll off time"] = 0.4
        mock_production.meta["data"]["source"] = "open"
        cfg = {"condor": {"user": "u"}}
        ini = parse(
            Liquid(pipeline.config_template).render(
                production=mock_production, pipeline=pipeline, config=cfg
            )
        )
        args = pipeline.ifo_arguments("H1", ini)
        assert args[args.index("--tukey-roll") + 1] == "0.4"
        assert args[args.index("--source") + 1] == "open"

    def test_quote_condor(self):
        assert BayesLine._quote_condor(["a", "b c", "d'e"]) == "\"a 'b c' d''e\""


class TestBuildDag:
    def _setup(self, pipeline, mock_production, ini, monkeypatch, tmp_path):
        exe = tmp_path / "bayesline"
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)
        monkeypatch.setattr(pipeline, "_executable", lambda: str(exe))
        mock_production.get_configuration.return_value.ini_loc = str(tmp_path / "p.ini")
        with open(tmp_path / "p.ini", "w") as f:
            ini.write(f)

    def test_writes_a_job_per_detector(
        self, pipeline, mock_production, ini, monkeypatch, tmp_path
    ):
        self._setup(pipeline, mock_production, ini, monkeypatch, tmp_path)
        pipeline.build_dag()
        rundir = mock_production.rundir
        dag = open(os.path.join(rundir, "bayesline.dag")).read()
        assert "JOB bayesline_H1 bayesline_H1.sub" in dag
        assert "JOB bayesline_L1 bayesline_L1.sub" in dag
        sub = open(os.path.join(rundir, "bayesline_L1.sub")).read()
        assert f"initialdir = {rundir}/L1" in sub
        assert "--channel L1:GDS-CALIB_STRAIN_CLEAN_AR" in sub
        assert "accounting_group = ligo.dev.o4.cbc.pe.bayeswave" in sub
        assert "accounting_group_user = test.user" in sub
        assert "request_memory = 4096 MB" in sub
        assert os.path.isdir(os.path.join(rundir, "H1"))

    def test_dryrun_writes_nothing(
        self, pipeline, mock_production, ini, monkeypatch, tmp_path, capsys
    ):
        self._setup(pipeline, mock_production, ini, monkeypatch, tmp_path)
        pipeline.build_dag(dryrun=True)
        assert not os.path.exists(mock_production.rundir)
        assert "--ifo H1" in capsys.readouterr().out

    def test_missing_executable(self, pipeline, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda *_: None)
        with pytest.raises(PipelineException):
            pipeline._executable()


class TestSubmit:
    def test_submits_dag_and_records_job(self, pipeline, mock_production, monkeypatch):
        os.makedirs(mock_production.rundir)
        calls = {}

        class Scheduler:
            def submit_dag(self, dag_file, batch_name=None, force=False):
                calls.update(dag=dag_file, batch=batch_name, force=force)
                return 42

        monkeypatch.setattr(pipeline, "_scheduler", Scheduler())
        assert pipeline.submit_dag() == 42
        assert mock_production.job_id == 42
        assert mock_production.status == "running"
        assert calls == {
            "dag": "bayesline.dag",
            "batch": "bayesline/GW150914/generate-psd",
            "force": False,
        }

    def test_resubmission_is_forced(self, pipeline, mock_production, monkeypatch):
        os.makedirs(mock_production.rundir)
        open(
            os.path.join(mock_production.rundir, "bayesline.dag.condor.sub"), "w"
        ).close()
        calls = {}

        class Scheduler:
            def submit_dag(self, dag_file, batch_name=None, force=False):
                calls["force"] = force
                return 7

        monkeypatch.setattr(pipeline, "_scheduler", Scheduler())
        pipeline.submit_dag()
        assert calls["force"] is True

    def test_scheduler_failure(self, pipeline, mock_production, monkeypatch):
        os.makedirs(mock_production.rundir)

        class Scheduler:
            def submit_dag(self, **_):
                raise RuntimeError("no schedd")

        monkeypatch.setattr(pipeline, "_scheduler", Scheduler())
        with pytest.raises(PipelineException):
            pipeline.submit_dag()

    def test_resurrect_needs_a_rescue_file(
        self, pipeline, mock_production, monkeypatch
    ):
        os.makedirs(mock_production.rundir)
        submitted = []
        monkeypatch.setattr(pipeline, "submit_dag", lambda: submitted.append(1))
        pipeline.resurrect()
        assert submitted == []
        open(
            os.path.join(mock_production.rundir, "bayesline.dag.rescue001"), "w"
        ).close()
        pipeline.resurrect()
        assert submitted == [1]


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
        destinations = sorted(c.args[1] for c in calls)
        assert destinations == [
            "analyses/psds/2048/H1-psd.dat",
            "analyses/psds/2048/L1-psd.dat",
        ]
        np.testing.assert_allclose(np.loadtxt(final["H1"])[:, 1], 1e-46)

    def test_suppression(self, pipeline, mock_production):
        self._finish(mock_production)
        mock_production.meta["quality"] = {
            "supress": {
                "H1": [{"lower": 100, "upper": 600}, {"lower": 1000, "upper": 1024}]
            }
        }
        final = pipeline.finalise_psds()
        h1 = np.loadtxt(final["H1"])
        suppressed = ((h1[:, 0] >= 100) & (h1[:, 0] <= 600)) | (h1[:, 0] >= 1000)
        assert suppressed.any() and (~suppressed).any()
        assert np.all(h1[suppressed, 1] == 1.0)
        np.testing.assert_allclose(h1[~suppressed, 1], 1e-46)
        # L1 was not suppressed.
        np.testing.assert_allclose(np.loadtxt(final["L1"])[:, 1], 1e-46)

    def test_collect_assets_prefers_the_final_psd(self, pipeline, mock_production):
        self._finish(mock_production)
        raw = pipeline.collect_assets()["psds"]["H1"]
        assert raw.endswith("BWpsd_H1_1126259462.dat")
        pipeline.finalise_psds()
        final = pipeline.collect_assets()["psds"]["H1"]
        assert final.endswith("asimov-psds/H1-psd.dat")

    def test_collect_assets_prefers_the_repository(self, pipeline, mock_production):
        self._finish(mock_production)
        repo = os.path.join(
            mock_production.event.repository.directory, "analyses", "psds", "2048"
        )
        os.makedirs(repo)
        np.savetxt(os.path.join(repo, "H1-psd.dat"), np.ones((3, 2)))
        assert pipeline.collect_assets()["psds"]["H1"] == os.path.join(
            repo, "H1-psd.dat"
        )

    def test_after_completion(self, pipeline, mock_production, monkeypatch):
        self._finish(mock_production)
        stored = []
        monkeypatch.setattr(pipeline, "store_assets", lambda: stored.append(1))
        pipeline.after_completion()
        assert stored == [1]
        assert mock_production.status == "uploaded"
        assert set(mock_production.meta["psds"]) == {"H1", "L1"}

    def test_after_completion_survives_a_repository_failure(
        self, pipeline, mock_production, monkeypatch
    ):
        self._finish(mock_production)
        mock_production.event.repository.add_file.side_effect = RuntimeError("git")
        monkeypatch.setattr(pipeline, "store_assets", lambda: None)
        pipeline.after_completion()
        assert mock_production.status == "uploaded"
