"""BayesLine pipeline specification for Asimov.

`BayesLine <https://pypi.org/project/bayesline/>`_ estimates the power
spectral density of gravitational-wave strain data.  It is the PSD-estimation
stage of BayesWave, packaged on its own, so this plugin only ever produces
PSDs: one ``bayesline`` job per interferometer, which are then handed on to
later analyses in the same way BayesWave's were.
"""

import configparser
import glob
import os
import re
import shutil
from shutil import copyfile

import numpy as np
from asimov import config
from asimov.git import AsimovFileNotFound
from asimov.pipeline import Pipeline, PipelineException
from asimov.storage import Store
from asimov.utils import set_directory

#: GPS times (in seconds) above this are treated as absolute rather than as an
#: offset from the trigger time.
_ABSOLUTE_GPS = 1e8

#: Output files which are *not* the final PSD, but which share its prefix.
_PSD_NAME = re.compile(r"^BWpsd(_[A-Za-z0-9]+_\d+)?\.dat$")
_FREQUENCY_DATA_NAME = re.compile(r"^frequency_data(_[A-Za-z0-9]+_\d+)?\.dat$")


class BayesLine(Pipeline):
    """
    The BayesLine pipeline.

    A production for this pipeline runs ``bayesline`` once for each of its
    interferometers and publishes the resulting PSD for each as
    ``<category>/psds/<sample rate>/<ifo>-psd.dat`` in the event repository,
    which is where other analyses look for it.

    Examples
    --------
    .. code-block:: yaml

        kind: analysis
        name: generate-psd
        pipeline: bayesline
        status: ready
        sampler:
          chains: 8
        data:
          source: cluster
          channels:
            H1: H1:GDS-CALIB_STRAIN_CLEAN_AR
    """

    name = "BayesLine"

    available_outputs = ["psd"]
    required_inputs = []

    def __init__(self, production, category=None):
        super(BayesLine, self).__init__(production, category)
        self.logger.info("Using the BayesLine pipeline plugin")
        if not production.pipeline.lower() == "bayesline":
            raise PipelineException("Pipeline mismatch")

        try:
            self.category = config.get("general", "calibration_directory")
        except (configparser.NoOptionError, configparser.NoSectionError):
            self.category = "analyses"
            self.logger.info("Assuming analyses directory.")

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def config_template(self):
        """
        The path to the bundled Liquid ini template for this pipeline.

        asimov's ``manage build`` step renders this to produce the
        production's ini, which is committed to the event repository and read
        back by :meth:`build_dag`.
        """
        from importlib.resources import files

        return str(files("asimov_bayesline").joinpath("configs/bayesline.ini"))

    @property
    def segment_length(self):
        """The length of the analysed segment, in seconds."""
        meta = self.production.meta
        likelihood = meta.get("likelihood", {}) or {}
        data = meta.get("data", {}) or {}
        for source in (likelihood, data):
            if "segment length" in source:
                return source["segment length"]
        raise PipelineException(
            "No segment length: set likelihood.segment length (or data.segment length).",
            production=self.production.name,
        )

    @property
    def post_trigger(self):
        """
        The time (in seconds) between the trigger and the end of the segment.

        This is worked out from ``likelihood.segment start``, which is
        either an absolute GPS time or an offset from the trigger time, in
        the same way as for BayesWave.  ``None`` if no segment start is
        given, in which case ``bayesline`` uses its own default.
        """
        likelihood = self.production.meta.get("likelihood", {}) or {}
        start = likelihood.get("segment start")
        if start is None:
            return None
        trigger = float(self.production.meta["event time"])
        start = float(start)
        if abs(start) < _ABSOLUTE_GPS:
            start = trigger + start
        post = start + float(self.segment_length) - trigger
        if post <= 0 or post > float(self.segment_length):
            raise PipelineException(
                f"The trigger time {trigger} is not inside the segment "
                f"[{start}, {start + float(self.segment_length)}].",
                production=self.production.name,
            )
        return post

    @property
    def flows(self):
        """The low-frequency cutoff for each interferometer."""
        likelihood = self.production.meta.get("likelihood", {}) or {}
        quality = self.production.meta.get("quality", {}) or {}
        minimum = likelihood.get("minimum frequency", quality.get("minimum frequency"))
        ifos = self.production.meta["interferometers"]
        if isinstance(minimum, dict):
            return {ifo: minimum.get(ifo, 20) for ifo in ifos}
        return {ifo: (minimum if minimum is not None else 20) for ifo in ifos}

    def _ini_path(self):
        return self.production.get_configuration().ini_loc

    def _read_ini(self):
        # Not asimov's RunConfiguration.ini: that interpolates `%`, which
        # can legitimately appear in pass-through option values.
        path = self._ini_path()
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str
        if not parser.read(path):
            raise PipelineException(
                f"Could not read the BayesLine configuration {path}.",
                production=self.production.name,
            )
        return parser

    # ------------------------------------------------------------------
    # Building and submitting
    # ------------------------------------------------------------------

    def _ifos(self):
        return list(self.production.meta["interferometers"])

    def _ifo_rundir(self, ifo):
        return os.path.join(self.production.rundir, ifo)

    def _executable(self):
        default = os.path.join(
            config.get("pipelines", "environment"), "bin", "bayesline"
        )
        requested = self.production.meta.get("executable", default)
        executable = shutil.which(requested) or shutil.which("bayesline")
        if executable is None:
            raise PipelineException(
                "Cannot find the bayesline executable",
                production=self.production.name,
            )
        return executable

    def ifo_arguments(self, ifo, ini):
        """
        The ``bayesline`` command line (without the executable) for one
        interferometer.

        Parameters
        ----------
        ifo : str
            The interferometer.
        ini : configparser.ConfigParser
            The production's rendered configuration.

        Returns
        -------
        list of str
        """
        inp = ini["input"]
        seglen = float(inp["seglen"])
        srate = float(inp["srate"])

        strain = (
            ini["strain-files"].get(ifo) if ini.has_section("strain-files") else None
        )
        channel = ini["channels"].get(ifo) if ini.has_section("channels") else None

        args = []
        if strain:
            # The file's midpoint is the trigger, so it must extend beyond
            # the analysed segment on both sides.
            args += ["--file", strain, "--duration", f"{seglen:g}"]
        else:
            args += [
                f"{float(inp['trigger-time']):.6f}".rstrip("0").rstrip("."),
                f"{seglen:g}",
                "--source",
                inp.get("source", "cluster"),
                "--ifo",
                ifo,
            ]
            if channel:
                args += ["--channel", channel]
        if inp.get("post-trigger"):
            args += ["--post-trigger", inp["post-trigger"]]

        args += ["--nyquist", f"{srate / 2:g}"]
        args += ["--fmin", ini["flow"][ifo]] if ini.has_option("flow", ifo) else []
        if inp.get("rolloff"):
            args += ["--tukey-roll", inp["rolloff"]]

        if ini.has_section("bayesline_options"):
            for key, value in ini["bayesline_options"].items():
                flag = f"--{key}"
                # A bare key (`psd-range =`) is a switch.
                args += [flag] if value == "" else [flag, value]
        return args

    @staticmethod
    def _quote_condor(args):
        """Quote an argument list for an HTCondor ``arguments`` line."""

        def one(arg):
            arg = str(arg).replace('"', '""').replace("'", "''")
            return f"'{arg}'" if re.search(r"\s", arg) else arg

        return '"' + " ".join(one(a) for a in args) + '"'

    def build_dag(self, user=None, dryrun=False):
        """
        Write a submit file for each interferometer, and a DAG to run them.

        Parameters
        ----------
        user : str, optional
            Accepted for compatibility; the accounting user is already in the
            rendered ini.
        dryrun : bool, optional
            If True, print the commands rather than writing any files.

        Raises
        ------
        PipelineException
            If a job cannot be described.
        """
        if self.production.event.repository:
            try:
                self.production.get_timefile()
            except AsimovFileNotFound:
                if "event time" not in self.production.meta:
                    raise PipelineException("Cannot find the event time.")
        elif "event time" not in self.production.meta:
            raise PipelineException("Cannot find the event time.")

        if not self.production.rundir:
            self.production.rundir = os.path.join(
                config.get("general", "rundir_default"),
                self.production.event.name,
                self.production.name,
            )

        ini = self._read_ini()
        executable = self._executable()
        condor = ini["condor"] if ini.has_section("condor") else {}

        jobs = {}
        for ifo in self._ifos():
            jobs[ifo] = self.ifo_arguments(ifo, ini)

        if dryrun:
            for ifo, args in jobs.items():
                print(" ".join([executable] + args))
            return

        rundir = self.production.rundir
        os.makedirs(rundir, exist_ok=True)
        dag_lines = []
        for ifo, args in jobs.items():
            os.makedirs(self._ifo_rundir(ifo), exist_ok=True)
            name = f"bayesline_{ifo}"
            sub = [
                f"universe = {condor.get('universe', 'vanilla')}",
                f"executable = {executable}",
                f"arguments = {self._quote_condor(args)}",
                f"initialdir = {self._ifo_rundir(ifo)}",
                f"output = {os.path.join(rundir, name)}.out",
                f"error = {os.path.join(rundir, name)}.err",
                f"log = {os.path.join(rundir, name)}.log",
                f"request_cpus = {condor.get('request-cpus', 1)}",
                f"request_memory = {condor.get('request-memory', '4096 MB')}",
                f"request_disk = {condor.get('request-disk', '1024 MB')}",
            ]
            if condor.get("accounting-group"):
                sub.append(f"accounting_group = {condor['accounting-group']}")
            if condor.get("accounting-group-user"):
                sub.append(f"accounting_group_user = {condor['accounting-group-user']}")
            sub += ["getenv = True", "queue 1", ""]
            with open(os.path.join(rundir, f"{name}.sub"), "w") as f:
                f.write("\n".join(sub))
            dag_lines.append(f"JOB {name} {name}.sub")

        with open(os.path.join(rundir, self._dag_filename), "w") as f:
            f.write("\n".join(dag_lines) + "\n")
        self.logger.info(f"Built the BayesLine DAG in {rundir}")

    @property
    def _dag_filename(self):
        return "bayesline.dag"

    def submit_dag(self, dryrun=False):
        """
        Submit the jobs to the scheduler.

        Parameters
        ----------
        dryrun : bool
            If True nothing is submitted.

        Returns
        -------
        int
            The cluster ID assigned to the running DAG.
        """
        batch_name = f"bayesline/{self.production.event.name}/{self.production.name}"
        if dryrun:
            print(
                f"Would submit DAG: {self._dag_filename} with batch name: {batch_name}"
            )
            return None

        with set_directory(self.production.rundir):
            # A DAG which has been submitted before (a resurrection) needs
            # forcing: DAGMan then resumes from its rescue file.
            force = os.path.exists(f"{self._dag_filename}.condor.sub")
            try:
                cluster_id = self.scheduler.submit_dag(
                    dag_file=self._dag_filename, batch_name=batch_name, force=force
                )
            except FileNotFoundError as e:
                raise PipelineException(
                    f"Failed to submit DAG file: {self._dag_filename}"
                ) from e
            except RuntimeError as e:
                raise PipelineException(
                    f"The DAG file could not be submitted: {e}"
                ) from e

        self.production.status = "running"
        self.production.job_id = int(cluster_id)
        self.logger.info(f"Successfully submitted to cluster {self.production.job_id}")
        return int(cluster_id)

    def resurrect(self):
        """Resubmit the DAG from its rescue file, at most five times."""
        count = len(glob.glob(os.path.join(self.production.rundir, "*.dag.rescue*")))
        if 0 < count < 5:
            self.submit_dag()
            self.logger.info(f"BayesLine job was resurrected for the {count} time.")
        else:
            self.logger.error(
                "BayesLine resurrection not completed as there have already "
                "been 5 attempts, or there is nothing to resume from."
            )

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------

    @staticmethod
    def _find_output(directory, pattern):
        """The file in ``directory`` whose name matches ``pattern``, if any."""
        if not os.path.isdir(directory):
            return None
        for name in sorted(os.listdir(directory)):
            if pattern.match(name):
                return os.path.join(directory, name)
        return None

    @staticmethod
    def _valid_psd(path):
        """Whether ``path`` is a complete, finite two-column PSD."""
        try:
            data = np.loadtxt(path)
        except (OSError, ValueError):
            return False
        return (
            data.ndim == 2
            and data.shape[1] == 2
            and data.shape[0] > 1
            and bool(np.all(np.isfinite(data)))
        )

    def _original_psds(self):
        """
        The PSDs exactly as ``bayesline`` wrote them.

        A PSD only counts once ``frequency_data.dat`` is there too:
        ``bayesline`` writes it after the PSD, so this cannot return a
        PSD which is still being written.
        """
        psds = {}
        for ifo in self._ifos():
            directory = self._ifo_rundir(ifo)
            psd = self._find_output(directory, _PSD_NAME)
            done = self._find_output(directory, _FREQUENCY_DATA_NAME)
            if psd and done and self._valid_psd(psd):
                psds[ifo] = psd
        return psds

    def detect_completion(self):
        """
        Detect whether ``bayesline`` has finished for every interferometer.

        Returns
        -------
        bool
        """
        if not self.production.rundir:
            return False
        psds = self._original_psds()
        if len(psds) == len(self._ifos()):
            return True
        self.logger.info("BayesLine job completion was not detected.")
        return False

    def _final_psd_directory(self):
        return os.path.join(self.production.rundir, "asimov-psds")

    def _repository_psd(self, ifo):
        repository = getattr(self.production.event, "repository", None)
        directory = getattr(repository, "directory", None) if repository else None
        if not directory:
            return None
        return os.path.join(
            directory,
            self.production.category,
            "psds",
            f"{self.production.meta['likelihood']['sample rate']}",
            f"{ifo}-psd.dat",
        )

    def _suppression_spec(self):
        quality = self.production.meta.get("quality", {}) or {}
        return quality.get("supress", quality.get("suppress", {})) or {}

    @staticmethod
    def _suppression_ranges(spec):
        if isinstance(spec, dict):
            return [spec]
        return list(spec or [])

    def supress_psd(self, ifo, ranges, psd_file, output_file):
        """
        Suppress frequency bands of a PSD by setting it to 1 inside them.

        Parameters
        ----------
        ifo : str
            The interferometer.
        ranges : dict or list of dict
            ``{"lower": f_min, "upper": f_max}`` in Hz, or a list of them.
        psd_file : str
            The two-column PSD to suppress.
        output_file : str
            Where to write the suppressed PSD.

        Returns
        -------
        str
            ``output_file``.
        """
        data = np.genfromtxt(psd_file)
        freq = data[:, 0]
        psd = data[:, 1].copy()
        for band in self._suppression_ranges(ranges):
            fmin, fmax = float(band["lower"]), float(band["upper"])
            psd[(freq >= fmin) & (freq <= fmax)] = 1.0
            self.logger.info(f"{ifo} PSD suppressed between {fmin} Hz and {fmax} Hz")
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        np.savetxt(output_file, np.column_stack([freq, psd]), fmt="%.17e")
        return output_file

    def finalise_psds(self):
        """
        Produce the PSDs later analyses should use.

        For each interferometer this is the ``bayesline`` PSD with any
        configured suppression applied.  It is written to
        ``<rundir>/asimov-psds/`` and committed to the event repository, so
        that :meth:`collect_assets` -- and so ``needs:`` dependents -- get the
        suppressed PSD, not the raw one.

        Returns
        -------
        dict
            The final PSD for each interferometer.
        """
        spec = self._suppression_spec()
        final = {}
        for ifo, original in self._original_psds().items():
            target = os.path.join(self._final_psd_directory(), f"{ifo}-psd.dat")
            if ifo in spec:
                self.supress_psd(ifo, spec[ifo], original, target)
            else:
                os.makedirs(self._final_psd_directory(), exist_ok=True)
                copyfile(original, target)
            final[ifo] = target
            destination = os.path.join(
                self.production.category,
                "psds",
                str(self.production.meta["likelihood"]["sample rate"]),
                f"{ifo}-psd.dat",
            )
            try:
                self.production.event.repository.add_file(
                    target,
                    destination,
                    commit_message=(
                        f"Added the {'suppressed ' if ifo in spec else ''}PSD for {ifo}."
                    ),
                )
            except Exception as e:
                self.logger.error(
                    f"The PSD for {ifo} could not be committed to the repository"
                )
                self.logger.exception(e)
        return final

    def collect_assets(self):
        """
        The assets of this job.

        Returns
        -------
        dict
            ``{"psds": {ifo: path}}``.  For each interferometer this is the
            final PSD committed to the event repository, else the final copy
            in the run directory, else -- only before :meth:`finalise_psds`
            has run -- ``bayesline``'s own output.
        """
        originals = self._original_psds() if self.production.rundir else {}
        psds = {}
        for ifo in self._ifos():
            candidates = [
                self._repository_psd(ifo),
                (
                    os.path.join(self._final_psd_directory(), f"{ifo}-psd.dat")
                    if self.production.rundir
                    else None
                ),
                originals.get(ifo),
            ]
            for candidate in candidates:
                if candidate and os.path.exists(candidate):
                    psds[ifo] = os.path.abspath(candidate)
                    break
        return {"psds": psds}

    def store_assets(self):
        """Add the PSDs to the Asimov store, for use by other productions."""
        sample_rate = self.production.meta["likelihood"]["sample rate"]
        for ifo, asset in self.collect_assets()["psds"].items():
            try:
                store = Store(root=config.get("storage", "directory"))
                store.add_file(
                    self.production.event.name,
                    self.production.name,
                    file=asset,
                    new_name=f"{ifo}-{sample_rate}-psd.dat",
                )
            except Exception as e:
                self.logger.error(
                    f"There was a problem committing the PSD for {ifo} to the store."
                )
                self.logger.exception(e)

    def after_completion(self):
        """
        Post-process a finished run: suppress and commit the PSDs, store them,
        and record them in the production's metadata.
        """
        try:
            self.finalise_psds()
        except Exception as e:
            self.logger.error("Failed to finalise (suppress and commit) the PSDs")
            self.logger.exception(e)

        try:
            self.store_assets()
        except Exception as e:
            self.logger.error("Failed to store the PSDs")
            self.logger.exception(e)

        self.production.meta.update(self.collect_assets())
        self.production.status = "uploaded"
