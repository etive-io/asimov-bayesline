"""BayesLine pipeline specification for Asimov.

`BayesLine <https://pypi.org/project/bayesline/>`_ estimates the power
spectral density of gravitational-wave strain data.  It is the PSD-estimation
stage of BayesWave, packaged on its own, so this plugin only ever produces
PSDs.

``bayesline`` handles one interferometer per invocation, and the
interferometers are independent of each other, so there is no DAG: a single
job runs one ``bayesline`` per interferometer, side by side, and the job
succeeds when they all do.  The PSDs are then handed on to later analyses in
the same way BayesWave's are, through the event repository and
``collect_assets()``.
"""

import configparser
import glob
import importlib.resources
import os
import re
import shlex
import shutil
import stat
from shutil import copyfile

import numpy as np
from asimov import config
from asimov.pipeline import Pipeline, PipelineException
from asimov.scheduler_utils import create_job_from_dict
from asimov.storage import Store
from asimov.utils import set_directory

#: GPS times (in seconds) below this are offsets from the trigger time.
_ABSOLUTE_GPS = 1e8

#: ``bayesline`` writes ``BWpsd.dat``, or ``BWpsd_<DET>_<GPS>.dat`` for data
#: it fetched itself.  ``BWpsd_components.dat`` and the like are not the PSD.
_PSD_NAME = re.compile(r"^BWpsd(_[A-Za-z0-9]+_\d+)?\.dat$")
_FREQUENCY_DATA_NAME = re.compile(r"^frequency_data(_[A-Za-z0-9]+_\d+)?\.dat$")


class BayesLine(Pipeline):
    """
    The BayesLine pipeline.

    Runs ``bayesline`` for each interferometer and publishes the resulting
    PSDs as ``<category>/psds/<sample rate>/<ifo>-psd.dat`` in the event
    repository, which is where other analyses look for them.
    """

    name = "BayesLine"
    STATUS = {"wait", "stuck", "stopped", "running", "finished"}

    available_outputs = ["psd"]
    required_inputs = []

    #: How many times ``resurrect`` resubmits before giving up.
    MAX_RESURRECTIONS = 5

    #: Ledger keys which have no safe default.  ``segment length`` is also
    #: required, from either ``likelihood`` or ``data`` (see
    #: :attr:`segment_length`).
    REQUIRED_META = (
        ("event time",),
        ("interferometers",),
        ("likelihood", "sample rate"),
        ("likelihood", "minimum frequency"),
        ("likelihood", "segment start"),
    )

    def __init__(self, production, category=None):
        super().__init__(production, category)
        if not production.pipeline.lower() == "bayesline":
            raise PipelineException("Pipeline mismatch")

    # ------------------------------------------------------------------
    # Reading the ledger
    # ------------------------------------------------------------------

    def _meta(self, *path, default=None):
        """A value from the ledger, or ``default`` if any step is absent."""
        value = self.production.meta
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        return default if value is None else value

    @property
    def _ifos(self):
        return list(self.production.meta["interferometers"])

    @property
    def segment_length(self):
        """The length of the analysed segment, in seconds."""
        for path in (("likelihood", "segment length"), ("data", "segment length")):
            value = self._meta(*path)
            if value is not None:
                return float(value)
        raise PipelineException(
            "The ledger does not set `likelihood: segment length`.",
            production=self.production.name,
        )

    @property
    def post_trigger(self):
        """
        The time (in seconds) between the trigger and the end of the segment.

        Worked out from ``likelihood: segment start``, which is either an
        absolute GPS time or an offset from the trigger, as for BayesWave.
        """
        trigger = float(self.production.meta["event time"])
        start = float(self.production.meta["likelihood"]["segment start"])
        if abs(start) < _ABSOLUTE_GPS:
            start = trigger + start
        length = self.segment_length
        post = start + length - trigger
        if post <= 0 or post > length:
            raise PipelineException(
                f"The trigger time {trigger} is not inside the segment "
                f"[{start}, {start + length}].",
                production=self.production.name,
            )
        return post

    def minimum_frequency(self, ifo):
        """
        The low-frequency cutoff for one interferometer, in Hz.

        ``likelihood: minimum frequency`` is given per detector, and
        ``bayesline`` is run separately for each, so each uses its own.

        Raises
        ------
        PipelineException
            If the ledger gives no value for ``ifo``.
        """
        frequencies = self.production.meta["likelihood"]["minimum frequency"]
        if isinstance(frequencies, dict):
            if ifo not in frequencies:
                raise PipelineException(
                    f"`likelihood: minimum frequency` has no value for {ifo}.",
                    production=self.production.name,
                )
            return frequencies[ifo]
        return frequencies

    def _sampler_setting(self, key):
        """
        A sampler setting: ``sampler: <key>``, else -- as BayesWave's
        ledgers have it -- ``likelihood: <key>``.
        """
        value = self._meta("sampler", key)
        if value is None:
            value = self._meta("likelihood", key)
        return value

    def suppression(self):
        """
        The bands to suppress for each interferometer.

        ``supress: <ifo>:`` is the standard place; ``quality: supress:`` is
        still accepted, as that is where BayesWave's ledgers have it.
        """
        top = self._meta("supress")
        if top:
            return top
        quality = self._meta("quality", default={})
        return quality.get("supress", quality.get("suppress", {})) or {}

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def before_config(self, dryrun=False):
        """
        Check the ledger supplies everything the config template needs.

        Called immediately before ``production.make_config()``.  Nothing is
        written to the ledger.

        Raises
        ------
        PipelineException
            If a required ledger value is missing, or the trigger does not
            lie in the segment.
        """
        missing = []
        for path in self.REQUIRED_META:
            value = self._meta(*path)
            if value in (None, "", [], {}):
                missing.append(": ".join(path))
        if (
            self._meta("likelihood", "segment length") is None
            and self._meta("data", "segment length") is None
        ):
            missing.append("likelihood: segment length")
        if missing:
            raise PipelineException(
                f"The ledger does not set {', '.join(missing)} for this analysis.",
                production=self.production.name,
            )
        for ifo in self._ifos:
            self.minimum_frequency(ifo)
        self.post_trigger

    @property
    def config_template(self):
        """The bundled Liquid template for this pipeline's config file."""
        return str(
            importlib.resources.files("asimov_bayesline").joinpath(
                "configs/bayesline.ini"
            )
        )

    def command_line(self, ifo):
        """
        The ``bayesline`` arguments (without the executable) for one
        interferometer, as a single shell-quoted string.

        The config template calls this, so the derived command line reaches
        the config without going through the ledger.

        Parameters
        ----------
        ifo : str
            The interferometer.

        Returns
        -------
        str
        """
        length = self.segment_length
        rate = float(self.production.meta["likelihood"]["sample rate"])
        data_file = self._meta("data", "data files", ifo)
        channel = self._meta("data", "channels", ifo)
        source = self._meta("bayesline", "source")

        args = []
        if data_file:
            # The file's midpoint is the trigger, so it must extend beyond
            # the analysed segment on both sides.
            args += ["--file", str(data_file), "--duration", f"{length:g}"]
        else:
            trigger = f"{float(self.production.meta['event time']):.6f}"
            args += [trigger.rstrip("0").rstrip("."), f"{length:g}", "--ifo", ifo]
            if source:
                args += ["--source", str(source)]
            if channel:
                args += ["--channel", str(channel)]
        args += ["--post-trigger", f"{self.post_trigger:g}"]
        args += ["--nyquist", f"{rate / 2:g}"]
        args += ["--fmin", str(self.minimum_frequency(ifo))]
        roll_off = self._meta("likelihood", "roll off time")
        if roll_off is not None:
            args += ["--tukey-roll", str(roll_off)]

        for key, flag in (
            ("chains", "--chains"),
            ("iterations", "--rjmcmc-steps"),
            ("seed", "--seed"),
        ):
            value = self._sampler_setting(key)
            if value is not None:
                args += [flag, str(value)]

        for key, value in (self._meta("sampler", "sampler kwargs") or {}).items():
            flag = f"--{key}"
            if value is True or value in ("", None):
                args.append(flag)
            elif value is not False:
                args += [flag, str(value)]
        return shlex.join(args)

    # ------------------------------------------------------------------
    # Building and submitting
    # ------------------------------------------------------------------

    def _executable(self):
        """
        Resolve ``bayesline`` defensively: ``production.meta["executable"]``
        if set, else the pipelines environment, else the ``PATH``.
        """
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

    def _ifo_rundir(self, ifo):
        return os.path.join(self.production.rundir, ifo)

    @property
    def _script(self):
        return os.path.join(self.production.rundir, "run_bayesline.sh")

    def _read_commands(self, config_file):
        """The ``{ifo: [arguments]}`` recorded in the rendered config."""
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str
        if not parser.read(config_file) or not parser.has_section("bayesline"):
            raise PipelineException(
                f"{config_file} is not a BayesLine configuration.",
                production=self.production.name,
            )
        commands = {}
        for ifo in self._ifos:
            if not parser.has_option("bayesline", ifo):
                raise PipelineException(
                    f"{config_file} has no command for {ifo}; rebuild the "
                    "configuration with `asimov manage build`.",
                    production=self.production.name,
                )
            commands[ifo] = shlex.split(parser["bayesline"][ifo])
        return commands

    def _script_text(self, executable, commands):
        """A shell script which runs every interferometer, and fails if any does."""
        rundir = self.production.rundir
        lines = ["#!/bin/bash", "# Written by asimov-bayesline.", "pids=()"]
        for ifo, args in commands.items():
            out = shlex.quote(os.path.join(rundir, f"bayesline_{ifo}.out"))
            err = shlex.quote(os.path.join(rundir, f"bayesline_{ifo}.err"))
            lines += [
                f"(cd {shlex.quote(self._ifo_rundir(ifo))} && exec "
                f"{shlex.join([executable] + args)}) > {out} 2> {err} &",
                "pids+=($!)",
            ]
        lines += [
            "status=0",
            'for pid in "${pids[@]}"; do wait "$pid" || status=1; done',
            "exit $status",
            "",
        ]
        return "\n".join(lines)

    def build_dag(self, dryrun=False):
        """
        Write the script which runs ``bayesline`` for every interferometer.

        There is no DAG to build: this finds the rendered config in the event
        repository (it deliberately does not call ``make_config()``, which is
        the earlier ``asimov manage build`` step) and turns it into a script.

        Parameters
        ----------
        dryrun : bool, optional
            If True, print the commands and write nothing.

        Returns
        -------
        str
            The path of the script.

        Raises
        ------
        PipelineException
            If there is no run directory or rendered config, or no
            ``bayesline`` executable.
        """
        rundir = self.production.rundir
        if rundir is None:
            raise PipelineException(
                "This analysis has no run directory: set `working directory` on "
                "the subject (or `rundir` on the analysis) in the ledger.",
                production=self.production.name,
            )

        if self.production.event.repository:
            configs = self.production.event.repository.find_prods(
                self.production.name, self.category
            )
            if not configs:
                raise PipelineException(
                    f"No configuration file found for {self.production.name} "
                    f"in the event repository's '{self.category}' directory.",
                    production=self.production.name,
                )
            config_file = os.path.join(
                self.production.event.repository.directory, self.category, configs[0]
            )
        else:
            config_file = f"{self.production.name}.ini"

        commands = self._read_commands(config_file)
        executable = self._executable()

        if dryrun:
            for args in commands.values():
                print(shlex.join([executable] + args))
            return self._script

        os.makedirs(rundir, exist_ok=True)
        for ifo in commands:
            os.makedirs(self._ifo_rundir(ifo), exist_ok=True)
        with open(self._script, "w") as handle:
            handle.write(self._script_text(executable, commands))
        os.chmod(self._script, os.stat(self._script).st_mode | stat.S_IXUSR)
        return self._script

    def submit_dag(self, dryrun=False):
        """
        Submit the job to the scheduler.

        Uses asimov's scheduler abstraction, so it works on HTCondor and
        Slurm alike.  One CPU is requested for each interferometer unless
        ``scheduler: request cpus`` says otherwise.

        Returns
        -------
        int or None
            The job ID, or ``None`` for a dry run.
        """
        script = self.build_dag(dryrun=dryrun)
        rundir = self.production.rundir
        scheduler_meta = self.production.meta.get("scheduler", {})
        n_ifos = len(self._ifos)
        batch_name = f"BayesLine/{self.production.event.name}/{self.production.name}"

        submit_description = {
            "executable": script,
            "output": os.path.join(rundir, f"{self.production.name}.out"),
            "error": os.path.join(rundir, f"{self.production.name}.err"),
            "log": os.path.join(rundir, f"{self.production.name}.log"),
            "request_cpus": str(scheduler_meta.get("request cpus", n_ifos)),
            "request_memory": str(
                scheduler_meta.get("request memory", f"{4096 * n_ifos}MB")
            ),
            "request_disk": str(scheduler_meta.get("request disk", "4096MB")),
            "getenv": "true",
            "batch_name": batch_name,
        }
        accounting_group = scheduler_meta.get("accounting group")
        if accounting_group:
            submit_description["accounting_group_user"] = config.get("condor", "user")
            submit_description["accounting_group"] = accounting_group

        if dryrun:
            print(f"Would submit: {script}")
            print("SUBMIT DESCRIPTION")
            print("-------------------")
            print(submit_description)
            return None

        with set_directory(rundir):
            try:
                job = create_job_from_dict(submit_description)
                cluster_id = self.scheduler.submit(job)
            except (FileNotFoundError, RuntimeError, ValueError) as error:
                raise PipelineException(
                    f"The bayesline job could not be submitted: {error}",
                    production=self.production.name,
                ) from error

        self.production.status = "running"
        self.production.job_id = int(cluster_id)
        self.logger.info(f"Submitted job: {self.production.job_id}")
        return int(cluster_id)

    def resurrect(self):
        """
        Resubmit a job which left the scheduler without finishing, at most
        ``MAX_RESURRECTIONS`` times.

        ``bayesline`` does not checkpoint, so a resubmitted job starts again
        from the beginning.  The retry count is kept in the run directory,
        not the ledger.
        """
        counter = os.path.join(self.production.rundir, ".resurrections")
        try:
            with open(counter) as handle:
                count = int(handle.read().strip() or 0)
        except FileNotFoundError:
            count = 0
        if count < self.MAX_RESURRECTIONS:
            with open(counter, "w") as handle:
                handle.write(str(count + 1))
            self.submit_dag()
        else:
            self.logger.error("BayesLine resurrection abandoned after 5 attempts.")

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

        A PSD only counts once ``frequency_data.dat`` is there too: it is
        written after the PSD, so this cannot return one still being written.
        """
        psds = {}
        for ifo in self._ifos:
            directory = self._ifo_rundir(ifo)
            psd = self._find_output(directory, _PSD_NAME)
            done = self._find_output(directory, _FREQUENCY_DATA_NAME)
            if psd and done and self._valid_psd(psd):
                psds[ifo] = psd
        return psds

    def detect_completion(self):
        """
        Whether ``bayesline`` has finished for every interferometer.

        Returns
        -------
        bool
        """
        if not self.production.rundir:
            return False
        if len(self._original_psds()) == len(self._ifos):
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
        if isinstance(ranges, dict):
            ranges = [ranges]
        data = np.genfromtxt(psd_file)
        freq = data[:, 0]
        psd = data[:, 1].copy()
        for band in ranges or []:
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
        spec = self.suppression()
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
        The assets of this job, for downstream analyses which ``need`` it.

        Returns
        -------
        dict
            ``{"psds": {ifo: path}}``.  For each interferometer this is the
            final PSD committed to the event repository, else the final copy
            in the run directory, else -- only before :meth:`finalise_psds`
            has run -- ``bayesline``'s own output.
        """
        rundir = self.production.rundir
        originals = self._original_psds() if rundir else {}
        psds = {}
        for ifo in self._ifos:
            candidates = [
                self._repository_psd(ifo),
                (
                    os.path.join(self._final_psd_directory(), f"{ifo}-psd.dat")
                    if rundir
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

    def collect_logs(self):
        """Collect this production's log files, keyed by filename."""
        messages = {}
        for pattern in ("*.out", "*.err", "*.log"):
            for path in sorted(
                glob.glob(os.path.join(self.production.rundir, pattern))
            ):
                with open(path, "r", errors="replace") as handle:
                    messages[os.path.basename(path)] = handle.read()
        return messages

    def after_completion(self):
        """
        Publish the PSDs, then mark the production finished.

        Anything which uses the PSDs is a separate production with a
        ``needs:`` dependency on this one; nothing is chained from here.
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
        super().after_completion()
