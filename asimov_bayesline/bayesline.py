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
import subprocess

import numpy as np
from asimov import config
from asimov.pipeline import Pipeline, PipelineException
from asimov.scheduler import Slurm
from asimov.scheduler_utils import create_job_from_dict
from asimov.storage import Store
from asimov.utils import set_directory

from .condor import (
    DEFAULT_GWDATAFIND_SERVER,
    SHARED_FILESYSTEM_GETENV,
    container_submission,
    environment_string,
    issue_credentials,
    relative_names,
)

#: GPS times (in seconds) below this are offsets from the trigger time.
_ABSOLUTE_GPS = 1e8

#: ``bayesline`` writes ``BWpsd.dat``, or ``BWpsd_<DET>_<GPS>.dat`` for data
#: it fetched itself.  ``BWpsd_components.dat`` and the like are not the PSD.
_PSD_NAME = re.compile(r"^BWpsd(_[A-Za-z0-9]+_\d+)?\.dat$")
_FREQUENCY_DATA_NAME = re.compile(r"^frequency_data(_[A-Za-z0-9]+_\d+)?\.dat$")

#: The number of parallel-tempering chains ``bayesline`` runs by default.
#: Each chain is a process, so this is also how many CPUs each detector needs.
BAYESLINE_DEFAULT_CHAINS = 8

#: Written into an interferometer's run directory by the job script once
#: ``bayesline`` has exited successfully for it.
_COMPLETE_MARKER = ".complete"

#: ``bayesline`` flags the plugin sets itself, which ``bayesline: options``
#: must not override.
_MANAGED_FLAGS = frozenset(
    {
        "file",
        "duration",
        "ifo",
        "source",
        "channel",
        "post-trigger",
        "nyquist",
        "fmin",
        "tukey-roll",
        "chains",
        "rjmcmc-steps",
        "seed",
    }
)

#: Data files in these formats cannot be read by ``bayesline --file``, which
#: wants two-column text.
_BINARY_DATA_SUFFIXES = (".gwf", ".h5", ".hdf5", ".hdf")

#: How far (in seconds) a ``--file`` data file's midpoint may be from the
#: ledger's ``event time``.
_MIDPOINT_TOLERANCE = 0.01


class BayesLine(Pipeline):
    """
    The BayesLine pipeline.

    Runs ``bayesline`` for each interferometer and publishes the resulting
    PSDs as ``<category>/psds/<sample rate>/<ifo>-psd.dat`` in the event
    repository, which is where other analyses look for them.
    """

    name = "BayesLine"

    available_outputs = ["psd"]
    required_inputs = []

    #: How many times ``resurrect`` resubmits before giving up.
    MAX_RESURRECTIONS = 5

    #: Chains (and so processes) per detector when ``chains`` is not set.
    DEFAULT_CHAINS = BAYESLINE_DEFAULT_CHAINS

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
        ifos = self.production.meta["interferometers"]
        if isinstance(ifos, str):
            return [ifos]
        return list(ifos)

    def _rate_label(self):
        """
        The sample rate as used in paths and names: ``2048``, not
        ``2048.0``, when it is integral.
        """
        rate = self.production.meta["likelihood"]["sample rate"]
        try:
            number = float(rate)
        except (TypeError, ValueError):
            return str(rate)
        return str(int(number)) if number.is_integer() else str(rate)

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
        self._validate_segment()
        self._check_container()
        self._check_options()
        self._check_data_files()

    @property
    def _container(self):
        """The image jobs run in (``scheduler: container``), if any."""
        return self._meta("scheduler", "container")

    def _check_container(self):
        """Raise if ``scheduler: osg`` is set without ``scheduler: container``."""
        if self._meta("scheduler", "osg") and not self._container:
            raise PipelineException(
                "`scheduler: osg` needs `scheduler: container`: jobs on the "
                "Open Science Grid cannot use software installed on the submit "
                "host.",
                production=self.production.name,
            )

    def _needs_data_service(self):
        """Whether any interferometer's data is fetched from LVK frames."""
        fetched = [i for i in self._ifos if not self._meta("data", "data files", i)]
        return bool(fetched) and self._meta("bayesline", "source") != "open"

    def _validate_segment(self):
        """Raise if the trigger does not lie inside the analysed segment."""
        _ = self.post_trigger

    def _options(self):
        """
        Extra ``bayesline`` command-line options, from ``bayesline: options``.

        These live in this pipeline's own namespace, not in the shared
        ``sampler: sampler kwargs``, which other pipelines' settings (bilby's
        ``nlive``, say) can reach through the ledger's inheritance.
        """
        return self._meta("bayesline", "options") or {}

    def _check_options(self):
        """
        Raise if ``bayesline: options`` would override a flag the plugin sets.

        Keys are compared with underscores read as dashes and any leading
        dashes removed.
        """
        for key in self._options():
            flag = str(key).replace("_", "-").lstrip("-")
            if flag in _MANAGED_FLAGS:
                raise PipelineException(
                    f"`bayesline: options: {key}` would override --{flag}, "
                    "which this plugin sets from other ledger values.",
                    production=self.production.name,
                )

    @staticmethod
    def _read_time_span(path):
        """
        The first time stamp, the sample spacing and the last time stamp of
        a two-column text data file, without reading all of it.
        """

        def time_of(line):
            return float(line.split()[0])

        with open(path, "rb") as handle:
            times = []
            for raw in handle:
                line = raw.decode().strip()
                if line and not line.startswith("#"):
                    times.append(time_of(line))
                    if len(times) == 2:
                        break
            if len(times) < 2:
                raise ValueError("fewer than two samples")
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - 4096))
            lines = [
                raw.decode().strip()
                for raw in handle.read().splitlines()
                if raw.strip() and not raw.lstrip().startswith(b"#")
            ]
            last = time_of(lines[-1])
        return times[0], times[1] - times[0], last

    def _check_data_files(self):
        """
        Check each ``data: data files`` entry can be used by ``bayesline``.

        ``bayesline --file`` wants two-column text and treats the file's
        midpoint as the trigger, ignoring ``event time``.  So the format is
        checked, and -- if the file is readable here -- that its midpoint is
        the ledger's trigger time.
        """
        for ifo in self._ifos:
            data_file = self._meta("data", "data files", ifo)
            if not data_file:
                continue
            data_file = str(data_file)
            if data_file.lower().endswith(_BINARY_DATA_SUFFIXES):
                raise PipelineException(
                    f"The data file for {ifo} ({data_file}) is not a two-column "
                    "text file, which is all `bayesline --file` can read.",
                    production=self.production.name,
                )
            if not os.path.isfile(data_file):
                self.logger.warning(
                    f"The data file for {ifo} ({data_file}) is not visible here, "
                    "so its midpoint cannot be checked against `event time`."
                )
                continue
            try:
                first, dt, last = self._read_time_span(data_file)
            except (OSError, ValueError, IndexError) as error:
                raise PipelineException(
                    f"The data file for {ifo} ({data_file}) is not a readable "
                    f"two-column text file: {error}",
                    production=self.production.name,
                ) from error
            midpoint = 0.5 * (first + last + dt)
            trigger = float(self.production.meta["event time"])
            if abs(midpoint - trigger) > _MIDPOINT_TOLERANCE:
                raise PipelineException(
                    f"bayesline takes the midpoint of the data file for {ifo} "
                    f"({midpoint:.4f}) as the trigger, but `event time` is "
                    f"{trigger}.",
                    production=self.production.name,
                )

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
        self._check_options()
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

        for key, value in self._options().items():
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

        In a container the name is used as it is (or ``scheduler: analysis
        executable``), since it need not exist on the submit host.
        """
        if self._container:
            return str(
                self._meta("scheduler", "analysis executable")
                or self.production.meta.get("executable")
                or "bayesline"
            )
        default = os.path.join(
            config.get("pipelines", "environment"), "bin", "bayesline"
        )
        requested = self.production.meta.get("executable")
        if requested:
            executable = shutil.which(requested)
            if executable is None:
                raise PipelineException(
                    f"Cannot find the bayesline executable {requested!r} "
                    "named by `executable:`",
                    production=self.production.name,
                )
            return executable
        executable = shutil.which(default) or shutil.which("bayesline")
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
        # A container job runs in a scratch directory holding only what was
        # transferred, so everything it uses is relative to that.
        rundir = "" if self._container else self.production.rundir
        lines = [
            "#!/bin/bash",
            "# Written by asimov-bayesline.",
            # Pass a scheduler's cancellation on to the bayesline processes.
            "trap 'trap - TERM INT; kill 0' TERM INT",
            "pids=()",
        ]
        if self._container:
            # Home may be missing or read-only on the execute node.
            lines += [
                'export BAYESLINE_CACHE_DIR="$PWD/cache/bayesline"',
                'export NUMBA_CACHE_DIR="$PWD/cache/numba"',
                'export MPLCONFIGDIR="$PWD/cache/matplotlib"',
                'mkdir -p "$BAYESLINE_CACHE_DIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"',
                f"mkdir -p {shlex.join(commands)}",
            ]
        for ifo, args in commands.items():
            out = shlex.quote(os.path.join(rundir, f"bayesline_{ifo}.out"))
            err = shlex.quote(os.path.join(rundir, f"bayesline_{ifo}.err"))
            directory = os.path.join(rundir, ifo)
            # The marker is only written if bayesline exits successfully.
            lines += [
                f"(cd {shlex.quote(directory)} && "
                f"{shlex.join([executable] + args)} && "
                f"touch {_COMPLETE_MARKER}) > {out} 2> {err} &",
                "pids+=($!)",
            ]
        lines += [
            "status=0",
            'for pid in "${pids[@]}"; do wait "$pid" || status=1; done',
            "exit $status",
            "",
        ]
        return "\n".join(lines)

    @property
    def _inputs_directory(self):
        return os.path.join(self.production.rundir, "inputs")

    def _localise_data_files(self, commands, dryrun=False):
        """
        For a container job, gather the ``--file`` inputs into
        ``<rundir>/inputs`` (which is transferred with the job) and point the
        commands at the copies.
        """
        files = {
            ifo: args[args.index("--file") + 1]
            for ifo, args in commands.items()
            if "--file" in args
        }
        missing = [path for path in files.values() if not os.path.isfile(path)]
        if missing:
            raise PipelineException(
                f"Data files to send with the job are missing: {', '.join(missing)}",
                production=self.production.name,
            )
        names = relative_names(files.values())
        for ifo, path in files.items():
            commands[ifo][commands[ifo].index("--file") + 1] = os.path.join(
                "..", "inputs", names[path]
            )
        if not dryrun:
            shutil.rmtree(self._inputs_directory, ignore_errors=True)
            if names:
                os.makedirs(self._inputs_directory)
            for path, name in names.items():
                shutil.copyfile(path, os.path.join(self._inputs_directory, name))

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

        self._check_container()
        commands = self._read_commands(config_file)
        executable = self._executable()

        if self._container:
            if not dryrun:
                os.makedirs(rundir, exist_ok=True)
            self._localise_data_files(commands, dryrun=dryrun)

        if dryrun:
            for args in commands.values():
                print(shlex.join([executable] + args))
            return self._script

        os.makedirs(rundir, exist_ok=True)
        # Output from an earlier build or submission must not make this job
        # look complete (asimov checks for completion while it runs).
        shutil.rmtree(self._final_psd_directory(), ignore_errors=True)
        for ifo in commands:
            os.makedirs(self._ifo_rundir(ifo), exist_ok=True)
            try:
                os.remove(os.path.join(self._ifo_rundir(ifo), _COMPLETE_MARKER))
            except FileNotFoundError:
                pass
        with open(self._script, "w") as handle:
            handle.write(self._script_text(executable, commands))
        os.chmod(self._script, os.stat(self._script).st_mode | stat.S_IXUSR)
        return self._script

    def submit_dag(self, dryrun=False):
        """
        Submit the job to the scheduler.

        Uses asimov's scheduler abstraction, so it works on HTCondor and
        Slurm alike.  One CPU is requested for each ``bayesline`` process
        (``chains`` per interferometer) unless ``scheduler: request cpus``
        says otherwise.

        Returns
        -------
        int or None
            The job ID, or ``None`` for a dry run.
        """
        script = self.build_dag(dryrun=dryrun)
        rundir = self.production.rundir
        scheduler_meta = self.production.meta.get("scheduler", {})
        n_ifos = len(self._ifos)
        # Each parallel-tempering chain is a process.
        chains = int(self._sampler_setting("chains") or BAYESLINE_DEFAULT_CHAINS)
        batch_name = f"BayesLine/{self.production.event.name}/{self.production.name}"

        submit_description = {
            "executable": script,
            "output": os.path.join(rundir, f"{self.production.name}.out"),
            "error": os.path.join(rundir, f"{self.production.name}.err"),
            "log": os.path.join(rundir, f"{self.production.name}.log"),
            "request_cpus": str(scheduler_meta.get("request cpus", n_ifos * chains)),
            "request_memory": str(
                scheduler_meta.get("request memory", f"{4096 * n_ifos}MB")
            ),
            "request_disk": str(scheduler_meta.get("request disk", "4096MB")),
            "batch_name": batch_name,
        }
        on_slurm = isinstance(self.scheduler, Slurm)
        if self._container:
            if on_slurm:
                raise PipelineException(
                    "`scheduler: container` is only supported with HTCondor.",
                    production=self.production.name,
                )
            submit_description.update(self._container_description(scheduler_meta))
        elif on_slurm:
            submit_description["getenv"] = "true"
        else:
            submit_description["getenv"] = SHARED_FILESYSTEM_GETENV
            variables = scheduler_meta.get("environment variables")
            if variables:
                submit_description["environment"] = environment_string(variables)
            if scheduler_meta.get("scitoken issuer"):
                submit_description["use_oauth_services"] = scheduler_meta[
                    "scitoken issuer"
                ]
        accounting_group = scheduler_meta.get("accounting group")
        # Accounting groups are an HTCondor concept.
        if accounting_group and not on_slurm:
            user = config.get("condor", "user", fallback=None)
            if user:
                submit_description["accounting_group_user"] = user
            submit_description["accounting_group"] = accounting_group

        if dryrun:
            print(f"Would submit: {script}")
            print("SUBMIT DESCRIPTION")
            print("-------------------")
            print(submit_description)
            return None

        with set_directory(rundir):
            try:
                issue_credentials(submit_description)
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

    def _container_description(self, scheduler_meta):
        """Submit entries for running the job script in ``scheduler: container``."""
        rundir = self.production.rundir
        needs_data = self._needs_data_service()
        inputs = []
        if any(self._meta("data", "data files", ifo) for ifo in self._ifos):
            inputs.append(self._inputs_directory)
        description = container_submission(
            scheduler_meta,
            inputs,
            needs_token=needs_data,
            environment=(
                {"GWDATAFIND_SERVER": DEFAULT_GWDATAFIND_SERVER} if needs_data else {}
            ),
        )
        outputs = list(self._ifos)
        for ifo in self._ifos:
            outputs += [f"bayesline_{ifo}.out", f"bayesline_{ifo}.err"]
        description["initialdir"] = rundir
        description["transfer_output_files"] = ",".join(outputs)
        return description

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
            message = (
                f"BayesLine resurrection abandoned after "
                f"{self.MAX_RESURRECTIONS} attempts."
            )
            self.logger.error(message)
            raise PipelineException(message, production=self.production.name)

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

        A PSD only counts once the job script has marked the detector
        complete (``bayesline`` exited successfully), and
        ``frequency_data.dat`` is there too.  Output left over from an earlier
        submission therefore never counts.
        """
        psds = {}
        for ifo in self._ifos:
            directory = self._ifo_rundir(ifo)
            psd = self._find_output(directory, _PSD_NAME)
            done = self._find_output(directory, _FREQUENCY_DATA_NAME)
            marked = os.path.exists(os.path.join(directory, _COMPLETE_MARKER))
            if marked and psd and done and self._valid_psd(psd):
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
            try:
                fmin, fmax = float(band["lower"]), float(band["upper"])
            except (KeyError, TypeError, ValueError) as error:
                raise PipelineException(
                    f"A band to suppress for {ifo} needs numeric `lower` and "
                    f"`upper` frequencies, not {band!r}.",
                    production=self.production.name,
                ) from error
            if fmin >= fmax:
                raise PipelineException(
                    f"The band to suppress for {ifo} has lower ({fmin}) not "
                    f"below upper ({fmax}).",
                    production=self.production.name,
                )
            psd[(freq >= fmin) & (freq <= fmax)] = 1.0
            self.logger.info(f"{ifo} PSD suppressed between {fmin} Hz and {fmax} Hz")
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        np.savetxt(output_file, np.column_stack([freq, psd]), fmt="%.17e")
        return output_file

    def _xml_psd_path(self, ifo):
        return os.path.join(self._final_psd_directory(), f"{ifo}-psd.xml.gz")

    def convert_psds(self, psds):
        """
        Write XML copies of the final PSDs, which RIFT needs.

        The converter, ``convert_psd_ascii2xml``, comes with RIFT, so this is
        skipped if it isn't installed on the submit host.

        Parameters
        ----------
        psds : dict
            The final two-column PSD for each interferometer.

        Raises
        ------
        PipelineException
            If the converter is installed but a PSD could not be converted
            or committed to the repository.
        """
        # XML left from an earlier set of PSDs must not outlive them.
        for ifo in self._ifos:
            if os.path.exists(self._xml_psd_path(ifo)):
                os.remove(self._xml_psd_path(ifo))
        converter = shutil.which("convert_psd_ascii2xml")
        if not converter:
            self.logger.warning(
                "convert_psd_ascii2xml (from RIFT) is not installed, so no "
                "XML PSDs were made; analyses which need them will have none."
            )
            return
        for ifo, psd in psds.items():
            command = [
                converter,
                "--fname-psd-ascii",
                os.path.abspath(psd),
                "--conventional-postfix",
                "--ifo",
                ifo,
            ]
            result = subprocess.run(
                command,
                cwd=self._final_psd_directory(),
                capture_output=True,
                text=True,
            )
            target = self._xml_psd_path(ifo)
            if result.returncode != 0 or not os.path.exists(target):
                raise PipelineException(
                    f"The {ifo} PSD could not be converted to XML: "
                    f"{result.stderr or result.stdout}",
                    production=self.production.name,
                )
            self.production.event.repository.add_file(
                target,
                os.path.join(
                    self.production.category,
                    "psds",
                    self._rate_label(),
                    f"{ifo}-psd.xml.gz",
                ),
                commit_message=f"Added the XML PSD for {ifo}.",
            )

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

        Raises
        ------
        PipelineException
            If any interferometer has no PSD, or its PSD could not be
            committed to the repository.
        """
        spec = self.suppression()
        final = {}
        problems = []
        originals = self._original_psds()
        for ifo in self._ifos:
            if ifo not in originals:
                problems.append(f"{ifo} has no PSD")
        for ifo, original in originals.items():
            target = os.path.join(self._final_psd_directory(), f"{ifo}-psd.dat")
            if ifo in spec:
                self.supress_psd(ifo, spec[ifo], original, target)
            else:
                os.makedirs(self._final_psd_directory(), exist_ok=True)
                shutil.copyfile(original, target)
            final[ifo] = target
            destination = os.path.join(
                self.production.category,
                "psds",
                self._rate_label(),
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
                problems.append(f"the PSD for {ifo} could not be committed ({e})")
        if problems:
            raise PipelineException(
                f"The PSDs could not be finalised: {'; '.join(problems)}.",
                production=self.production.name,
            )
        return final

    def collect_assets(self):
        """
        The assets of this job, for downstream analyses which ``need`` it.

        Only this production's own final PSDs are returned: the copy in the
        event repository is shared by every production of the event, and
        ``bayesline``'s raw output is not what later analyses should use.

        Returns
        -------
        dict
            ``{"psds": {ifo: path}}``, the final PSD in
            ``<rundir>/asimov-psds/`` for each interferometer which has one,
            and ``"xml psds"`` likewise if XML copies were made.
        """
        psds, xml_psds = {}, {}
        if self.production.rundir:
            for ifo in self._ifos:
                path = os.path.join(self._final_psd_directory(), f"{ifo}-psd.dat")
                if os.path.exists(path):
                    psds[ifo] = os.path.abspath(path)
                if os.path.exists(self._xml_psd_path(ifo)):
                    xml_psds[ifo] = os.path.abspath(self._xml_psd_path(ifo))
        assets = {"psds": psds}
        if xml_psds:
            assets["xml psds"] = xml_psds
        return assets

    def store_assets(self):
        """Add the PSDs to the Asimov store, for use by other productions."""
        sample_rate = self._rate_label()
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

        If the PSDs cannot be finalised the production is marked ``stuck``
        instead, and ``super().after_completion()`` is not called.  asimov
        sets the status to ``finished`` before calling this, and saves the
        ledger afterwards, so setting ``stuck`` is what persists.

        Anything which uses the PSDs is a separate production with a
        ``needs:`` dependency on this one; nothing is chained from here.
        """
        try:
            self.convert_psds(self.finalise_psds())
        except Exception as e:
            self.logger.error("Failed to finalise (suppress and commit) the PSDs")
            self.logger.exception(e)
            self.production.status = "stuck"
            return
        try:
            self.store_assets()
        except Exception as e:
            self.logger.error("Failed to store the PSDs")
            self.logger.exception(e)
        super().after_completion()
