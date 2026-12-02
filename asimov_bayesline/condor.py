"""
HTCondor submit settings for running in a container, on the local pool or the
Open Science Grid.

Everything is read from the standard asimov ``scheduler:`` keys, and follows
what the LVK's GWTC production jobs submit: the image is selected with
``MY.SingularityImage`` (transferred with the job unless it is on CVMFS),
inputs and outputs are transferred, and data access uses SciTokens.
"""

import os
import posixpath

#: Where jobs look for data when ``scheduler: environment variables`` does
#: not say.
DEFAULT_GWDATAFIND_SERVER = "https://datafind.igwn.org"

#: Variables a job outside a container takes from the submitting shell.  A
#: list, because LIGO Data Grid pools refuse ``getenv = true``
#: (``SUBMIT_ALLOW_GETENV = False``).
SHARED_FILESYSTEM_GETENV = "PATH, HOME, GWDATAFIND_SERVER, LAL_DATA_PATH, NDSSERVER"


def environment_string(variables):
    """``variables`` in HTCondor's quoted ``environment`` syntax."""
    entries = []
    for name, value in variables.items():
        value = str(value).replace('"', '""')
        if not value or any(character.isspace() or character == "'" for character in value):
            value = "'" + value.replace("'", "''") + "'"
        entries.append(f"{name}={value}")
    return '"' + " ".join(entries) + '"'


def container_submission(scheduler_meta, input_files, needs_token=False, environment=None):
    """
    The submit description entries for a job run in ``scheduler: container``.

    Parameters
    ----------
    scheduler_meta : dict
        The analysis's ``scheduler`` settings.  ``container`` is required;
        ``osg``, ``desired sites``, ``scitoken issuer``, ``additional files``
        and ``environment variables`` are used if set.
    input_files : list of str
        Files and directories the job needs, other than the image.
    needs_token : bool
        Whether the job itself needs a SciToken (to read data).
    environment : dict, optional
        Default environment variables, which the ledger's override.

    Returns
    -------
    dict
    """
    image = str(scheduler_meta["container"])
    inputs = [str(path) for path in input_files]

    if image.startswith("/cvmfs/"):
        image_in_job = image
    else:
        # A URL (osdf://...) or a file on the submit host: send it with the job.
        inputs.insert(0, image)
        image_in_job = "./" + posixpath.basename(image.rstrip("/"))

    inputs += [str(path) for path in scheduler_meta.get("additional files") or []]

    description = {
        "universe": "vanilla",
        "should_transfer_files": "YES",
        "when_to_transfer_output": "ON_EXIT",
        "MY.SingularityImage": f'"{image_in_job}"',
        "MY.SingularityBindCVMFS": "True",
        "requirements": "(HAS_SINGULARITY=?=True)",
    }
    if inputs:
        description["transfer_input_files"] = ",".join(inputs)

    if not scheduler_meta.get("osg"):
        # Not set for OSG jobs: ldas-osg deprecates it.
        description["MY.flock_local"] = "True"
        description["MY.DESIRED_Sites"] = '"nogrid"'
    elif scheduler_meta.get("desired sites"):
        sites = scheduler_meta["desired sites"]
        if not isinstance(sites, str):
            sites = ",".join(sites)
        description["MY.DESIRED_Sites"] = f'"{sites}"'

    issuer = scheduler_meta.get("scitoken issuer")
    if issuer or needs_token or image.startswith("osdf://"):
        description["use_oauth_services"] = issuer or "scitokens"

    variables = dict(environment or {})
    variables.update(scheduler_meta.get("environment variables") or {})
    if variables:
        description["environment"] = environment_string(variables)

    return description


def relative_names(paths):
    """
    A distinct file name for each of ``paths``, keeping their base names where
    possible, for inputs gathered into one directory.
    """
    names, used = {}, set()
    for path in paths:
        if path in names:
            continue
        name = os.path.basename(path)
        number = 1
        while name in used:
            name = f"{number}-{os.path.basename(path)}"
            number += 1
        used.add(name)
        names[path] = name
    return names
