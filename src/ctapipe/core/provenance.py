"""
Provenance-related functionality

TODO: have this register whenever ctapipe is loaded

"""

import json
import logging
import os
import platform
import sys
import uuid
import warnings
from collections import UserList
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from functools import cache
from importlib import import_module
from importlib.metadata import Distribution, distributions
from os.path import abspath
from pathlib import Path
from types import ModuleType
from typing import Any

import astropy.units as u
import psutil
from astropy.time import Time
from pydantic import BaseModel

from ..version import __version__
from .support import Singleton

log = logging.getLogger(__name__)

__all__ = [
    "Provenance",
    "json_config_handler",
]

_interesting_env_vars = [
    "CONDA_DEFAULT_ENV",
    "CONDA_PREFIX",
    "CONDA_PYTHON_EXE",
    "CONDA_EXE",
    "CONDA_PROMPT_MODIFIER",
    "CONDA_SHLVL",
    "PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "USER",
    "HOME",
    "SHELL",
]


def json_config_handler(obj):
    """
    Handle ctapipe configuration objects for json serialization.

    Example
    -------
    >>> config = {"quantity": 5 * u.m}
    >>> json.dumps(config, default=json_config_handler)
    '{"quantity": {"value": 5.0, "unit": "m"}}'

    Parameters
    ----------
    obj : object
        Value passed to the encoder when the standard JSON encoder cannot serialize it.
    """
    from ctapipe.io.metadata import (
        Contact,
        Curation,
        ProductMetadata,
        Reference,
    )

    if isinstance(obj, (set, UserList)):
        return list(obj)

    if isinstance(obj, Enum):
        return obj.value

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, (Reference, Contact, Curation, ProductMetadata)):
        return obj.to_dict()

    if isinstance(obj, Time):
        # Time(iso_string) defaults to UTC, so we need to convert everything to
        # UTC here.
        return obj.utc.isot

    if isinstance(obj, u.Quantity):
        return {
            "value": obj.value.tolist(),
            "unit": obj.unit.to_string("vounit"),
        }

    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")

    raise TypeError(f"{obj!r} cannot be serialized to json")


@cache
def modules_of_distribution(distribution: Distribution):
    modules = distribution.read_text("top_level.txt")
    if modules is None:
        return None
    return set(modules.splitlines())


@cache
def get_distribution_of_module(module: ModuleType | str):
    """Get the package distribution for an imported module

    Parameters
    ----------
    module : module or str
        Imported module or importable module name whose installed distribution is
        sought.
    """
    if isinstance(module, str):
        name = module
        module = import_module(module)
    else:
        name = module.__name__

    path = Path(module.__file__).absolute()

    for dist in distributions():
        modules = modules_of_distribution(dist)
        if modules is None:
            base = dist.locate_file("")
            if dist.files is not None and any(path == base / f for f in dist.files):
                return dist
        elif name in modules:
            return dist

    raise ValueError(f"Could not find a distribution for module: {module}")


def get_module_version(name: str) -> str:
    """
    Get the version of a python *module*, something you can import.

    If the module does not expose a ``__version__`` attribute, this function
    will try to determine the *distribution* of the module and return its
    version.

    Parameters
    ----------
    name
        Importable module name to query for its version.
    """
    # we try first with module.__version__
    # to support editable installs
    try:
        module = import_module(name)
    except ModuleNotFoundError:
        return "not installed"

    try:
        return module.__version__
    except AttributeError:
        try:
            return get_distribution_of_module(module).version
        except Exception:
            return "unknown"


class MissingReferenceMetadata(UserWarning):
    """Warning raised if reference metadata could not be read from input file."""


class _ActivityProvenance:
    """
    Collect provenance for a single activity.

    Use `Provenance` as the public interface.
    """

    def __init__(self, activity_name=sys.executable):
        self._prov = {
            "activity_name": activity_name,
            "activity_uuid": str(uuid.uuid4()),
            "status": "running",
            "start": {},
            "stop": {},
            "system": {},
            "input": [],
            "output": [],
            "exit_code": None,
        }
        self.name = activity_name

    def start(self):
        """Begin recording provenance for this activity.

        Set's up the system and startup provenance data. Generally should be called at
        start of a
        program.
        """
        self._prov["start"].update(_sample_cpu_and_memory())
        self._prov["system"].update(_get_system_provenance())

    def _register(self, what, url, role, add_meta, reference_meta):
        if what not in {"input", "output"}:
            raise ValueError("what must be 'input' or 'output'")

        reference_meta = self._get_reference_meta(
            url=url, reference_meta=reference_meta, read_meta=add_meta
        )
        self._prov[what].append(dict(url=url, role=role, reference_meta=reference_meta))

    def register_input(self, url, role=None, add_meta=True, reference_meta=None):
        """
        Record an input file in the activity provenance.

        Accepts a path or a full URL. Paths without a scheme are treated as ``file://``
        URLs.

        Parameters
        ----------
        url : str
            filename or url of input file
        role : str
            role name that this input satisfies
        add_meta : bool, optional
            Try reading reference metadata from the input file when none is supplied.
        reference_meta : dict or None, optional
            Reference metadata to record directly, in place of reading the file.
        """
        self._register(
            "input", url, role=role, add_meta=add_meta, reference_meta=reference_meta
        )

    def register_output(self, url, role=None, add_meta=True, reference_meta=None):
        """
        Record an output file in the activity provenance.

        Accepts a path or a full URL. Paths without a scheme are treated as ``file://``
        URLs.

        Should only be called once the file is finalized, so that reference metadata
        can be read.

        Parameters
        ----------
        url : str
            filename or url of output file
        role : str
            role name that this output satisfies
        add_meta : bool, optional
            Try reading reference metadata from the output file when none is supplied.
        reference_meta : dict or None, optional
            Reference metadata to record directly, in place of reading the file.
        """
        self._register(
            "output", url, role=role, add_meta=add_meta, reference_meta=reference_meta
        )

    def register_config(self, config):
        """Record the configuration used for this activity.

        Parameters
        ----------
        config : dict
            Configuration to store for this activity. Replaces any previously recorded
            configuration.
        """
        self._prov["config"] = config

    def finish(self, status="success", exit_code=0):
        """Record final provenance information, normally called at shutdown.

        Parameters
        ----------
        status : str, optional
            Status label to record on completion.
        exit_code : int, optional
            Exit code to record for the activity.
        """
        self._prov["stop"].update(_sample_cpu_and_memory())

        # record the duration (wall-clock) for this activity
        t_start = Time(self._prov["start"]["time_utc"], format="isot")
        t_stop = Time(self._prov["stop"]["time_utc"], format="isot")
        self._prov["status"] = status
        self._prov["exit_code"] = exit_code
        self._prov["duration_min"] = (t_stop - t_start).to("min").value

    @property
    def output(self):
        return self._prov.get("output", None)

    @property
    def input(self):
        return self._prov.get("input", None)

    def sample_cpu_and_memory(self):
        """
        Record a snapshot of current CPU and memory information.
        """
        if "samples" not in self._prov:
            self._prov["samples"] = []
        self._prov["samples"].append(_sample_cpu_and_memory())

    @property
    def provenance(self):
        return self._prov

    def _get_reference_meta(
        self, url, reference_meta=None, read_meta=True
    ) -> dict | None:
        # here to prevent circular imports / top-level cross-dependencies
        from ..io.metadata import read_ctao_metadata

        if reference_meta is not None or read_meta is False:
            return reference_meta

        try:
            return read_ctao_metadata(url).model_dump(mode="json")
        except Exception:
            warnings.warn(
                f"Could not read reference metadata for input file: {url}",
                MissingReferenceMetadata,
            )
            return None


class Provenance(metaclass=Singleton):
    """
    Manage the provenance info for a stack of *activities*

    use `start_activity(name) <start_activity>`_ to start an activity. Any calls to
    `add_input_file` or `add_output_file` will register files within
    that activity. Finish the current activity with `finish_activity`.

    Nested activities are allowed, and handled as a stack. The final output
    is not hierarchical, but a flat list of activities (however hierarchical
    activities could easily be implemented if necessary)
    """

    def __init__(self) -> None:
        self._activities = []  # stack of active activities
        self._finished_activities = []

    def start_activity(
        self, activity_name: str = sys.executable
    ) -> _ActivityProvenance:
        """Push activity onto the stack

        Parameters
        ----------
        activity_name
            Name to identify the new activity. Defaults to the Python executable path.
        """
        activity = _ActivityProvenance(activity_name)
        activity.start()
        self._activities.append(activity)
        log.debug(f"started activity: {activity_name}")
        return activity

    def _get_current_or_start_activity(self) -> _ActivityProvenance:
        if self.current_activity is None:
            log.info(
                "No activity has been explicitly started, starting new default activity."
                " Consider calling Provenance().start_activity(<name>) explicitly."
            )
            return self.start_activity()
        return self.current_activity

    def add_input_file(
        self,
        filename: str,
        role: str | None = None,
        add_meta: bool = True,
        reference_meta: dict | None = None,
    ) -> None:
        """Register an input to the current activity

        Parameters
        ----------
        filename
            name or url of file
        role
            role this input file satisfies (optional)
        add_meta
            Try reading reference metadata from the input file when none is supplied.
        reference_meta
            Reference metadata to record directly, in place of reading the file.
        """
        activity = self._get_current_or_start_activity()
        activity.register_input(
            abspath(filename),
            role=role,
            add_meta=add_meta,
            reference_meta=reference_meta,
        )
        log.debug(
            "added input entity '%s' to activity: '%s'",
            filename,
            activity.name,
        )

    def add_output_file(
        self, filename: str, role: str | None = None, add_meta: bool = True
    ) -> None:
        """
        Register an output to the current activity

        Parameters
        ----------
        filename
            name or url of file
        role
            role this output file satisfies (optional)
        add_meta
            Try reading reference metadata from the output file and recording it
            with the provenance entry.

        """
        activity = self._get_current_or_start_activity()
        activity.register_output(abspath(filename), role=role, add_meta=add_meta)
        log.debug(
            "added output entity '%s' to activity: '%s'",
            filename,
            activity.name,
        )

    def add_config(self, config: dict) -> None:
        """
        Add configuration parameters to the current activity

        Parameters
        ----------
        config
            configuration parameters
        """
        activity = self._get_current_or_start_activity()
        activity.register_config(config)
        log.debug(
            "added config entity '%s' to activity: '%s'",
            config,
            activity.name,
        )

    def finish_activity(
        self,
        status: str = "completed",
        exit_code: int = 0,
        activity_name: str | None = None,
    ) -> None:
        """End the current activity

        Parameters
        ----------
        status
            Status label to store for the finished activity.
        exit_code
            Exit code to record for the activity.
        activity_name
            Expected name of the current activity. When supplied, it must match.
        """
        activity = self._activities.pop()
        if activity_name is not None and activity_name != activity.name:
            raise ValueError(
                "Tried to end activity '{}', but '{}' is current activity".format(
                    activity_name, activity.name
                )
            )

        activity.finish(status, exit_code)
        self._finished_activities.append(activity)
        log.debug(f"finished activity: {activity.name}")

    @contextmanager
    def activity(self, name: str) -> Iterator[None]:
        """Context manager for activities

        Parameters
        ----------
        name
            Name of the activity to start when entering the context.
        """
        self.start_activity(name)
        yield
        self.finish_activity(name)

    @property
    def current_activity(self) -> _ActivityProvenance | None:
        """Return the most recently started active activity, or None."""
        if len(self._activities) == 0:
            return None
        return self._activities[-1]  # current activity is at the top of stack

    @property
    def finished_activities(self) -> list[_ActivityProvenance]:
        """Return the list of finished activities in completion order."""
        return self._finished_activities

    @property
    def provenance(self) -> list[dict[str, Any]]:
        """Returns provenence for full list of activities"""
        return [x.provenance for x in self._finished_activities]

    def as_json(self, **kwargs: Any) -> str:
        """Serialize finished activity provenance as JSON.

        Parameters
        ----------
        **kwargs
            Options forwarded to `json.dumps`, such as ``indent``. ctapipe supplies the
            ``default`` encoder.
        """
        return json.dumps(self.provenance, default=json_config_handler, **kwargs)

    @property
    def active_activity_names(self) -> list[str]:
        """Return the names of active activities in the order they were started."""
        return [x.name for x in self._activities]

    @property
    def finished_activity_names(self) -> list[str]:
        """Return the names of finished activities in completion order."""
        return [x.name for x in self._finished_activities]

    def clear(self) -> None:
        """Remove all tracked activities"""
        self._activities = []
        self._finished_activities = []


def _get_python_packages():
    def _sortkey(dist):
        """Sort packages by name, case insensitive"""
        # get is needed to avoid errors / deprecation warning
        # in case packages with broken metadata are in the system
        # see e.g. https://github.com/pypa/setuptools/issues/4482
        return dist.metadata.get("Name", "").lower()

    return [
        {"name": p.name, "version": p.metadata.get("Version", "<unknown>")}
        for p in sorted(distributions(), key=_sortkey)
        if p.metadata.get("Name") is not None
    ]


def _get_system_provenance():
    """Collect system provenance that stays fixed during execution.

    The result is a dictionary.
    """
    bits, linkage = platform.architecture()

    return dict(
        ctapipe_version=__version__,
        ctapipe_svc_path=os.getenv("CTAPIPE_SVC_PATH"),
        executable=sys.executable,
        platform=dict(
            architecture_bits=bits,
            architecture_linkage=linkage,
            machine=platform.machine(),
            processor=platform.processor(),
            node=platform.node(),
            version=platform.version(),
            system=platform.system(),
            release=platform.release(),
            libcver=platform.libc_ver(),
            n_cpus=psutil.cpu_count(),
            boot_time=Time(psutil.boot_time(), format="unix").isot,
        ),
        python=dict(
            version_string=sys.version,
            version=platform.python_version_tuple(),
            compiler=platform.python_compiler(),
            implementation=platform.python_implementation(),
            packages=_get_python_packages(),
        ),
        environment=_get_env_vars(),
        arguments=sys.argv,
        start_time_utc=Time.now().isot,
    )


def _get_env_vars():
    envvars = {}
    for var in _interesting_env_vars:
        envvars[var] = os.getenv(var, None)
    return envvars


def _sample_cpu_and_memory():
    # times = np.asarray(psutil.cpu_times(percpu=True))
    # mem = psutil.virtual_memory()

    return dict(
        time_utc=Time.now().utc.isot,
        # memory=dict(total=mem.total,
        #             inactive=mem.inactive,
        #             available=mem.available,
        #             free=mem.free,
        #             wired=mem.wired),
        # cpu=dict(ncpu=psutil.cpu_count(),
        #          user=list(times[:, 0]),
        #          nice=list(times[:, 1]),
        #          system=list(times[:, 2]),
        #          idle=list(times[:, 3])),
    )
