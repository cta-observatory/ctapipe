"""
Handles reading of different event/waveform containing files
"""

import pathlib
import warnings
from abc import abstractmethod
from collections.abc import Generator, Iterable
from typing import TYPE_CHECKING, Any, Self

from traitlets.config import Config
from traitlets.config.loader import LazyConfigValue

from ctapipe.atmosphere import AtmosphereDensityProfile

from ..containers import (
    ObservationBlockContainer,
    SchedulingBlockContainer,
    SimulatedShowerDistribution,
    SimulationConfigContainer,
    SubarrayEventContainer,
    TelescopeSimulationConfigurationContainer,
)
from ..core.component import Component, find_config_in_hierarchy
from ..core.traits import CInt, Int, Path, Set, TraitError, Undefined
from ..exceptions import InputMissing
from ..instrument import SubarrayDescription
from .datalevels import DataLevel

if TYPE_CHECKING:
    from ctapipe.core.tool import Tool

__all__ = ["EventSource"]


class EventSource(Component):
    """
    Parent class for EventSources.

    EventSources read input files and generate `~ctapipe.containers.SubarrayEventContainer`
    instances when iterated over.

    A new EventSource should be created for each type of event file read
    into ctapipe, e.g. sim_telarray files are read by the `~ctapipe.io.SimTelEventSource`.

    EventSource provides a common high-level interface for accessing event
    information from different data sources (simulation or different camera
    file formats). Creating an EventSource for a new
    file format or other event source ensures that data can be accessed in a common way,
    regardless of the file format or data origin.

    EventSource itself is an abstract class, but will create an
    appropriate subclass if a compatible source is found for the given
    ``input_url``.

    >>> EventSource(input_url="dataset://gamma_prod5.simtel.zst")
    <ctapipe.io.simteleventsource.SimTelEventSource ...>

    An ``EventSource`` can also be created through the configuration system,
    by passing ``config`` or ``parent`` as appropriate.
    E.g. if using ``EventSource`` inside of a ``Tool``, you would do:

    >>> self.source = EventSource(parent=self) # doctest: +SKIP

    To loop through the events in a file:

    >>> source = EventSource(input_url="dataset://gamma_prod5.simtel.zst", max_events=2)
    >>> for event in source:
    ...     print(event.count)
    0
    1

    **NOTE**: Every time a new loop is started through the source,
    it tries to restart from the first event, which might not be supported
    by the event source.

    It is encouraged to use ``EventSource`` in a context manager to ensure
    the correct cleanups are performed when you are finished with the source:

    >>> with EventSource(input_url="dataset://gamma_prod5.simtel.zst", max_events=2) as source:
    ...    for event in source:
    ...        print(event.count)
    0
    1

    **NOTE**: EventSource implementations should not reuse the same SubarrayEventContainer,
    as these are mutable and may lead to errors when analyzing multiple events.


    Parameters
    ----------
    input_url
        Path to the input event file. If omitted, use the configured input.
    config
        Configuration to use when no parent is provided.
    parent
        Parent supplying configuration and logging. Mutually exclusive with
        ``config``.
    **kwargs
        Trait values that override the configuration. Set ``max_events`` to limit
        how many events the source yields. Set ``allowed_tels`` to a set of
        telescope IDs to include, or leave it as None to use all available
        telescopes.
    """

    #: ctapipe_io entry points may provide EventSource implementations
    plugin_entry_point = "ctapipe_io"

    input_url = Path(help="Path to the input file containing events.").tag(config=True)

    max_events = Int(
        None,
        allow_none=True,
        help="Maximum number of events that will be read from the file",
    ).tag(config=True)

    allowed_tels = Set(
        trait=CInt(),
        default_value=None,
        allow_none=True,
        help=(
            "list of allowed tel_ids, others will be ignored. "
            "If None, all telescopes in the input stream "
            "will be included"
        ),
    ).tag(config=True)

    def __new__(
        cls,
        input_url: str | pathlib.Path | None = Undefined,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> Self:
        """
        Construct an event source compatible with the input.

        The URL can be supplied directly or obtained from the configuration or parent
        component.

        Parameters
        ----------
        input_url
            Input path used to select a compatible source. If omitted, resolve the path
            from the configuration.
        config
            Configuration to use when no parent is provided.
        parent
            Parent from which to inherit configuration and logging.
            Mutually exclusive with ``config``.
        **kwargs
            Options for the selected source's initializer. Source selection itself uses
            the input path.
        """
        # needed to break recursion, as __new__ of subclass will also
        # call this method
        if cls is not EventSource:
            return super().__new__(cls)

        # check we have at least one of these to be able to determine the subclass
        if input_url in {None, Undefined} and config is None and parent is None:
            raise InputMissing("One of `input_url`, `config`, `parent` is required")

        if input_url in {None, Undefined}:
            input_url = cls._find_input_url_in_config(config=config, parent=parent)

        subcls = cls._find_compatible_source(input_url)
        return super().__new__(subcls)

    def __init__(
        self,
        input_url: str | pathlib.Path | None = None,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> None:
        # traitlets differentiates between not getting the kwarg
        # and getting the kwarg with a None value.
        # the latter overrides the value in the config with None, the former
        # enables getting it from the config.
        if input_url not in {None, Undefined}:
            kwargs["input_url"] = input_url

        super().__init__(config=config, parent=parent, **kwargs)

        self.log.info(f"INPUT PATH = {self.input_url}")

        if self.max_events:
            self.log.info(f"Max events being read = {self.max_events}")

    @staticmethod
    @abstractmethod
    def is_compatible(file_path: str | pathlib.Path) -> bool:
        """
        Abstract method to be defined in child class.

        Perform a set of checks to see if the input file is compatible
        with this file event_source.

        Parameters
        ----------
        file_path
            File path to the event file.

        Returns
        -------
        compatible : bool
            True if file is compatible, False if it is incompatible
        """

    @property
    def is_stream(self) -> bool:
        """
        Indicate whether the input is a stream.

        If it is then it is incompatible with `ctapipe.io.eventseeker.EventSeeker`.

        TODO: Define a method to detect if it is a stream

        Returns
        -------
        bool
            If True, then input is a stream.
        """
        return False

    @property
    @abstractmethod
    def subarray(self) -> SubarrayDescription:
        """
        Return the instrument description for the source's subarray.

        Returns
        -------
        ctapipe.instrument.SubarrayDescription

        """

    @property
    def simulation_config(self) -> dict[int, SimulationConfigContainer] | None:
        """Return the simulation configurations provided by the source.

        The result maps the IDs of all simulated observations to their configurations.
        Return ``None`` when the source does not provide simulated data.

        Returns
        -------
        dict[int,ctapipe.containers.SimulationConfigContainer] | None
        """
        return None

    @property
    def telescope_simulation_config(
        self,
    ) -> dict[int, dict[int, TelescopeSimulationConfigurationContainer]] | None:
        """Telescope simulation configurations indexed by obs_id, then tel_id, if available."""
        return None

    @property
    @abstractmethod
    def observation_blocks(self) -> dict[int, ObservationBlockContainer]:
        """Return observation blocks keyed by observation ID."""
        pass

    @property
    @abstractmethod
    def scheduling_blocks(self) -> dict[int, SchedulingBlockContainer]:
        """Return scheduling blocks keyed by scheduling block ID."""
        pass

    @property
    @abstractmethod
    def is_simulation(self) -> bool:
        """Indicate whether the source provides simulated events."""

    @property
    @abstractmethod
    def datalevels(self) -> tuple[DataLevel]:
        """
        The datalevels provided by this event source

        Returns
        -------
        tuple[ctapipe.io.DataLevel]
        """

    def has_any_datalevel(self, datalevels: Iterable[DataLevel]) -> bool:
        """
        Check if any of `datalevels` is in self.datalevels

        Parameters
        ----------
        datalevels
            Iterable of datalevels
        """
        return any(dl in self.datalevels for dl in datalevels)

    @property
    def obs_ids(self) -> list[int]:
        """
        The observation ids of the runs located in the file

        Unmerged files should only contain a single obs id.

        Returns
        -------
        list[int]
        """
        return list(self.observation_blocks.keys())

    @property
    def atmosphere_density_profile(self) -> AtmosphereDensityProfile | None:
        """Return the density profile associated with the observations.

        Use the profile from the simulation or a measured profile for observed data. The
        profile converts between ``h_max`` and ``X_max``. The default implementation
        returns ``None``.

        Returns
        -------
        AtmosphereDensityProfile:
           profile to be used
        """
        return None

    @property
    def simulated_shower_distributions(self) -> dict[int, SimulatedShowerDistribution]:
        """
        Return the available distributions of simulated showers by observation ID.

        Returns
        -------
        dict[int, ctapipe.containers.SimulatedShowerDistribution]
            Empty when no simulated shower distributions are available.
        """
        return {}

    @abstractmethod
    def _generator(self) -> Generator[SubarrayEventContainer, None, None]:
        """
        Abstract method to be defined in child class.

        Generator where the filling of the `ctapipe.containers` occurs.

        Returns
        -------
        generator
        """

    def __iter__(self):
        """
        Iterate through events up to the configured maximum.

        Returns
        -------
        generator
        """
        for event in self._generator():
            yield event
            if self.max_events and event.count >= self.max_events - 1:
                break

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    @classmethod
    def _find_compatible_source(cls, input_url):
        if input_url == "" or input_url in {None, Undefined}:
            raise InputMissing("EventSource: No input_url was specified")

        # validate input url with the traitlet validate method
        # to make sure it's compatible and to raise the correct error
        input_url = EventSource.input_url.validate(obj=None, value=input_url)

        available_classes = cls.non_abstract_subclasses()

        missing_deps = {}
        for name, subcls in available_classes.items():
            try:
                if subcls.is_compatible(input_url):
                    return subcls
            except ModuleNotFoundError as e:
                missing_deps[subcls] = e.module
            except Exception as e:
                warnings.warn(f"{name}.is_compatible raised exception: {e}")

        # provide a more helpful error for non-existing input_url
        if not input_url.exists():
            raise TraitError(
                f"input_url {input_url} is not an existing file "
                " and no EventSource implementation claimed compatibility."
            )

        available_sources = [
            name for name, cls in available_classes.items() if cls not in missing_deps
        ]

        msg = (
            f"Could not find compatible EventSource for input_url: {input_url!r}\n"
            f"in available EventSources: {available_sources}\n"
            "EventSources that are installed but could not be used due to missing dependencies:\n\t"
            + "\n\t".join(
                f"{source.__name__}: {missing}"
                for source, missing in missing_deps.items()
            )
        )
        raise ValueError(msg)

    @classmethod
    def _find_input_url_in_config(cls, config=None, parent=None):
        if config is None and parent is None:
            raise ValueError("One of config or parent must be provided")

        if config is not None and parent is not None:
            raise ValueError("Only one of config or parent must be provided")

        input_url = None

        # config was passed
        if config is not None:
            if not isinstance(config.input_url, LazyConfigValue):
                input_url = config.input_url
            elif not isinstance(config.EventSource.input_url, LazyConfigValue):
                input_url = config.EventSource.input_url
            else:
                input_url = cls.input_url.default_value

        # parent was passed
        else:
            # first look at appropriate position in the config hierarchy
            input_url = find_config_in_hierarchy(parent, "EventSource", "input_url")

            # if not found, check top level
            if isinstance(input_url, LazyConfigValue):
                if not isinstance(parent.config.EventSource.input_url, LazyConfigValue):
                    input_url = parent.config.EventSource.input_url
                else:
                    input_url = cls.input_url.default_value

        return input_url

    def close(self) -> None:
        """Close this event source.

        No-op by default. Should be overridden by sources needing a cleanup-step
        """
        pass
