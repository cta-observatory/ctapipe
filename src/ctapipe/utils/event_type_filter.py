"""Select events by their trigger event type.

Configure the allowed types using `EventTypeFilter`. Applying the selection
requires DL0 trigger information when an allowlist is configured.
"""

from typing import Any

from ctapipe.containers import SubarrayEventContainer

from ..containers import EventType
from ..core import Component
from ..core.traits import Set, UseEnum

__all__ = ["EventTypeFilter"]


_values = ", ".join([f"{e.name} or {e.value}" for e in EventType])


class EventTypeFilter(Component):
    """Check that an event has one of the allowed types

    Parameters
    ----------
    *args
        Positional configuration arguments forwarded to the base component.
    **kwargs
        Component configuration and trait values, such as ``allowed_types``.
    """

    allowed_types = Set(
        # add both the enum instance and the integer values to support
        # giving the integers in config files.
        trait=UseEnum(EventType),
        default_value=None,
        allow_none=True,
        help=(
            "The allowed types. Set to None to allow all types."
            f"Possible values: {_values}."
        ),
    ).tag(config=True)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def __call__(self, event: SubarrayEventContainer) -> bool:
        """Returns True if the event should be kept

        Parameters
        ----------
        event
            Event whose DL0 trigger carries the event type. When ``allowed_types`` is
            None, all events pass.
        """
        if self.allowed_types is None:
            return True

        if event.dl0 is None:
            raise ValueError("Event type filtering requires DL0 trigger information")
        return event.dl0.trigger.event_type in self.allowed_types
