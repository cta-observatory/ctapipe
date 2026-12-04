"""Apply a software stereo trigger to processed subarray events.

Filter telescope events by event type and enforce configurable minimum
multiplicities for the array and for individual telescope types.
"""

from typing import TYPE_CHECKING, Any

import numpy as np

from ..containers import EventType, SubarrayEventContainer
from ..core import TelescopeComponent
from ..core.traits import Int, IntTelescopeParameter, Set, UseEnum

if TYPE_CHECKING:
    from ctapipe.instrument.subarray import SubarrayDescription

__all__ = ["SoftwareTrigger"]


class SoftwareTrigger(TelescopeComponent):
    """
    A stereo trigger that can remove telescope events from subarray events.

    This class is needed to correctly handle super-arrays as simulated for
    CTA and still handle the LST hardware stereo trigger and the normal stereo
    trigger correctly.

    When selecting subarrays from simulations that contain many more telescopes,
    as is done in all major CTA productions to date, the stereo trigger is not
    correctly simulated as in that after selecting a realistic subarray, events
    are still in the data stream where only one telescope of the selected subarray
    triggered, which would in reality not trigger the stereo trigger.

    An additional complexity is the LST hardware stereo trigger, that forces that
    an array event has always to contain no or at least two LST telescope events.

    This means that after selectig a subarray, we need to:
    - Remove LST telescope events from the subarray if only one LST triggered
    - Ignore events with only 1 telescope after this has been applied

    With the default settings, this class is a no-op. To get the correct behavior
    for CTA simulations, use the following configuration:

    .. code-block:: yaml

       SoftwareTrigger:
           min_telescopes: 2
           min_telescopes_of_type:
               - ["type", "*", 0]
               - ["type", "LST*", 2]

    With this class it is also possible to filter for specific telescope event types,
    e.g. to analyze the RANDOM_MONO or MUON tagged telescope events in isolation:

    .. code-block:: yaml

       SoftwareTrigger:
           allowed_telescope_event_types:
               - "RANDOM_MONO"

    Parameters
    ----------
    subarray
        Subarray supplying telescope types and IDs for multiplicity checks.
    *args
        Positional configuration arguments forwarded to the telescope component.
    **kwargs
        Component configuration and trait values such as ``min_telescopes_of_type``.
    """

    min_telescopes = Int(
        default_value=1,
        help=(
            "Minimum number of telescopes required globally."
            " Events with fewer telescopes will be filtered out completely."
        ),
    ).tag(config=True)

    min_telescopes_of_type = IntTelescopeParameter(
        default_value=0,
        help=(
            "Minimum number of telescopes required for a specific type."
            " In events with fewer telescopes of that type"
            " , those telescopes will be removed from the array event."
            " This might result in the event not fulfilling ``min_telescopes`` anymore"
            " and thus being filtered completely."
        ),
    ).tag(config=True)

    allowed_telescope_event_types = Set(
        UseEnum(EventType),
        default_value=None,
        allow_none=True,
        help="If given, filter out telescope events that do not match any of the given event types.",
    ).tag(config=True)

    def __init__(
        self, subarray: "SubarrayDescription", *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(subarray, *args, **kwargs)

        if self.allowed_telescope_event_types is not None:
            self.log.warning(
                "Removing all telescope events that are not of types %r",
                self.allowed_telescope_event_types,
            )

        # we are grouping telescopes by the str repr of the type
        # this is needed since e.g. in prod6, LST-1 is slightly different
        # from LST-2 to LST-4, but we still want the trigger to work with all
        # LSTs
        self._ids_by_type = {}
        for tel in self.subarray.telescope_types:
            tel_str = str(tel)
            if tel_str not in self._ids_by_type:
                self._ids_by_type[tel_str] = set()
            self._ids_by_type[tel_str].update(self.subarray.get_tel_ids_for_type(tel))

    def _filter_telescope_event_types(self, event: SubarrayEventContainer) -> set[int]:
        # cannot modify dict being looped over, so get tel_ids
        to_remove = set()
        for tel_id, tel_event in event.tel.items():
            if tel_event.dl0 is None:
                raise ValueError(
                    f"Software trigger requires DL0 trigger information for telescope {tel_id}"
                )
            event_type = tel_event.dl0.trigger.event_type
            if event_type not in self.allowed_telescope_event_types:
                to_remove.add(tel_id)

        for tel_id in to_remove:
            del event.tel[tel_id]

        return to_remove

    def __call__(self, event: SubarrayEventContainer) -> bool:
        """
        Filter telescope events by multiplicity and evaluate the stereo trigger.

        The method updates the event in place and requires subarray DL0 trigger
        information. It returns whether the remaining telescopes satisfy the stereo
        trigger.

        Data is cleared from events that did not trigger.

        Parameters
        ----------
        event
            Event containing the subarray DL0 trigger list. For accepted events, the
            trigger updates the telescope data selection in place.

        Returns
        -------
        triggered : bool
            Whether or not this event would have triggered the stereo trigger
        """
        if event.dl0 is None:
            raise ValueError(
                "Software trigger requires subarray DL0 trigger information"
            )
        tels_removed = set()
        tels_with_trigger = set(event.dl0.trigger.tels_with_trigger)

        if self.allowed_telescope_event_types is not None:
            tels_removed = self._filter_telescope_event_types(event)
            tels_with_trigger -= tels_removed

        for tel_type, tel_ids in self._ids_by_type.items():
            min_tels = self.min_telescopes_of_type.tel[tel_type]

            # no need to check telescopes for which we have no min requirement
            if min_tels == 0:
                continue

            tels_in_event = tels_with_trigger.intersection(tel_ids)

            if len(tels_in_event) < min_tels:
                for tel_id in tels_in_event:
                    self.log.debug(
                        "Removing tel_id %d of type %s from event due to type requirement",
                        tel_id,
                        tel_type,
                    )

                    # remove telescope event
                    tels_removed.add(tel_id)
                    event.tel.pop(tel_id, None)

        if len(tels_removed) > 0:
            # convert to array with correct dtype to have setdiff1d work correctly
            tels_removed = np.fromiter(tels_removed, np.uint16, len(tels_removed))
            event.dl0.trigger.tels_with_trigger = np.setdiff1d(
                event.dl0.trigger.tels_with_trigger, tels_removed, assume_unique=True
            )
            event.dl0.trigger.tels_with_data = np.setdiff1d(
                event.dl0.trigger.tels_with_data, tels_removed, assume_unique=True
            )

        # completely remove array event if it wouldn't have triggered the stereo trigger
        if len(event.dl0.trigger.tels_with_trigger) < self.min_telescopes:
            event.dl0.trigger.tels_with_trigger = []
            event.dl0.trigger.tels_with_data = []
            event.tel.clear()
            return False
        event.dl0.trigger.tels_with_data = np.array(list(event.tel), dtype=np.uint16)
        return True
