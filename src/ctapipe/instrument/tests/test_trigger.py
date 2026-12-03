import json
from collections import namedtuple
from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_equal

from ctapipe.conftest import NORTH_SITE_METADATA
from ctapipe.containers import (
    EventType,
    SubarrayDL0Container,
    SubarrayEventContainer,
    SubarrayTriggerContainer,
    TelescopeDL0Container,
    TelescopeEventContainer,
    TelescopeTriggerContainer,
)
from ctapipe.instrument import SubarrayDescription
from ctapipe.io import EventSource


def dummy_event(tel_ids):
    event = SubarrayEventContainer(
        dl0=SubarrayDL0Container(
            trigger=SubarrayTriggerContainer(
                tels_with_trigger=tel_ids,
                tels_with_data=tel_ids,
            )
        ),
        tel={
            tel_id: TelescopeEventContainer(dl0=TelescopeDL0Container())
            for tel_id in tel_ids
        },
    )
    return event


@pytest.mark.parametrize("data_type", (list, np.array))
def test_software_trigger(subarray_prod5_paranal, data_type):
    from ctapipe.instrument.trigger import SoftwareTrigger

    subarray = subarray_prod5_paranal
    trigger = SoftwareTrigger(
        subarray=subarray,
        min_telescopes=2,
        min_telescopes_of_type=[
            ("type", "*", 0),
            ("type", "LST*", 2),
        ],
    )

    # only one telescope, no SWAT
    event = dummy_event(data_type([5]))
    assert not trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, data_type([]))
    assert_equal(event.dl0.trigger.tels_with_data, data_type([]))

    # 1 LST + 1 MST, 1 LST would not have triggered LST hardware trigger
    # and after LST is removed, we only have 1 telescope, so no SWAT either
    event = dummy_event(data_type([1, 6]))
    assert not trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, data_type([]))

    # two MSTs and 1 LST, -> remove single LST
    event = dummy_event(data_type([1, 5, 6]))
    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, data_type([5, 6]))
    assert_equal(event.dl0.trigger.tels_with_data, data_type([5, 6]))

    # two MSTs, nothing to change
    event = dummy_event(data_type([5, 6]))
    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, data_type([5, 6]))

    # three LSTs, nothing to change
    event = dummy_event(data_type([1, 2, 3]))
    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, data_type([1, 2, 3]))

    # thee LSTs, plus MSTs, nothing to change
    event = dummy_event(data_type([1, 2, 3, 5, 6, 7]))
    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, data_type([1, 2, 3, 5, 6, 7]))


@pytest.mark.parametrize("allowed_tels", (None, list(range(1, 20))))
def test_software_trigger_simtel(allowed_tels):
    from ctapipe.instrument.trigger import SoftwareTrigger

    path = "dataset://gamma_divergent_LaPalma_baseline_20Zd_180Az_prod3_test.simtel.gz"

    expected = [
        [12, 16],
        [],
        [1, 2, 3, 4],
        [1, 4],
        [],
        [1, 3],
        [1, 2, 3, 4, 5, 6, 7, 12, 15, 16, 17, 18],
        [13, 14],
        [],
        [2, 3, 7, 12],
        [1, 2, 5, 17],
        [],
        [13, 19],
        [],
        [],
        [1, 2, 4, 5, 11, 18],
        [17, 18],
        [7, 12],
        [],
    ]

    with EventSource(
        path, focal_length_choice="EQUIVALENT", allowed_tels=allowed_tels
    ) as source:
        trigger = SoftwareTrigger(
            subarray=source.subarray,
            min_telescopes=2,
            min_telescopes_of_type=[
                ("type", "*", 0),
                ("type", "LST*", 2),
            ],
        )

        for event, expected_tels in zip(source, expected):
            triggered = trigger(event)
            assert triggered == (len(expected_tels) > 0)
            assert_equal(event.dl0.trigger.tels_with_trigger, expected_tels)
            assert set(event.tel.keys()) == set(expected_tels)


def test_software_trigger_simtel_single_lsts():
    from ctapipe.instrument.trigger import SoftwareTrigger

    path = "dataset://gamma_divergent_LaPalma_baseline_20Zd_180Az_prod3_test.simtel.gz"

    # remove 3 LSTs, so that we trigger the 1-LST condition
    allowed_tels = [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    expected = [
        [12, 16],
        [],
        [],
        [],
        [],
        [],
        [5, 6, 7, 12, 15, 16, 17, 18],
        [13, 14],
        [],
        [7, 12],
        [5, 17],
        [13, 19],
        [],
        [],
        [5, 11, 18],
        [17, 18],
        [7, 12],
        [],
    ]

    with EventSource(
        path, focal_length_choice="EQUIVALENT", allowed_tels=allowed_tels
    ) as source:
        trigger = SoftwareTrigger(
            subarray=source.subarray,
            min_telescopes=2,
            min_telescopes_of_type=[
                ("type", "*", 0),
                ("type", "LST*", 2),
            ],
        )

        for event, expected_tels in zip(source, expected):
            triggered = trigger(event)
            assert triggered == (len(expected_tels) > 0)
            assert_equal(event.dl0.trigger.tels_with_trigger, expected_tels)
            assert set(event.tel.keys()) == set(expected_tels)


def test_software_trigger_simtel_process(tmp_path):
    from ctapipe.core import run_tool
    from ctapipe.io import TableLoader
    from ctapipe.tools.process import ProcessorTool

    path = "dataset://gamma_divergent_LaPalma_baseline_20Zd_180Az_prod3_test.simtel.gz"
    config = {
        "ProcessorTool": {
            "EventSource": {
                "focal_length_choice": "EQUIVALENT",
                # remove 3 LSTs, so that we trigger the 1-LST condition
                "allowed_tels": (
                    1,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                ),
            },
            "SoftwareTrigger": {
                "min_telescopes": 2,
                "min_telescopes_of_type": [
                    ("type", "*", 0),
                    ("type", "LST*", 2),
                ],
            },
        }
    }

    output_path = tmp_path / "software_trigger.dl1.h5"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    run_tool(
        ProcessorTool(),
        [
            f"--input={path}",
            f"--output={output_path}",
            f"--config={config_path}",
            NORTH_SITE_METADATA,
        ],
    )

    del config["ProcessorTool"]["SoftwareTrigger"]
    output_path_no_software_trigger = tmp_path / "no_software_trigger.dl1.h5"
    config_path = tmp_path / "config_no_software_trigger.json"
    config_path.write_text(json.dumps(config))

    run_tool(
        ProcessorTool(),
        [
            f"--input={path}",
            f"--output={output_path_no_software_trigger}",
            f"--config={config_path}",
            NORTH_SITE_METADATA,
        ],
    )

    with TableLoader(
        output_path,
        focal_length_choice="EQUIVALENT",
    ) as loader:
        events_trigger = loader.read_telescope_events(
            "LST_LST_LSTCam",
            dl2=False,
            true_parameters=False,
        )

    with TableLoader(
        output_path_no_software_trigger,
        focal_length_choice="EQUIVALENT",
    ) as loader:
        events_no_trigger = loader.read_telescope_events(
            "LST_LST_LSTCam",
            dl2=False,
            true_parameters=False,
        )

    assert len(events_no_trigger) > len(events_trigger)


def _dummy_event(tel_ids):
    event = SubarrayEventContainer(dl0=SubarrayDL0Container())
    event.dl0.trigger.tels_with_trigger = tel_ids
    for tel_id in tel_ids:
        event.tel[tel_id] = TelescopeEventContainer(dl0=TelescopeDL0Container())
    return event


def test_different_telescope_type_same_string(subarray_prod5_paranal):
    """
    Test that for a subarray that contains two different telescope types
    with the same string representation, the subarray trigger is working
    as expected, treating these telescopes as a single group.
    """
    from ctapipe.instrument.trigger import SoftwareTrigger

    lst234 = deepcopy(subarray_prod5_paranal.tel[2])
    # make LST-1 slightly different from LSTs 2-4
    lst1 = deepcopy(subarray_prod5_paranal.tel[1])
    lst1.optics.mirror_area *= 0.9

    assert lst1 != lst234

    subarray = SubarrayDescription(
        name="test",
        tel_positions={
            tel_id: subarray_prod5_paranal.positions[tel_id] for tel_id in (1, 2, 3, 4)
        },
        tel_descriptions={
            1: lst1,
            2: lst234,
            3: lst234,
            4: lst234,
        },
        reference_location=subarray_prod5_paranal.reference_location,
    )

    trigger = SoftwareTrigger(
        subarray=subarray,
        min_telescopes=2,
        min_telescopes_of_type=[
            ("type", "*", 0),
            ("type", "LST*", 2),
        ],
    )

    # all four LSTs, nothing to change
    event = _dummy_event([1, 2, 3, 4])
    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, [1, 2, 3, 4])

    # two LSTs, nothing to change
    event = _dummy_event([1, 2])
    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, [1, 2])

    # two LSTs, nothing to change
    event = _dummy_event([1, 3])
    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, [1, 3])

    # one LST, remove
    event = _dummy_event([1])
    assert not trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, [])


def test_software_trigger_tel_event_type_filter(subarray_prod5_paranal):
    from ctapipe.instrument.trigger import SoftwareTrigger

    subarray = subarray_prod5_paranal
    trigger = SoftwareTrigger(
        subarray=subarray,
        allowed_telescope_event_types={EventType.RANDOM_MONO},
    )

    event = SubarrayEventContainer(dl0=SubarrayDL0Container())
    event.dl0.trigger.tels_with_trigger = np.array([1, 2, 3], dtype=np.uint16)
    event.tel[1].dl0 = TelescopeDL0Container()
    event.tel[1].dl0.trigger = TelescopeTriggerContainer(event_type=EventType.SUBARRAY)
    event.tel[2].dl0 = TelescopeDL0Container()
    event.tel[2].dl0.trigger = TelescopeTriggerContainer(
        event_type=EventType.RANDOM_MONO
    )
    event.tel[3].dl0 = TelescopeDL0Container()
    event.tel[3].dl0.trigger = TelescopeTriggerContainer(event_type=EventType.SUBARRAY)

    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, np.array([2], dtype=np.uint16))
    assert event.tel.keys() == {2}

    event = SubarrayEventContainer(dl0=SubarrayDL0Container())
    event.dl0.trigger.tels_with_trigger = np.array([1, 2, 3], dtype=np.uint16)
    event.tel[1].dl0 = TelescopeDL0Container()
    event.tel[1].dl0.trigger = TelescopeTriggerContainer(event_type=EventType.SUBARRAY)
    event.tel[2].dl0 = TelescopeDL0Container()
    event.tel[2].dl0.trigger = TelescopeTriggerContainer(
        event_type=EventType.RANDOM_MONO
    )
    event.tel[3].dl0 = TelescopeDL0Container()
    event.tel[3].dl0.trigger = TelescopeTriggerContainer(
        event_type=EventType.RANDOM_MONO
    )

    assert trigger(event)
    assert_equal(event.dl0.trigger.tels_with_trigger, np.array([2, 3], dtype=np.uint16))
    assert event.tel.keys() == {2, 3}


TriggerTestCase = namedtuple(
    "TriggerTestCase",
    [
        "tels_with_trigger",
        "tels_with_data",
        "expected_tels_with_trigger",
        "expected_tels_with_data",
    ],
)

test_cases = [
    TriggerTestCase(
        [1, 5, 6],
        [5, 6],
        [5, 6],
        [5, 6],
    ),
    TriggerTestCase(
        [1, 2, 5, 6],
        [2, 5, 6],
        [1, 2, 5, 6],
        [2, 5, 6],
    ),
    TriggerTestCase(
        [5, 6],
        [5],
        [5, 6],
        [5],
    ),
]


@pytest.mark.parametrize("test_case", test_cases)
def test_busy_triggers(subarray_prod5_paranal, test_case: TriggerTestCase):
    """Test SoftwareTrigger behavior in case of busy triggers."""
    from ctapipe.instrument.trigger import SoftwareTrigger

    trigger = SoftwareTrigger(
        subarray=subarray_prod5_paranal,
        min_telescopes=2,
        min_telescopes_of_type=[
            ("type", "*", 0),
            ("type", "LST*", 2),
        ],
    )

    # tel-id 1 is busy, triggered but no data
    event = SubarrayEventContainer(
        dl0=SubarrayDL0Container(
            trigger=SubarrayTriggerContainer(
                tels_with_trigger=test_case.tels_with_trigger,
                tels_with_data=test_case.tels_with_data,
            )
        )
    )

    for tel_id in test_case.tels_with_data:
        event.tel[tel_id] = TelescopeEventContainer()

    trigger(event)

    assert_equal(
        event.dl0.trigger.tels_with_trigger, test_case.expected_tels_with_trigger
    )
    assert_equal(event.dl0.trigger.tels_with_data, test_case.expected_tels_with_data)
    assert event.tel.keys() == set(test_case.expected_tels_with_data)
