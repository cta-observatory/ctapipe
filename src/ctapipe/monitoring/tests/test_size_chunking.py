import numpy as np
import pytest
from astropy.table import Table

from ctapipe.monitoring.aggregator import SizeChunking


@pytest.mark.parametrize(
    ("policy", "partial_tail"),
    [("overlap", (51, 100)), ("truncate", (75, 100)), ("skip", None)],
)
def test_size_chunking_final_window(policy, partial_tail):
    chunking = SizeChunking(chunk_size=50, chunk_shift=25, last_chunk_policy=policy)
    table = Table({"time": np.arange(101)})
    full_windows = [(0, 49), (25, 74), (50, 99)]

    def bounds(rows):
        return [(chunk["time"][0], chunk["time"][-1]) for chunk in chunking(rows)]

    assert bounds(table[:100]) == full_windows
    expected = full_windows if partial_tail is None else [*full_windows, partial_tail]
    assert bounds(table) == expected
