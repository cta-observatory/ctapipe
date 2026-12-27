import numpy as np
import pytest

from ctapipe.utils import IndexFinder


def test_zerolength():
    values = [42]
    finder = IndexFinder(values)
    assert finder.closest(40) == 0
    assert finder.closest(-1) == 0


def test_array():
    values = np.arange(10) + 5
    finder = IndexFinder(values)
    assert finder.closest(12) == 7


def test_unsorted():
    values = [1, 10, 5, 9, 4, -2]
    finder = IndexFinder(values)
    assert finder.closest(8) == 3
    assert finder.closest(-10) == 5


def test_duplicates_return_first_index():
    values = [1, 2, 2, 3, 3, 3]
    with pytest.warns(UserWarning, match="Duplicated values"):
        finder = IndexFinder(values)
    assert finder.closest(2) == 1
    assert finder.closest(2.1) == 1
    assert finder.closest(3) == 3
    assert finder.closest(10) == 3
