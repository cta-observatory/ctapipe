"""Summarize camera pixel intensities and find the brightest pixels."""

from heapq import nlargest

import numpy as np
from numba import float32, float64, guvectorize, int64, njit

from ctapipe.core.container import Container

from ..containers import ImageStatisticsContainer
from ..core.env import CTAPIPE_DISABLE_NUMBA_CACHE

__all__ = [
    "arg_n_largest",
    "arg_n_largest_gu",
    "n_largest",
    "descriptive_statistics",
    "skewness",
    "kurtosis",
]


@njit(cache=not CTAPIPE_DISABLE_NUMBA_CACHE)
def skewness(data, mean=None, std=None):
    """Compute skewness with an optional precomputed mean and standard deviation.

    Skewness is the normalized third central moment.

    With precomputed mean and std, this is ~10x faster than scipy.stats.skew
    for our use case (1D arrays with ~100-1000 elements)

    njit provides ~10% improvement over the non-jitted function.

    Parameters
    ----------
    data : ndarray
        Data for which skewness is calculated
    mean : float or None
        pre-computed mean, if not given, mean is computed
    std : float or None
        pre-computed std, if not given, std is computed

    Returns
    -------
    skewness: float
        computed skewness
    """
    if mean is None:
        mean = np.mean(data)

    if std is None:
        std = np.std(data)

    return np.mean(((data - mean) / std) ** 3)


@njit(cache=not CTAPIPE_DISABLE_NUMBA_CACHE)
def kurtosis(data, mean=None, std=None, fisher=True):
    """Compute kurtosis with an optional precomputed mean and standard deviation.

    Kurtosis is the normalized fourth central moment.

    With precomputed mean and std, this is ~10x faster than scipy.stats.skew
    for our use case (1D arrays with ~100-1000 elements)

    njit provides ~10% improvement over the non-jitted function.

    Parameters
    ----------
    data : ndarray
        Data for which skewness is calculated
    mean : float or None
        pre-computed mean, if not given, mean is computed
    std : float or None
        pre-computed std, if not given, std is computed
    fisher : bool
        If True, Fisher’s definition is used (normal ==> 0.0).
        If False, Pearson’s definition is used (normal ==> 3.0).

    Returns
    -------
    kurtosis: float
        kurtosis
    """
    if mean is None:
        mean = np.mean(data)

    if std is None:
        std = np.std(data)

    kurt = np.mean(((data - mean) / std) ** 4)
    if fisher is True:
        kurt -= 3.0
    return kurt


def descriptive_statistics(
    values: np.ndarray, container_class: type[Container] = ImageStatisticsContainer
) -> ImageStatisticsContainer:
    """Compute intensity statistics of an image

    Parameters
    ----------
    values
        Values over which to compute the statistics.
    container_class
        Container class accepting the moments and extrema as keyword arguments.
    """
    mean = values.mean()
    std = values.std()
    return container_class(
        max=values.max(),
        min=values.min(),
        mean=mean,
        std=std,
        skewness=skewness(values, mean=mean, std=std),
        kurtosis=kurtosis(values, mean=mean, std=std),
    )


@njit
def n_largest(n, array):
    """Return the n largest values of an array

    Parameters
    ----------
    n : int
        Maximum number of entries to select.
    array : array-like
        Comparable values from which to select the largest entries.
    """
    return nlargest(n, array)


@guvectorize(
    [
        (int64[:], float32[:], int64[:]),
        (int64[:], float64[:], int64[:]),
    ],
    "(n),(p)->(n)",
    nopython=True,
    cache=not CTAPIPE_DISABLE_NUMBA_CACHE,
)
def arg_n_largest_gu(dummy, array, idx):
    """
    Returns the indices of the len(dummy) largest values of an array.

    Used by the `arg_n_largest` wrapper to return the indices of the n largest
    values of an array.

    Parameters
    ----------
    dummy : ndarray
        Size template. Its length determines how many indices to select.
    array : ndarray
        Values to rank.
    idx : ndarray of int
        Output buffer filled with indices in descending value order.
    """
    values = []
    for i in range(len(array)):
        values.append((array[i], i))
    n = len(dummy)
    largest = n_largest(n, values)
    for i in range(n):
        idx[i] = largest[i][1]


def arg_n_largest(n, array):
    """Return the indices of the n largest values of an array

    Parameters
    ----------
    n : int
        Number of indices to return. Use a value no larger than the array length.
    array : ndarray
        Values to rank. Ties are resolved by descending index.
    """
    dummy = np.zeros(n, dtype=np.int64)
    idx = arg_n_largest_gu(dummy, array)
    return idx
