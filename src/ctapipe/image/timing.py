"""
Image timing-based shower image parametrization.
"""

import astropy.units as u
import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from ctapipe.containers import HillasParametersContainer
from ctapipe.instrument.camera.geometry import CameraGeometry

from ..containers import TimingParametersContainer
from ..core.env import CTAPIPE_DISABLE_NUMBA_CACHE
from ..fitting import lts_linear_regression
from ..utils.quantities import all_to_value
from .hillas import camera_to_shower_coordinates

__all__ = ["timing_parameters"]


@njit(cache=not CTAPIPE_DISABLE_NUMBA_CACHE)
def rmse(truth, prediction):
    """Root mean squared error

    Parameters
    ----------
    truth : ndarray
        Reference values.
    prediction : ndarray
        Predicted values, with shape and units compatible with the references.
    """
    return np.sqrt(np.mean((truth - prediction) ** 2))


def timing_parameters(
    geom: CameraGeometry,
    image: ArrayLike,
    peak_time: ArrayLike,
    hillas_parameters: HillasParametersContainer,
    cleaning_mask: ArrayLike | None = None,
) -> TimingParametersContainer:
    """
    Function to extract timing parameters from a cleaned image.

    Parameters
    ----------
    geom
        Camera geometry transformed to
        `~ctapipe.coordinates.TelescopeFrame`. The pixel coordinates must have
        angular units and use the same frame as ``hillas_parameters``.
    image
        Pixel values
    peak_time
        Time of the pulse extracted from each pixels waveform
    hillas_parameters
        Result of :func:`~ctapipe.image.hillas_parameters` for ``geom``, with
        angular coordinates in the same telescope frame.
    cleaning_mask
        The pixels that survived cleaning, e.g. tailcuts_clean
        The non-masked pixels must verify signal > 0
        Use boolean values in the mask.

    Returns
    -------
    ctapipe.containers.TimingParametersContainer
        Container of timing parameters.

    Raises
    ------
    ValueError
        If the unmasked image contains negative values.
    astropy.units.UnitConversionError
        If the geometry coordinates and Hillas parameters do not have compatible
        angular units.
    """
    # numba needs arguments to be the same type, so upcast to float64 if necessary
    peak_time = peak_time.astype(np.float64)

    if cleaning_mask is not None:
        image = image[cleaning_mask]
        geom = geom[cleaning_mask]
        peak_time = peak_time[cleaning_mask]

    if (image < 0).any():
        raise ValueError("The non-masked pixels must verify signal >= 0")

    h = hillas_parameters
    unit = h.fov_lon.unit
    pix_x, pix_y, x, y = all_to_value(
        geom.pix_x, geom.pix_y, h.fov_lon, h.fov_lat, unit=unit
    )

    longi, _ = camera_to_shower_coordinates(
        pix_x, pix_y, x, y, hillas_parameters.psi.to_value(u.rad)
    )

    # re-fit using a robust-to-outlier algorithm
    beta, _ = lts_linear_regression(x=longi, y=peak_time, samples=5)

    # error from lts_linear_regression is only for the used points,
    # recalculate for all points
    deviation = rmse(longi * beta[0] + beta[1], peak_time)

    return TimingParametersContainer(
        slope=beta[0] / unit, intercept=beta[1], deviation=deviation
    )
