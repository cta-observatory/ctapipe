"""Transform pointing and shower coordinates between common analysis frames.

Convert altitude and azimuth to right-handed Cartesian directions,
nominal field-of-view coordinates, or ICRS. The module also projects a
point on a reconstructed shower axis into a telescope's horizontal frame.
"""

import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.coordinates.erfa_astrom import ErfaAstromInterpolator, erfa_astrom
from astropy.time import Time
from erfa.ufunc import p2s as cartesian_to_spherical
from erfa.ufunc import s2p as spherical_to_cartesian

from ctapipe.coordinates.ground_frames import GroundFrame

from .ground_frames import _get_xyz
from .nominal_frame import NominalFrame

__all__ = [
    "altaz_to_righthanded_cartesian",
    "get_point_on_shower_axis",
    "altaz_to_nominal",
    "altaz_to_icrs",
]


_zero_m = u.Quantity(0, u.m)


def altaz_to_righthanded_cartesian(
    alt: u.Quantity | float | np.ndarray,
    az: u.Quantity | float | np.ndarray,
    distance: float | np.ndarray | u.Quantity = 1.0,
) -> np.ndarray | u.Quantity:
    """Convert altitude and azimuth to a right-handed Cartesian direction.

    The azimuth convention is left-handed.

    See e.g: https://github.com/astropy/astropy/issues/5300

    Parameters
    ----------
    alt
        Altitude. Give both angles as quantities or both as bare values in radians.
    az
        Azimuth, in the same input convention as ``alt``.
    distance
        Radial distance that sets the vector length. The default gives a unit
        direction vector. A quantity preserves its unit in the result.
    """
    # this is an optimization, shaves of ca. 50 % compared to handing over units
    # to the erfa function
    if hasattr(az, "unit"):
        az = az.to_value(u.rad)
        alt = alt.to_value(u.rad)

    unit = None
    if hasattr(distance, "unit"):
        unit = distance.unit
        distance = distance.value

    result = spherical_to_cartesian(-az, alt, distance)
    if unit is not None:
        return u.Quantity(result, unit=unit, copy=False)
    return result


@u.quantity_input(core_x=u.m, core_y=u.m, alt=u.rad, az=u.rad, distance=u.km)
def get_point_on_shower_axis(
    core_x: u.Quantity,
    core_y: u.Quantity,
    alt: u.Quantity,
    az: u.Quantity,
    telescope_position: GroundFrame,
    distance: u.Quantity,
) -> AltAz:
    """
    Get a point on the shower axis in AltAz frame as seen by a telescope at the given position.

    Parameters
    ----------
    core_x
        Impact x-coordinate
        Use units of length.
    core_y
        Impact y-coordinate
        Use units of length.
    alt
        Altitude of primary
    az
        Azimuth of primary
    telescope_position
        Telescope position
    distance
        Distance along the shower axis from the ground of the point returned.
        Use units of length.

    Returns
    -------
    coord : AltAz
        The AltAz coordinate of a point on the shower axis at the given distance
        from the impact point.
    """
    impact = u.Quantity([core_x, core_y, _zero_m], unit=u.m)
    # move up the shower axis by slant_distance
    point = impact + altaz_to_righthanded_cartesian(alt=alt, az=az, distance=distance)

    # offset by telescope positions and convert to spherical
    # to get local AltAz for each telescope
    cartesian = point[np.newaxis, :] - _get_xyz(telescope_position).T
    lon, lat, _ = cartesian_to_spherical(cartesian)
    return AltAz(alt=lat, az=-lon, copy=False)


def altaz_to_nominal(
    az: u.Quantity, alt: u.Quantity, pointing_az: u.Quantity, pointing_alt: u.Quantity
) -> SkyCoord:
    """
    Compute nominal (FOV) coordinates from alt/az coordinates.

    This can be used in a FeatureGenerator or ExpressionEngine to get a single
    column of coordinates, from which further expressions can use ``.fov_lon``
    and ``.fov_lat``.

    Parameters
    ----------
    az
        Event azimuth in the horizontal frame.
    alt
        Event altitude in the horizontal frame.
    pointing_az
        Azimuth of the pointing direction that defines the nominal origin.
    pointing_alt
        Altitude of the pointing direction that defines the nominal origin.

    Returns
    -------
    SkyCoord:
       Coordinates in the `~ctapipe.coordinates.NominalFrame`
    """
    pointing_coord = SkyCoord(az=pointing_az, alt=pointing_alt, frame="altaz")
    event_coord = SkyCoord(az=az, alt=alt, frame="altaz", origin=pointing_coord)
    return event_coord.transform_to(NominalFrame)


def altaz_to_icrs(
    az: u.Quantity,
    alt: u.Quantity,
    obstime: Time,
    location: EarthLocation,
    resolution: u.Quantity = 5 * u.min,
) -> SkyCoord:
    """
    Compute ICRS coordinates from alt/az coordinates.

    This can be used in a FeatureGenerator or ExpressionEngine to get a single
    column of coordinates, from which further expressions can use ``.ra`` and
    ``.dec``. Events with non-finite az or alt, such as failed reconstructions,
    are not transformed and have NaN in the output.

    Parameters
    ----------
    az
        Horizontal azimuth, scalar or array
    alt
        Horizontal altitude, scalar or array
    obstime
        Observation time, scalar or array
    location
        Observatory location
    resolution
        Time resolution for the interpolation of obs_times. Higher values speed
        up the computation significantly for a large number of events.

    Returns
    -------
    SkyCoord:
       Coordinates in the ICRS frame. Inputs are broadcast against each other, and
       all-scalar inputs give a scalar coordinate.
    """
    shape = np.broadcast_shapes(np.shape(az), np.shape(alt), obstime.shape)
    az = np.broadcast_to(az, shape, subok=True)
    alt = np.broadcast_to(alt, shape, subok=True)
    obstime = np.broadcast_to(obstime, shape, subok=True)

    # non-finite events become NaN, since Latitude rejects infinite values,
    # and NaN propagates through the transformation
    valid = np.isfinite(az) & np.isfinite(alt)
    event_coord = SkyCoord(
        az=np.where(valid, az, np.nan * u.deg),
        alt=np.where(valid, alt, np.nan * u.deg),
        frame="altaz",
        obstime=obstime,
        location=location,
    )

    # erfa warns about the NaN events, which are expected
    with (
        erfa_astrom.set(ErfaAstromInterpolator(resolution)),
        np.errstate(invalid="ignore"),
    ):
        return event_coord.transform_to("icrs")
