#!/usr/bin/env python3

"""Model atmospheric density and convert between height and column density.

Heights are in meters and column densities in grams per square centimeter.

Zenith angle is taken into account in the line-of-sight integral to compute the
column density X assuming Earth as a flat plane (the curvature is not taken into
account)

"""

import abc
import warnings
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Self, override

import numpy as np
from astropy import units as u
from astropy.table import QTable, Table
from scipy.interpolate import interp1d

from ctapipe.exceptions import OptionalDependencyMissing

from .compat import COPY_IF_NEEDED

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "AtmosphereDensityProfile",
    "ExponentialAtmosphereDensityProfile",
    "TableAtmosphereDensityProfile",
    "FiveLayerAtmosphereDensityProfile",
    "SlantDepthZenithRangeWarning",
]

SUPPORTED_TABLE_VERSIONS = {
    1,
}

GRAMMAGE_UNIT = u.g / u.cm**2
DENSITY_UNIT = u.g / u.cm**3


class SlantDepthZenithRangeWarning(UserWarning):
    """
    Warn when the zenith angle exceeds the valid range for slant depth.

    The approximation becomes unreliable above about 70 degrees.
    """


class AtmosphereDensityProfile(abc.ABC):
    """
    Base class for models of atmosphere density.
    """

    @abc.abstractmethod
    def __call__(self, height: u.Quantity) -> u.Quantity:
        """
        Evaluate atmospheric mass density at the given height.

        Parameters
        ----------
        height
            Altitude above sea level as a scalar or array with length units.

        Returns
        -------
        astropy.units.Quantity
            Atmospheric mass density in grams per cubic centimeter.
        """

    @abc.abstractmethod
    def integral(self, height: u.Quantity) -> u.Quantity:
        r"""Integrate the density profile vertically to obtain atmospheric depth.

        Atmospheric depth is denoted by :math:`X`.

        .. math:: X(h) = \int_{h}^{\infty} \rho(h') dh'

        Parameters
        ----------
        height
            Lower integration limit, as altitude above sea level with length units.

        Returns
        -------
        u.Quantity["g/cm2"]:
            Integral of the density from height h to infinity

        """

    @abc.abstractmethod
    def height_from_overburden(self, overburden: u.Quantity) -> u.Quantity:
        """Convert atmospheric overburden to altitude above sea level.

        This is the inverse of `integral`.

        Parameters
        ----------
        overburden
            Vertical column density, in units of mass per area.

        Returns
        -------
        astropy.units.Quantity
            Corresponding altitude, in units of length.
        """

    def slant_depth_from_height(
        self,
        height: u.Quantity,
        zenith_angle: u.Quantity = 0 * u.deg,
        output_units: u.UnitBase = GRAMMAGE_UNIT,
    ) -> u.Quantity:
        r"""Compute slant depth from a height and zenith angle.

        The integral runs from the starting height to infinity along the line of sight.
        It assumes a flat Earth and emits a `SlantDepthZenithRangeWarning` for angles
        above 70 degrees. See `height_from_slant_depth` for the inverse operation.

        .. math:: X(h, \Psi) = \int_{h}^{\infty} \rho(h') dh' / \cos{\Psi}

        Parameters
        ----------
        height
           height a.s.l. at which to start integral
            Use units of length.
        zenith_angle
           zenith angle of observation
        output_units
           unit to output (must be convertible to g/cm2)

        """
        if np.any(zenith_angle > 70 * u.deg):
            warnings.warn(
                "Zenith angle too high for accurate slant depth",
                SlantDepthZenithRangeWarning,
            )

        return (self.integral(height) / np.cos(zenith_angle)).to(output_units)

    def height_from_slant_depth(
        self,
        slant_depth: u.Quantity,
        zenith_angle: u.Quantity = 0 * u.deg,
        output_units: u.UnitBase = u.m,
    ) -> u.Quantity:
        r"""Compute the height from slant depth and zenith angle.

        The result is altitude above sea level. The flat-Earth approximation emits a
        `SlantDepthZenithRangeWarning` for angles above 70 degrees.

        Parameters
        ----------
        slant_depth
           line-of-site distance from observer to point
            Use units of mass per unit area.
        zenith_angle
           zenith angle of observation
        output_units
           unit to output (must be convertible to m)

        """
        if np.any(zenith_angle > 70 * u.deg):
            warnings.warn(
                "Zenith angle too high for accurate slant depth",
                SlantDepthZenithRangeWarning,
            )

        return (self.height_from_overburden(slant_depth * np.cos(zenith_angle))).to(
            output_units
        )

    def peek(self) -> "tuple[Figure, Axes]":
        """
        Draw quick plot of profile
        """
        # pylint: disable=import-outside-toplevel
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError:
            raise OptionalDependencyMissing("matplotlib") from None

        fig, axis = plt.subplots(1, 3, constrained_layout=True, figsize=(10, 3))

        fig.suptitle(self.__class__.__name__)
        height = np.linspace(1, 100, 500) * u.km
        density = self(height)
        axis[0].set_xscale("linear")
        axis[0].set_yscale("log")
        axis[0].plot(height, density)
        axis[0].set_xlabel(f"Height / {height.unit.to_string('latex')}")
        axis[0].set_ylabel(f"Density / {density.unit.to_string('latex')}")
        axis[0].grid(True)

        heights = np.linspace(1, 100, 500) * u.km
        for zenith_angle in [0, 40, 50, 70] * u.deg:
            column_density = self.slant_depth_from_height(heights, zenith_angle)
            axis[1].plot(heights, column_density, label=f"$\\Psi$={zenith_angle}")

        axis[1].legend(loc="best")
        axis[1].set_xlabel(f"Distance / {heights.unit.to_string('latex')}")
        axis[1].set_ylabel(f"Column Density / {column_density.unit.to_string('latex')}")
        axis[1].set_yscale("log")
        axis[1].grid(True)

        zenith_angle = np.linspace(0, 70, 20) * u.deg
        for height in [0, 5, 10, 20] * u.km:
            column_density = self.slant_depth_from_height(height, zenith_angle)
            axis[2].plot(zenith_angle, column_density, label=f"Height={height}")

        axis[2].legend(loc="best")
        axis[2].set_xlabel(
            f"Zenith Angle $\\Psi$ / {zenith_angle.unit.to_string('latex')}"
        )
        axis[2].set_ylabel(f"Column Density / {column_density.unit.to_string('latex')}")
        axis[2].set_yscale("log")
        axis[2].grid(True)

        plt.show()
        return fig, axis

    @classmethod
    def from_table(cls, table: Table) -> "AtmosphereDensityProfile":
        """Deserialize a density profile from a table.

        The ``TAB_TYPE`` metadata selects the concrete profile class, and ``TAB_VER``
        must be supported.

        Parameters
        ----------
        table
            Serialized profile with ``TAB_TYPE`` and ``TAB_VER`` metadata identifying
            the model and format version.
        """
        table = QTable(table, copy=False)

        if "TAB_TYPE" not in table.meta:
            raise ValueError("expected a TAB_TYPE metadata field")

        version = table.meta.get("TAB_VER", "")
        if version not in SUPPORTED_TABLE_VERSIONS:
            raise ValueError(f"Table version not supported: '{version}'")

        tabtype = table.meta.get("TAB_TYPE")

        if tabtype == "ctapipe.atmosphere.TableAtmosphereDensityProfile":
            return TableAtmosphereDensityProfile(table)
        if tabtype == "ctapipe.atmosphere.FiveLayerAtmosphereDensityProfile":
            return FiveLayerAtmosphereDensityProfile(table)

        raise TypeError(f"Unknown AtmosphereDensityProfile type: '{tabtype}'")


@dataclass
class ExponentialAtmosphereDensityProfile(AtmosphereDensityProfile):
    r"""
    A simple functional density profile modeled as an exponential.

    The is defined following the form:

    .. math:: \rho(h) = \rho_0 e^{-h/h_0}


    .. code-block:: python

        from ctapipe.atmosphere import ExponentialAtmosphereDensityProfile
        density_profile = ExponentialAtmosphereDensityProfile()
        density_profile.peek()


    Attributes
    ----------
    scale_height: u.Quantity["m"]
        scale height (h0)
    scale_density: u.Quantity["g cm-3"]
        scale density (rho0)
    """

    scale_height: u.Quantity = 8 * u.km
    scale_density: u.Quantity = 0.00125 * u.g / u.cm**3

    @override
    @u.quantity_input(height=u.m)
    def __call__(self, height: u.Quantity) -> u.Quantity:
        return np.where(
            height >= 0 * u.m,
            self.scale_density * np.exp(-height / self.scale_height),
            np.nan,
        )

    @override
    @u.quantity_input(height=u.m)
    def integral(
        self,
        height: u.Quantity,
    ) -> u.Quantity:
        return np.where(
            height >= 0 * u.m,
            self.scale_density
            * self.scale_height
            * np.exp(-height / self.scale_height),
            np.nan,
        )

    @override
    @u.quantity_input(overburden=u.g / u.cm**2)
    def height_from_overburden(self, overburden: u.Quantity) -> u.Quantity:
        return np.where(
            overburden <= self.scale_height * self.scale_density,
            -self.scale_height
            * np.log(overburden / (self.scale_height * self.scale_density)),
            np.nan,
        )


class TableAtmosphereDensityProfile(AtmosphereDensityProfile):
    """Interpolate atmospheric density and its integral from a table.

    The table supplies precomputed values for both quantities.

    .. code-block:: python

        from astropy.table import Table
        from astropy import units as u

        from ctapipe.atmosphere import TableAtmosphereDensityProfile

        table = Table(
            dict(
                height=[1,10,20] * u.km,
                density=[0.00099,0.00042, 0.00009] * u.g / u.cm**3
                column_density=[1044.0, 284.0, 57.0] * u.g / u.cm**2
            )
        )

        profile = TableAtmosphereDensityProfile(table=table)
        print(profile(10 * u.km))

    Parameters
    ----------
    table
        Samples with ``height`` above sea level, mass ``density``, and
        ``column_density`` in mass per unit area, all with units. Rows with
        negative heights or nonpositive densities are discarded. Cubic
        interpolation requires at least four retained samples, with
        distinct heights and column densities.

    Attributes
    ----------
    table: Table
        Points that define the model

    See Also
    --------
    ctapipe.io.eventsource.EventSource.atmosphere_density_profile:
        load a TableAtmosphereDensityProfile from a supported EventSource
    """

    def __init__(self, table: Table) -> None:
        """
        Initialize a density profile from tabulated atmospheric data.

        Discard rows with negative height or nonpositive density or column density.
        Interpolate the density and column density in logarithmic space and build
        an inverse interpolator from column density to height.

        Parameters
        ----------
        table
            Table with ``height``, ``density``, and ``column_density`` columns
            carrying length, mass-density, and mass-per-area units, respectively.

        Raises
        ------
        ValueError
            If a required column is missing.
        """
        for col in ["height", "density", "column_density"]:
            if col not in table.colnames:
                raise ValueError(f"Missing expected column: {col} in table")

        valid = (
            (table["height"] >= 0)
            & (table["density"] > 0)
            & (table["column_density"] > 0)
        )
        self.table = QTable(table[valid], copy=False)

        # interpolation is done in log-y to minimize spline wobble
        log_density = np.log10(self.table["density"].to_value(DENSITY_UNIT))
        log_column_density = np.log10(
            self.table["column_density"].to_value(GRAMMAGE_UNIT)
        )
        height_km = self.table["height"].to_value(u.km)

        interp_kwargs = dict(
            kind="cubic",
            bounds_error=False,
        )
        self._density_interp = interp1d(
            height_km, log_density, fill_value=(np.nan, -np.inf), **interp_kwargs
        )
        self._col_density_interp = interp1d(
            height_km, log_column_density, fill_value=(np.nan, -np.inf), **interp_kwargs
        )
        self._height_interp = interp1d(
            log_column_density, height_km, fill_value=(np.inf, np.nan), **interp_kwargs
        )

        # ensure it can be read back
        self.table.meta["TAB_TYPE"] = "ctapipe.atmosphere.TableAtmosphereDensityProfile"
        self.table.meta["TAB_VER"] = 1

    @override
    @u.quantity_input(height=u.m)
    def __call__(self, height: u.Quantity) -> u.Quantity:
        log_density = self._density_interp(height.to_value(u.km))
        return u.Quantity(10**log_density, DENSITY_UNIT, copy=COPY_IF_NEEDED)

    @override
    @u.quantity_input(height=u.m)
    def integral(self, height: u.Quantity) -> u.Quantity:
        log_col_density = self._col_density_interp(height.to_value(u.km))
        return u.Quantity(10**log_col_density, GRAMMAGE_UNIT, copy=COPY_IF_NEEDED)

    @override
    @u.quantity_input(overburden=u.g / (u.cm * u.cm))
    def height_from_overburden(self, overburden: u.Quantity) -> u.Quantity:
        log_overburden = np.log10(overburden.to_value(GRAMMAGE_UNIT))
        return u.Quantity(
            self._height_interp(log_overburden), u.km, copy=COPY_IF_NEEDED
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(meta={self.table.meta}, rows={len(self.table)})"
        )


# Here we define some utility functions needed to build the piece-wise 5-layer
# model.


# pylint: disable=invalid-name,unused-argument
def _exponential(h, a, b, c):
    """Exponential atmosphere"""
    return a + b * np.exp(-h / c)


def _inv_exponential(T, a, b, c):
    "Inverse function for exponential atmosphere"
    return -c * np.log((T - a) / b)


def _d_exponential(h, a, b, c):
    """Derivative of exponential atmosphere"""
    return -b / c * np.exp(-h / c)


def _linear(h, a, b, c):
    """Linear atmosphere"""
    return np.where(h < a * c / b, a - b * h / c, 0)


def _inv_linear(T, a, b, c):
    "Inverse function for linear atmosphere"
    return np.where(T > 0, -c / b * (T - a), np.inf)


def _d_linear(h, a, b, c):
    """Derivative of linear atmosphere"""
    return -b / c


def _nan_func(x, unit):
    return np.nan * unit


class FiveLayerAtmosphereDensityProfile(AtmosphereDensityProfile):
    r"""
    CORSIKA 5-layer atmosphere model

    Layers 1-4  are modeled with:

    .. math:: T(h) = a_i + b_i \exp{-h/c_i}

    Layer 5 is modeled with:

    .. math:: T(h) = a_5 - b_5 \frac{h}{c_5}

    Parameters
    ----------
    table
        Five rows in order of increasing layer boundary altitude. Supply ``height`` and
        ``c`` as lengths, and ``a`` and ``b`` as mass per unit area.

    References
    ----------
    [corsika-user] D. Heck and T. Pierog, "Extensive Air Shower Simulation with CORSIKA:
        A User’s Guide", 2021, Appendix F
    """

    def __init__(self, table: Table) -> None:
        self.table = QTable(table, copy=False)

        param_a = self.table["a"].to(GRAMMAGE_UNIT)
        param_b = self.table["b"].to(GRAMMAGE_UNIT)
        param_c = self.table["c"].to(u.km)

        # build list of column density functions and their derivatives:
        self._funcs = [
            partial(f, a=param_a[i], b=param_b[i], c=param_c[i])
            for i, f in enumerate([_exponential] * 4 + [_linear])
        ]
        self._funcs.insert(0, partial(_nan_func, unit=GRAMMAGE_UNIT))
        self._inv_funcs = [
            partial(f, a=param_a[4 - i], b=param_b[4 - i], c=param_c[4 - i])
            for i, f in enumerate([_inv_linear] + 4 * [_inv_exponential])
        ]
        self._inv_funcs.append(partial(_nan_func, unit=u.m))
        self._d_funcs = [
            partial(f, a=param_a[i], b=param_b[i], c=param_c[i])
            for i, f in enumerate([_d_exponential] * 4 + [_d_linear])
        ]
        self._d_funcs.insert(0, partial(_nan_func, unit=DENSITY_UNIT))

    @classmethod
    def from_array(cls, array: np.ndarray, metadata: dict | None = None) -> Self:
        """Construct from a 5x5 array as provided by eventio

        Parameters
        ----------
        array
            CORSIKA parameters of shape ``(5, 5)`` in ascending layer order. Columns are
            height in cm, a and b in g/cm², c in cm, and 1/c in inverse cm.
        metadata
            Metadata to attach to the profile table. The constructor sets the format
            type and version.
        """
        if metadata is None:
            metadata = {}

        if array.shape != (5, 5):
            raise ValueError("expected ndarray with shape (5,5)")

        table = QTable(
            array,
            names=["height", "a", "b", "c", "1/c"],
            units=["cm", "g/cm2", "g/cm2", "cm", "cm-1"],
            meta=metadata,
        )

        table.meta.update(
            dict(
                TAB_VER=1,
                TAB_TYPE="ctapipe.atmosphere.FiveLayerAtmosphereDensityProfile",
            )
        )
        return cls(table)

    @override
    @u.quantity_input(height=u.m)
    def __call__(self, height: u.Quantity) -> u.Quantity:
        which_func = np.digitize(height, self.table["height"])
        condlist = [which_func == i for i in range(6)]
        return u.Quantity(
            -1
            * np.piecewise(
                height,
                condlist=condlist,
                funclist=self._d_funcs,
            )
        ).to(DENSITY_UNIT)

    @override
    @u.quantity_input(height=u.m)
    def integral(self, height: u.Quantity) -> u.Quantity:
        which_func = np.digitize(height, self.table["height"])
        condlist = [which_func == i for i in range(6)]
        return u.Quantity(
            np.piecewise(
                x=height,
                condlist=condlist,
                funclist=self._funcs,
            )
        ).to(GRAMMAGE_UNIT)

    @override
    @u.quantity_input(overburden=u.g / (u.cm * u.cm))
    def height_from_overburden(self, overburden: u.Quantity) -> u.Quantity:
        overburdens_at_heights = np.flip(self.integral(self.table["height"].to(u.km)))
        which_func = np.digitize(overburden, overburdens_at_heights)
        condlist = [which_func == i for i in range(6)]
        return u.Quantity(
            np.piecewise(
                x=overburden,
                condlist=condlist,
                funclist=self._inv_funcs,
            )
        ).to(u.km)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(meta={self.table.meta}, rows={len(self.table)})"
        )
