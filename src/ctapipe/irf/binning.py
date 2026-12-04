"""Collection of binning related functionality for the irf tools"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np
from traitlets.config import Config

from ..compat import COPY_IF_NEEDED
from ..core import Component
from ..core.traits import AstroQuantity, Int

if TYPE_CHECKING:
    from ctapipe.core.tool import Tool

__all__ = [
    "ResultValidRange",
    "check_bins_in_range",
    "make_bins_per_decade",
    "DefaultTrueEnergyBins",
    "DefaultRecoEnergyBins",
    "DefaultFoVOffsetBins",
    "DefaultFoVPhiBins",
]

logger = logging.getLogger(__name__)


def check_bins_in_range(
    bins: u.Quantity,
    valid_range: "ResultValidRange",
    source: str = "result",
    raise_error: bool = True,
) -> None:
    """
    Warn or raise an error when bin edges lie outside the valid range.

    Parameters
    ----------
    bins
        The bins to be checked.
    valid_range
        Range for which bins are valid.
        E.g. the range in which G/H cuts are calculated.
    source
        Description of which bins are being checked to give useful
        warnings/ error messages.
    raise_error
        Whether to raise an error (True) or give a warning (False) if
        ``bins`` exceed ``valid_range``.
    """
    low = bins >= valid_range.min
    hig = bins <= valid_range.max

    if not all(low & hig):
        with np.printoptions(edgeitems=2, threshold=6, precision=4):
            bins = np.array2string(bins)
            min_val = np.array2string(valid_range.min)
            max_val = np.array2string(valid_range.max)
            if raise_error:
                raise ValueError(
                    f"Valid range for {source} is {min_val} to {max_val}, got {bins}"
                )
            else:
                logger.warning(
                    f"Valid range for {source} is {min_val} to {max_val}, got {bins}",
                )


@u.quantity_input(e_min=u.TeV, e_max=u.TeV)
def make_bins_per_decade(
    e_min: u.Quantity, e_max: u.Quantity, n_bins_per_decade: int = 5
) -> u.Quantity:
    """
    Create logarithmic energy bins with the specified outer edges.

    The bins use the exact ``e_min`` and ``e_max`` limits and have at least
    ``n_bins_per_decade`` bins per decade. Use `pyirf.binning.create_bins_per_decade`
    for exactly that bin density.

    The number of bins is calculated as
    ``n_bins = ceil((log10(e_max) - log10(e_min)) * n_bins_per_decade)``.

    Parameters
    ----------
    e_min
        Minimum energy, inclusive
    e_max
        Maximum energy, inclusive
    n_bins_per_decade
        Minimum number of bins per decade

    Returns
    -------
    bins: u.Quantity[energy]
        The created bin array, will have units of ``e_min``
    """
    unit = e_min.unit
    log_lower = np.log10(e_min.to_value(unit))
    log_upper = np.log10(e_max.to_value(unit))

    n_bins = int(np.ceil((log_upper - log_lower) * n_bins_per_decade))

    return u.Quantity(
        np.logspace(log_lower, log_upper, n_bins + 1), unit, copy=COPY_IF_NEEDED
    )


@dataclass
class ResultValidRange:
    """Store inclusive bounds for the validity of an analysis result.

    The limits are quantities, for example energy bounds for a set of
    selection cuts. Use them to check whether requested bin edges are
    within the range covered by the result.
    """

    min: u.Quantity
    max: u.Quantity


class DefaultTrueEnergyBins(Component):
    """Base class for creating irfs or benchmarks binned in true energy.

    Parameters
    ----------
    config
        Configuration to use when no parent is provided.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    **kwargs
        Trait values that override the configuration. Set ``true_energy_min``,
        ``true_energy_max``, and ``true_energy_n_bins_per_decade`` to control the bin
        edges.
    """

    true_energy_min = AstroQuantity(
        help="Minimum value for True Energy bins",
        default_value=u.Quantity(0.015, u.TeV),
        physical_type=u.physical.energy,
    ).tag(config=True)

    true_energy_max = AstroQuantity(
        help="Maximum value for True Energy bins",
        default_value=u.Quantity(150, u.TeV),
        physical_type=u.physical.energy,
    ).tag(config=True)

    true_energy_n_bins_per_decade = Int(
        help="Number of bins per decade for True Energy bins",
        default_value=10,
    ).tag(config=True)

    def __init__(
        self,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config=config, parent=parent, **kwargs)
        self.true_energy_bins = make_bins_per_decade(
            self.true_energy_min.to(u.TeV),
            self.true_energy_max.to(u.TeV),
            self.true_energy_n_bins_per_decade,
        )


class DefaultRecoEnergyBins(Component):
    """Base class for creating irfs or benchmarks binned in reconstructed energy.

    Parameters
    ----------
    config
        Configuration to use when no parent is provided.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    **kwargs
        Trait values that override the configuration. Set ``reco_energy_min``,
        ``reco_energy_max``, and ``reco_energy_n_bins_per_decade`` to control the bin
        edges.
    """

    reco_energy_min = AstroQuantity(
        help="Minimum value for Reco Energy bins",
        default_value=u.Quantity(0.015, u.TeV),
        physical_type=u.physical.energy,
    ).tag(config=True)

    reco_energy_max = AstroQuantity(
        help="Maximum value for Reco Energy bins",
        default_value=u.Quantity(150, u.TeV),
        physical_type=u.physical.energy,
    ).tag(config=True)

    reco_energy_n_bins_per_decade = Int(
        help="Number of bins per decade for Reco Energy bins",
        default_value=5,
    ).tag(config=True)

    def __init__(
        self,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config=config, parent=parent, **kwargs)
        self.reco_energy_bins = make_bins_per_decade(
            self.reco_energy_min.to(u.TeV),
            self.reco_energy_max.to(u.TeV),
            self.reco_energy_n_bins_per_decade,
        )


class DefaultFoVOffsetBins(Component):
    """Base class for creating radially symmetric irfs or benchmarks."""

    fov_offset_min = AstroQuantity(
        help="Minimum value for FoV Offset bins",
        default_value=u.Quantity(0, u.deg),
        physical_type=u.physical.angle,
    ).tag(config=True)

    fov_offset_max = AstroQuantity(
        help="Maximum value for FoV offset bins",
        default_value=u.Quantity(5, u.deg),
        physical_type=u.physical.angle,
    ).tag(config=True)

    fov_offset_n_bins = Int(
        help="Number of FoV offset bins",
        default_value=1,
    ).tag(config=True)

    @property
    def fov_offset_bins(self) -> u.Quantity:
        """Return evenly spaced field-of-view offset bin edges in degrees."""
        return u.Quantity(
            np.linspace(
                self.fov_offset_min.to_value(u.deg),
                self.fov_offset_max.to_value(u.deg),
                self.fov_offset_n_bins + 1,
            ),
            u.deg,
        )


class DefaultFoVPhiBins(Component):
    """
    Base class for creating IRFs with phi dependence.

    The range is always assumed to be (0, 360) deg.
    """

    fov_phi_n_bins = Int(
        help="Number of FoV offset bins",
        default_value=4,
    ).tag(config=True)

    @property
    def fov_phi_bins(self) -> u.Quantity:
        """Return uniform field-of-view azimuth bin edges from 0 to 360 degrees."""
        return u.Quantity(
            np.linspace(
                0.0 * u.deg,
                360.0 * u.deg,
                self.fov_phi_n_bins + 1,
            ),
            u.deg,
        )
