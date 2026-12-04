"""
High level processing of showers.
"""

from typing import TYPE_CHECKING, Any

from traitlets.config import Config

from ctapipe.atmosphere import AtmosphereDensityProfile

from ..containers import SubarrayEventContainer
from ..core import Component, traits
from ..instrument import SubarrayDescription
from .reconstructor import Reconstructor

if TYPE_CHECKING:
    from ctapipe.core.tool import Tool


class ShowerProcessor(Component):
    """
    Run the stereo event reconstruction on the input events.

    This is mainly needed, so that the type of reconstructor can be chosen
    via the configuration system.

    This processor can apply multiple `~ctapipe.reco.Reconstructor` subclasses to
    array events in the event loop.

    This currently includes geometry reconstruction via `~ctapipe.reco.HillasReconstructor`
    or `~ctapipe.reco.HillasIntersection` and machine learning based reconstruction
    of energy and particle type via the reconstructor classes in `~ctapipe.reco`.

    Events must already contain the required inputs. These are dl1 parameters
    for the geometry reconstruction and any feature used by the machine learning
    reconstructors, be it directly as model input or as input to the feature generation.
    This may include previously made dl2 predictions,
    in which case the order of ``reconstructor_types`` is important.

    Parameters
    ----------
    subarray
        Subarray shared by the selected reconstruction components.
    atmosphere_profile
        Atmospheric density profile to pass to the reconstructors. Required when any
        selected reconstructor needs it.
    config
        Configuration to use when no parent is provided.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    **kwargs
        Trait values that override the configuration. Set ``reconstructor_types`` to
        choose the algorithms to apply.
    """

    reconstructor_types = traits.ComponentNameList(
        Reconstructor,
        default_value=["HillasReconstructor"],
        help=(
            "The stereo reconstructors to be used."
            " The reconstructors are applied in the order given,"
            " which is important if e.g. the `~ctapipe.reco.ParticleClassifier`"
            " uses the output of the `~ctapipe.reco.EnergyRegressor` as input."
        ),
    ).tag(config=True)

    def __init__(
        self,
        subarray: SubarrayDescription,
        atmosphere_profile: AtmosphereDensityProfile | None = None,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> None:
        """
        Create the configured shower reconstructors for the subarray.

        Parameters
        ----------
        subarray
            Telescope and camera descriptions supplied to each reconstructor.
        atmosphere_profile
            Density profile to pass to the reconstructors. Required if any
            selected reconstructor needs atmospheric information.
        config
            Configuration to use when no parent is provided.
        parent
            Parent from which to inherit configuration. Mutually exclusive with
            ``config``.
        **kwargs
            Trait values that override the configuration.

        Raises
        ------
        TypeError
            If a selected reconstructor needs an atmosphere profile and none is
            supplied.
        """
        super().__init__(config=config, parent=parent, **kwargs)
        self.subarray = subarray
        self.atmosphere_profile = atmosphere_profile
        self.reconstructors = [
            Reconstructor.from_name(
                reco_type,
                subarray=self.subarray,
                atmosphere_profile=atmosphere_profile,
                parent=self,
            )
            for reco_type in self.reconstructor_types
        ]

        if atmosphere_profile is None and any(
            r.needs_atmosphere_profile for r in self.reconstructors
        ):
            raise TypeError(
                "Argument 'atmosphere_profile' can not be 'None' if one of the selected "
                "reconstructors requires an atmosphere profile."
            )

    def __call__(self, event: SubarrayEventContainer) -> None:
        """
        Apply all configured stereo reconstructors to the given event.

        Parameters
        ----------
        event
            Top-level container for all event information.
        """
        for reconstructor in self.reconstructors:
            reconstructor(event)
