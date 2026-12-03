from abc import abstractmethod

import astropy.units as u
import numpy as np
from astropy.coordinates import (
    AltAz,
    CartesianRepresentation,
    SkyCoord,
    SphericalRepresentation,
)
from astropy.table import Table
from traitlets import UseEnum, default

from ctapipe.containers import ImageParametersContainer
from ctapipe.coordinates import NominalFrame, TelescopeFrame
from ctapipe.core import Component
from ctapipe.core.traits import (
    AstroQuantity,
    Bool,
    CaselessStrEnum,
    Integer,
    TraitError,
    Unicode,
)
from ctapipe.reco.reconstructor import ReconstructionProperty

from ..compat import COPY_IF_NEEDED
from ..containers import (
    ParticleClassificationContainer,
    ReconstructedEnergyContainer,
    ReconstructedGeometryContainer,
    SubarrayDL2Container,
    SubarrayEventContainer,
)
from .disp import get_tel_pointing
from .preprocessing import telescope_to_horizontal
from .reconstructor import StereoQualityQuery, StereoTableQualityQuery
from .telescope_event_handling import (
    calc_combs_min_distances,
    calc_fov_lon_lat,
    check_ang_diff,
    create_combs_array,
    fill_lower_multiplicities,
    get_combinations,
    get_index_combs,
    get_subarray_index,
    valid_tels_of_multi,
    weighted_mean_std_ufunc,
)
from .utils import add_defaults_and_meta

_containers = {
    ReconstructionProperty.ENERGY: ReconstructedEnergyContainer,
    ReconstructionProperty.PARTICLE_TYPE: ParticleClassificationContainer,
    ReconstructionProperty.GEOMETRY: ReconstructedGeometryContainer,
}

__all__ = [
    "StereoCombiner",
    "StereoMeanCombiner",
    "StereoDispCombiner",
]


class StereoCombiner(Component):
    """
    Base class for algorithms combining telescope-wise predictions
    to common predictions.

    A StereoCombiner defines the interface for transforming per-telescope
    DL2 predictions (energy, direction, particle type) into a unified
    stereo estimate. Subclasses implement the actual combination strategy.

    Two usage modes are supported:

    1. **Event-wise combination** via :meth:`__call__`
       Reads DL1 parameters and mono DL2 predictions from the telescope events
       in a :class:`~ctapipe.containers.SubarrayEventContainer` and writes the
       stereo prediction to the corresponding field in ``event.dl2``.

    2. **Table-wise combination** via :meth:`predict_table`
       Takes a table of DL2 mono predictions (one row per telescope-event)
       and constructs an output table with one row per subarray event containing
       the stereo predictions.

    Subclasses must implement both methods, as well as any additional logic
    required for combining the chosen :class:`~ctapipe.reco.ReconstructionProperty`.

    The built-in combiners select valid mono predictions and apply configurable
    DL1 quality cuts before weighting. Configure ``StereoQualityQuery`` for
    event containers and ``StereoTableQualityQuery`` for tables.
    """

    classes = [StereoQualityQuery, StereoTableQualityQuery]

    weights = CaselessStrEnum(
        [
            "none",
            "intensity",
            "aspect-weighted-intensity",
            "containment-weighted-intensity",
        ],
        default_value="none",
        help=(
            "Weighting scheme used to combine telescope-wise mono predictions:\n\n"
            "- ``none``: All telescopes contribute equally (unweighted mean).\n"
            "- ``intensity``: Contributions are weighted by the image intensity, "
            "giving higher weight to brighter images.\n"
            "- ``aspect-weighted-intensity``: Contributions are weighted by the "
            "image intensity multiplied by the image aspect ratio (length/width), "
            "favoring bright and well-elongated images.\n"
            "- ``containment-weighted-intensity``: down-weights truncated (leaky)"
            " images via ``(intensity * (1 - width / length))**2 *"
            " (1 - leakage_intensity_width_2)**4`` and is the most robust option"
            " at high energies where image truncation dominates.\n\n"
            "The selected weighting is applied consistently to all supported "
            "reconstruction properties (e.g. geometry, energy, particle type)."
        ),
    ).tag(config=True)

    prefix = Unicode(
        default_value="",
        help="Prefix to be added to the output container / column names.",
    ).tag(config=True)

    property = UseEnum(
        ReconstructionProperty,
        help=(
            "Reconstruction property to be combined (e.g. ENERGY, GEOMETRY, "
            "PARTICLE_TYPE). Subclasses may support only a subset."
        ),
    ).tag(config=True)

    #: Reconstruction properties supported by the combiner subclass.
    supported_properties: tuple[ReconstructionProperty, ...] = ()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.property not in self.supported_properties:
            raise NotImplementedError(
                f"Combination of {self.property} not implemented in "
                f"{type(self).__name__}."
            )

        self.quality_query = StereoQualityQuery(parent=self)
        self.table_quality_query = StereoTableQualityQuery(parent=self)

    def _passes_quality_cuts(self, parameters: ImageParametersContainer) -> bool:
        # Backwards compatibility for saved combiners that predate quality_query.
        if not hasattr(self, "quality_query"):
            self.quality_query = StereoQualityQuery(parent=self)
        return all(self.quality_query(parameters=parameters))

    def _get_table_valid_mask(self, mono_predictions: Table) -> np.ndarray:
        # Backwards compatibility for saved combiners without a table query.
        if not hasattr(self, "table_quality_query"):
            self.table_quality_query = StereoTableQualityQuery(parent=self)

        valid = np.array(mono_predictions[f"{self.prefix}_tel_is_valid"], copy=True)
        if np.any(valid):
            valid[valid] = self.table_quality_query.get_table_mask(
                mono_predictions[valid]
            )
        return valid

    def _calculate_weights(self, data):
        """Compute telescope weights from the selected scheme's DL1 parameters."""
        if data is None and self.weights != "none":
            raise ValueError("No parameters for weighting available")
        if data is not None and not isinstance(data, (ImageParametersContainer, Table)):
            raise TypeError(
                "DL1 data needs to be provided as an ImageParametersContainer "
                "or astropy.table.Table."
            )
        if self.weights == "none":
            return np.ones(len(data)) if isinstance(data, Table) else 1

        required_parameters = {
            "intensity": ("hillas_intensity",),
            "aspect-weighted-intensity": (
                "hillas_intensity",
                "hillas_length",
                "hillas_width",
            ),
            "containment-weighted-intensity": (
                "hillas_intensity",
                "hillas_length",
                "hillas_width",
                "leakage_intensity_width_2",
            ),
        }[self.weights]

        if isinstance(data, ImageParametersContainer):
            parameters = {
                "hillas_intensity": data.hillas.intensity,
                "hillas_length": data.hillas.length,
                "hillas_width": data.hillas.width,
                "leakage_intensity_width_2": data.leakage.intensity_width_2,
            }
        else:
            parameters = self._get_weighting_columns(data, required_parameters)

        for name in required_parameters:
            if not np.all(np.isfinite(parameters[name])):
                raise ValueError(
                    f"Weighting scheme '{self.weights}' requires finite DL1 "
                    f"parameter '{name}'."
                )

        intensity = parameters["hillas_intensity"]
        if self.weights == "intensity":
            return intensity

        length = parameters["hillas_length"]
        width = parameters["hillas_width"]
        if self.weights == "aspect-weighted-intensity":
            return intensity * length / width

        elongation = 1 - width / length
        containment = 1 - parameters["leakage_intensity_width_2"]
        return (intensity * elongation) ** 2 * containment**4

    def _get_weighting_columns(self, data: Table, required_parameters):
        parameters = {}
        for name in required_parameters:
            if name not in data.colnames:
                raise KeyError(
                    f"Weighting scheme '{self.weights}' requires DL1 parameter "
                    f"'{name}', but the corresponding column is missing."
                )
            parameters[name] = data[name]
        return parameters

    @abstractmethod
    def __call__(self, event: SubarrayEventContainer) -> None:
        """
        Compute the stereo prediction for a single subarray event.

        Parameters
        ----------
        event : `~ctapipe.containers.SubarrayEventContainer`
            Subarray event containing DL1 parameters and per-telescope DL2 predictions.
            Implementations must store the stereo prediction under the configured
            ``prefix`` in the corresponding field of ``event.dl2`` (``energy``,
            ``geometry`` or ``particle_type``).

        Notes
        -----
        - This method modifies the subarray event container *in place*.
        """

    @abstractmethod
    def predict_table(self, mono_predictions: Table) -> Table:
        """
        Construct stereo predictions from a table of mono DL2 predictions.

        Parameters
        ----------
        mono_predictions : astropy.table.Table
            Table with one row per telescope event and contiguous rows for each
            ``(obs_id, event_id)``. Include ``tel_id`` and the prefixed mono DL2
            columns for the configured reconstruction property, including
            ``<prefix>_tel_is_valid``.
            Include the DL1 columns referenced by ``StereoTableQualityQuery``.
            By default these are ``hillas_intensity``, ``hillas_width`` and
            ``morphology_n_pixels``. Set its ``quality_criteria`` to an empty
            list to disable the DL1 quality cuts. Supply any additional DL1
            columns required by the configured weighting scheme.

        Returns
        -------
        stereo_table : astropy.table.Table
            A table with one row per subarray event, containing the combined
            stereo predictions.
        """


class StereoMeanCombiner(StereoCombiner):
    """
    Combine telescope-wise mono reconstructions using a (weighted) mean.

    This implementation supports combining energy, geometry, and
    particle-type predictions. The weighting scheme applied to the
    telescope-wise inputs is controlled via the ``weights`` configuration
    trait.

    If ``log_target=True`` and ``ENERGY`` is combined, the combiner computes
    the geometric mean by averaging the logarithm of the energies.

    Event-wise combination can use mono predictions without DL1 parameters
    when ``weights="none"``. In that case the DL1 quality cuts are skipped for
    those telescope events.

    See :class:`StereoCombiner` for a description of the general interface.
    """

    supported_properties = (
        ReconstructionProperty.ENERGY,
        ReconstructionProperty.GEOMETRY,
        ReconstructionProperty.PARTICLE_TYPE,
    )

    log_target = Bool(
        False,
        help="If true, calculate exp(mean(log(values))).",
    ).tag(config=True)

    def _combine_energy(self, event):
        ids = []
        values = []
        weights = []

        for tel_id, tel_event in event.tel.items():
            mono = tel_event.dl2.energy[self.prefix]
            if not mono.is_valid:
                continue

            dl1_params = None if tel_event.dl1 is None else tel_event.dl1.parameters
            if dl1_params is not None and not self._passes_quality_cuts(dl1_params):
                continue

            values.append(mono.energy.to_value(u.TeV))
            weights.append(self._calculate_weights(dl1_params))
            ids.append(tel_id)

        if len(values) > 0:
            weights = np.array(weights, dtype=np.float64)
            weights /= weights.max()

            if self.log_target:
                values = np.log(values)

            mean = np.average(values, weights=weights)
            std = np.sqrt(np.cov(values, aweights=weights))

            if self.log_target:
                mean = np.exp(mean)
                std = np.exp(std)

            valid = True
        else:
            mean = std = np.nan
            valid = False

        event.dl2.energy[self.prefix] = ReconstructedEnergyContainer(
            energy=u.Quantity(mean, u.TeV, copy=COPY_IF_NEEDED),
            energy_uncert=u.Quantity(std, u.TeV, copy=COPY_IF_NEEDED),
            telescopes=ids,
            is_valid=valid,
            prefix=self.prefix,
        )

    def _combine_classification(self, event):
        ids = []
        values = []
        weights = []

        for tel_id, tel_event in event.tel.items():
            mono = tel_event.dl2.particle_type[self.prefix]
            if not mono.is_valid:
                continue

            dl1_params = None if tel_event.dl1 is None else tel_event.dl1.parameters
            if dl1_params is not None and not self._passes_quality_cuts(dl1_params):
                continue

            values.append(mono.prediction)
            weights.append(self._calculate_weights(dl1_params))
            ids.append(tel_id)

        if len(values) > 0:
            mean = np.average(values, weights=weights)
            valid = True
        else:
            mean = np.nan
            valid = False

        container = ParticleClassificationContainer(
            prediction=mean, telescopes=ids, is_valid=valid, prefix=self.prefix
        )
        event.dl2.particle_type[self.prefix] = container

    def _combine_altaz(self, event):
        ids = []
        alt_values = []
        az_values = []
        weights = []

        for tel_id, tel_event in event.tel.items():
            mono = tel_event.dl2.geometry[self.prefix]
            if not mono.is_valid:
                continue

            dl1_params = None if tel_event.dl1 is None else tel_event.dl1.parameters
            if dl1_params is not None and not self._passes_quality_cuts(dl1_params):
                continue

            alt_values.append(mono.alt)
            az_values.append(mono.az)
            weights.append(self._calculate_weights(dl1_params))
            ids.append(tel_id)

        if len(alt_values) > 0:  # by construction len(alt_values) == len(az_values)
            coord = AltAz(alt=alt_values, az=az_values)
            # https://en.wikipedia.org/wiki/Von_Mises%E2%80%93Fisher_distribution#Mean_direction
            mono_x, mono_y, mono_z = coord.cartesian.get_xyz()
            stereo_x = np.average(mono_x, weights=weights)
            stereo_y = np.average(mono_y, weights=weights)
            stereo_z = np.average(mono_z, weights=weights)

            mean_cartesian = CartesianRepresentation(x=stereo_x, y=stereo_y, z=stereo_z)
            mean_spherical = mean_cartesian.represent_as(SphericalRepresentation)
            mean_altaz = AltAz(mean_spherical)

            # https://en.wikipedia.org/wiki/Directional_statistics#Measures_of_location_and_spread
            r = mean_spherical.distance.to_value()
            std = np.sqrt(-2 * np.log(r))

            valid = True
        else:
            mean_altaz = AltAz(
                alt=u.Quantity(np.nan, u.deg, copy=COPY_IF_NEEDED),
                az=u.Quantity(np.nan, u.deg, copy=COPY_IF_NEEDED),
            )
            std = np.nan
            valid = False

        event.dl2.geometry[self.prefix] = ReconstructedGeometryContainer(
            alt=mean_altaz.alt,
            az=mean_altaz.az,
            ang_distance_uncert=u.Quantity(np.rad2deg(std), u.deg, copy=COPY_IF_NEEDED),
            telescopes=ids,
            is_valid=valid,
            prefix=self.prefix,
        )

    def __call__(self, event: SubarrayEventContainer) -> None:
        """
        Implement :meth:`StereoCombiner.__call__` using a weighted mean
        combination of the configured reconstruction property.
        """
        if event.dl2 is None:
            event.dl2 = SubarrayDL2Container()

        if self.property is ReconstructionProperty.ENERGY:
            self._combine_energy(event)

        elif self.property is ReconstructionProperty.PARTICLE_TYPE:
            self._combine_classification(event)

        elif self.property is ReconstructionProperty.GEOMETRY:
            self._combine_altaz(event)

    def predict_table(self, mono_predictions: Table) -> Table:
        """
        Compute the weighted mean prediction for each subarray event.

        Only valid mono predictions that pass the table quality cuts enter
        the mean. Subarray events without any selected telescope predictions
        remain in the output with an invalid stereo prediction.

        See :meth:`StereoCombiner.predict_table` for the general
        input/output conventions.
        """

        prefix = f"{self.prefix}_tel"
        valid = self._get_table_valid_mask(mono_predictions)

        idx = get_subarray_index(mono_predictions)
        n_array_events = len(idx.obs_id)
        stereo_table = Table({"obs_id": idx.obs_id, "event_id": idx.event_id})
        # copy metadata
        for colname in ("obs_id", "event_id"):
            stereo_table[colname].description = mono_predictions[colname].description

        weights = self._calculate_weights(mono_predictions[valid])

        if self.property is ReconstructionProperty.PARTICLE_TYPE:
            if np.count_nonzero(valid) > 0:
                stereo_predictions, _ = weighted_mean_std_ufunc(
                    mono_predictions[f"{prefix}_prediction"],
                    valid,
                    idx.subarray_event_index,
                    idx.multiplicity,
                    weights=weights,
                )
            else:
                stereo_predictions = np.full(n_array_events, np.nan)

            stereo_table[f"{self.prefix}_prediction"] = stereo_predictions
            stereo_table[f"{self.prefix}_is_valid"] = np.isfinite(stereo_predictions)
            stereo_table[f"{self.prefix}_goodness_of_fit"] = np.nan

        elif self.property is ReconstructionProperty.ENERGY:
            if np.count_nonzero(valid) > 0:
                mono_energies = mono_predictions[f"{prefix}_energy"].quantity.to_value(
                    u.TeV
                )
                if self.log_target:
                    mono_energies = np.log(mono_energies)

                stereo_energy, std = weighted_mean_std_ufunc(
                    mono_energies,
                    valid,
                    idx.subarray_event_index,
                    idx.multiplicity,
                    weights=weights,
                )
                if self.log_target:
                    stereo_energy = np.exp(stereo_energy)
                    std = np.exp(std)
            else:
                stereo_energy = np.full(n_array_events, np.nan)
                std = np.full(n_array_events, np.nan)

            stereo_table[f"{self.prefix}_energy"] = u.Quantity(
                stereo_energy, u.TeV, copy=COPY_IF_NEEDED
            )

            stereo_table[f"{self.prefix}_energy_uncert"] = u.Quantity(
                std, u.TeV, copy=COPY_IF_NEEDED
            )
            stereo_table[f"{self.prefix}_is_valid"] = np.isfinite(stereo_energy)
            stereo_table[f"{self.prefix}_goodness_of_fit"] = np.nan

        elif self.property is ReconstructionProperty.GEOMETRY:
            if np.count_nonzero(valid) > 0:
                coord = AltAz(
                    alt=mono_predictions[f"{prefix}_alt"],
                    az=mono_predictions[f"{prefix}_az"],
                )
                # https://en.wikipedia.org/wiki/Von_Mises%E2%80%93Fisher_distribution#Mean_direction
                mono_x, mono_y, mono_z = coord.cartesian.get_xyz()

                stereo_x, _ = weighted_mean_std_ufunc(
                    mono_x,
                    valid,
                    idx.subarray_event_index,
                    idx.multiplicity,
                    weights=weights,
                )
                stereo_y, _ = weighted_mean_std_ufunc(
                    mono_y,
                    valid,
                    idx.subarray_event_index,
                    idx.multiplicity,
                    weights=weights,
                )
                stereo_z, _ = weighted_mean_std_ufunc(
                    mono_z,
                    valid,
                    idx.subarray_event_index,
                    idx.multiplicity,
                    weights=weights,
                )

                mean_cartesian = CartesianRepresentation(
                    x=stereo_x, y=stereo_y, z=stereo_z
                )
                mean_spherical = mean_cartesian.represent_as(SphericalRepresentation)
                mean_altaz = AltAz(mean_spherical)

                # https://en.wikipedia.org/wiki/Directional_statistics#Measures_of_location_and_spread
                r = mean_spherical.distance.to_value()
                std = np.sqrt(-2 * np.log(r))
            else:
                mean_altaz = AltAz(
                    alt=u.Quantity(
                        np.full(n_array_events, np.nan), u.deg, copy=COPY_IF_NEEDED
                    ),
                    az=u.Quantity(
                        np.full(n_array_events, np.nan), u.deg, copy=COPY_IF_NEEDED
                    ),
                )
                std = np.full(n_array_events, np.nan)

            stereo_table[f"{self.prefix}_alt"] = mean_altaz.alt.to(u.deg)
            stereo_table[f"{self.prefix}_az"] = mean_altaz.az.to(u.deg)

            stereo_table[f"{self.prefix}_ang_distance_uncert"] = u.Quantity(
                np.rad2deg(std), u.deg, copy=COPY_IF_NEEDED
            )

            stereo_table[f"{self.prefix}_is_valid"] = np.logical_and(
                np.isfinite(stereo_table[f"{self.prefix}_alt"]),
                np.isfinite(stereo_table[f"{self.prefix}_az"]),
            )
            stereo_table[f"{self.prefix}_goodness_of_fit"] = np.nan

        else:
            raise NotImplementedError()

        tel_ids = [[] for _ in range(n_array_events)]

        for index, tel_id in zip(
            idx.subarray_event_index[valid], mono_predictions["tel_id"][valid]
        ):
            tel_ids[index].append(tel_id)

        stereo_table[f"{self.prefix}_telescopes"] = tel_ids
        add_defaults_and_meta(stereo_table, _containers[self.property], self.prefix)
        return stereo_table


class StereoDispCombiner(StereoCombiner):
    """
    Stereo combination algorithm for DISP-based direction reconstruction.

    This combiner implements a generalized DISP stereo reconstruction based on
    Algorithm 3 of :cite:p:`hofmann-1999-comparison` and the EventDisplay
    approach, where each telescope yields two possible directions
    (DISP sign = ±1). The algorithm resolves the head–tail ambiguity by
    combining multiple telescope combinations and applying a weighted mean.

    **Algorithm overview**

    1. Select valid mono geometry predictions that pass the DL1 quality cuts.
       Exclude telescopes with zero weight. If ``n_best_tels`` is set, retain at
       most that many telescopes per subarray event, ranked by decreasing weight
       and then by increasing telescope ID.
    2. Compute both field-of-view candidates from the Hillas centroid,
       orientation angle (``psi``), and absolute DISP distance. Transform the
       candidates from each telescope frame into a common nominal frame
       centered on the subarray pointing.
    3. Form all combinations of ``n_tel_combinations`` telescopes. If at least
       two telescopes remain but fewer than ``n_tel_combinations``, form one
       combination using all of them. If ``min_ang_diff`` is set, reject every
       two-telescope combination with an axis separation below the threshold.
       Measure the separation in the nominal frame, treating parallel and
       antiparallel axes as equivalent.
    4. For each surviving combination, evaluate all DISP sign assignments.
       Select the assignment that minimizes the weighted sum of squared
       longitude and latitude residuals about the combination's weighted mean.
    5. Average the selected combination directions using the sum of their
       telescope weights as the weight of each combination. Convert the result
       to horizontal coordinates (Alt/Az).

    Events with one telescope after quality and weight selection use its mono
    direction. Events with no selected telescopes, or with all combinations
    rejected by the angular cut, are marked invalid.

    Notes
    -----
    - Only geometry (:class:`~ctapipe.reco.ReconstructionProperty.GEOMETRY`)
      is supported.
    - Setting ``n_best_tels`` requires a weighting scheme and a
      limit of at least ``n_tel_combinations``.
    - Choosing large values of ``n_tel_combinations`` together with an
      unrestricted ``n_best_tels`` can lead to a rapid increase in the number
      of telescope combinations and thus to a significantly increased
      processing time.
    """

    supported_properties = (ReconstructionProperty.GEOMETRY,)

    n_tel_combinations = Integer(
        default_value=2,
        min=2,
        help=(
            "Number of telescopes used per combination (minimum 2). Values "
            "above 5 lead to significantly increased computation time."
        ),
    ).tag(config=True)

    n_best_tels = Integer(
        default_value=None,
        min=2,
        allow_none=True,
        help=(
            "Select the best n_best_tels telescopes by weight for the combination. "
            "For equal weights, prefer lower telescope IDs. "
            "Set to None to use all valid telescopes. Requires a weighting scheme "
            "other than 'none'."
        ),
    ).tag(config=True)

    min_ang_diff = AstroQuantity(
        physical_type=u.deg,
        default_value=None,
        allow_none=True,
        help=(
            "Minimum angular separation (in degrees) between the reconstructed main "
            "shower axes of two telescopes. The cut is applied whenever the effective "
            "telescope-combination size is two. Two-telescope combinations below this "
            "threshold are excluded, as nearly parallel axes lead to problems solving "
            "the head-tail ambiguity. Combinations of three or more telescopes are not "
            "filtered based on their pairwise angular separations. Events without a "
            "remaining combination are rejected. Set to None to disable this cut."
        ),
    ).tag(config=True)

    @default("property")
    def _default_property(self):
        return ReconstructionProperty.GEOMETRY

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.min_ang_diff is not None and self.min_ang_diff < 0 * u.deg:
            raise TraitError("min_ang_diff must be non-negative")
        if self.n_best_tels is not None and self.n_tel_combinations > self.n_best_tels:
            raise TraitError(
                "n_tel_combinations must be less than or equal to n_best_tels."
            )
        if self.n_best_tels is not None and self.weights == "none":
            raise TraitError("weights must not be 'none' when n_best_tels is set.")

    def __call__(self, event: SubarrayEventContainer) -> None:
        """
        Perform DISP-based direction reconstruction for one subarray event.

        Store the resulting geometry and contributing telescope IDs in
        ``event.dl2.geometry`` under the configured prefix. Create the subarray
        DL2 container if needed.
        """

        ids, hillas_psis, fov_lon_values, fov_lat_values, weights = (
            self._collect_valid_tel_data(event)
        )

        multiplicity = len(ids)

        if multiplicity == 0:
            alt = az = u.Quantity(np.nan, u.deg)
            valid = False
        elif multiplicity == 1:
            mono_geometry = event.tel[ids[0]].dl2.geometry[self.prefix]
            alt = mono_geometry.alt
            az = mono_geometry.az
            valid = True
        else:
            stereo_fov_lon, stereo_fov_lat, valid, contributing_tel_indices = (
                self._compute_reconstructed_fov_position(
                    tel_ids=ids,
                    hillas_psis=hillas_psis,
                    fov_lon_values=fov_lon_values,
                    fov_lat_values=fov_lat_values,
                    weights=weights,
                )
            )
            ids = ids[contributing_tel_indices]

            if valid:
                alt, az = telescope_to_horizontal(
                    lon=u.Quantity(stereo_fov_lon, u.deg, copy=COPY_IF_NEEDED),
                    lat=u.Quantity(stereo_fov_lat, u.deg, copy=COPY_IF_NEEDED),
                    pointing_alt=event.monitoring.pointing.altitude,
                    pointing_az=event.monitoring.pointing.azimuth,
                )
            else:
                alt = az = u.Quantity(np.nan, u.deg)

        if event.dl2 is None:
            event.dl2 = SubarrayDL2Container()

        event.dl2.geometry[self.prefix] = ReconstructedGeometryContainer(
            alt=alt,
            az=az,
            telescopes=ids,
            is_valid=valid,
            prefix=self.prefix,
        )

    def _collect_valid_tel_data(self, event: SubarrayEventContainer):
        # Create arrays of length n_telescopes before the loop, fill them with the
        # required values and vectorize the computations after the loop, similar
        # to HillasReconstructor.initialize_arrays().
        n_telescopes = len(event.tel)
        ids = np.empty(n_telescopes, dtype=np.int64)
        hillas_fov_lons = np.empty(n_telescopes)
        hillas_fov_lats = np.empty(n_telescopes)
        hillas_psis = np.empty(n_telescopes)
        disps = np.empty(n_telescopes)
        weights = np.empty(n_telescopes)
        tel_pointing_alts = np.empty(n_telescopes)
        tel_pointing_azs = np.empty(n_telescopes)
        n_valid = 0

        # Gather the subarray pointing information for the transformation to the nominal frame
        subarray_pointing_alt = event.monitoring.pointing.altitude
        subarray_pointing_az = event.monitoring.pointing.azimuth

        for tel_id, tel_event in event.tel.items():
            dl2 = tel_event.dl2
            if dl2 is None:
                continue

            geometry = dl2.geometry.get(self.prefix)
            if geometry is None or not geometry.is_valid:
                continue

            if tel_event.dl1 is None or tel_event.dl1.parameters is None:
                raise ValueError(f"No dl1 parameters available for telescope {tel_id}")

            dl1 = tel_event.dl1.parameters
            if not self._passes_quality_cuts(dl1):
                continue

            weight = self._calculate_weights(dl1)
            # Drop zero weights before computing multiplicity and combinations.
            if weight == 0:
                continue

            disp_reco, pointing = self._get_disp_and_pointing(tel_id, tel_event, dl2)

            ids[n_valid] = tel_id
            hillas_fov_lons[n_valid] = dl1.hillas.fov_lon.to_value(u.deg)
            hillas_fov_lats[n_valid] = dl1.hillas.fov_lat.to_value(u.deg)
            hillas_psis[n_valid] = dl1.hillas.psi.to_value(u.rad)
            disps[n_valid] = disp_reco.parameter.to_value(u.deg)
            weights[n_valid] = weight

            tel_pointing_alts[n_valid] = pointing.altitude.to_value(u.rad)
            tel_pointing_azs[n_valid] = pointing.azimuth.to_value(u.rad)
            n_valid += 1

        valid = slice(0, n_valid)
        ids = ids[valid]
        hillas_fov_lons = hillas_fov_lons[valid]
        hillas_fov_lats = hillas_fov_lats[valid]
        hillas_psis = hillas_psis[valid]
        disps = disps[valid]
        weights = weights[valid]

        if n_valid == 0:
            empty_candidates = np.empty((0, 2))
            return (
                ids,
                hillas_psis * u.rad,
                empty_candidates,
                empty_candidates,
                weights,
            )

        fov_lon_values, fov_lat_values = calc_fov_lon_lat(
            hillas_fov_lons,
            hillas_fov_lats,
            hillas_psis,
            disps,
        )

        fov_lon_values, fov_lat_values = self._transform_to_nominal(
            u.Quantity(tel_pointing_alts[valid, None], u.rad, copy=COPY_IF_NEEDED),
            u.Quantity(tel_pointing_azs[valid, None], u.rad, copy=COPY_IF_NEEDED),
            subarray_pointing_alt,
            subarray_pointing_az,
            fov_lon_values,
            fov_lat_values,
        )
        hillas_psis = u.Quantity(
            np.arctan2(
                np.diff(fov_lat_values, axis=1),
                np.diff(fov_lon_values, axis=1),
            )[:, 0],
            u.rad,
            copy=COPY_IF_NEEDED,
        )

        return ids, hillas_psis, fov_lon_values, fov_lat_values, weights

    def _get_disp_and_pointing(self, tel_id, tel_event, dl2):
        disp_reco = dl2.disp.get(self.prefix)
        if disp_reco is None:
            raise RuntimeError(
                f"No valid DISP reconstruction parameter for telescope {tel_id} "
                f"with prefix {self.prefix!r}"
            )

        pointing = tel_event.monitoring.pointing
        if pointing is None:
            raise ValueError(f"No telescope pointing available for telescope {tel_id}")

        return disp_reco, pointing

    def _compute_reconstructed_fov_position(
        self,
        tel_ids: np.ndarray,
        hillas_psis,
        fov_lon_values,
        fov_lat_values,
        weights,
    ):
        """Combine FoV candidates from at least two valid telescopes."""

        multiplicity = len(tel_ids)
        n_tel_combs = min(self.n_tel_combinations, multiplicity)

        best_tels_idx = np.arange(multiplicity)
        if self.n_best_tels is not None and multiplicity > self.n_best_tels:
            # Sort telescope indices by decreasing weight, with lower telescope
            # IDs first at equal weights, then keep the first n_best_tels.
            best_tels_idx = np.lexsort((tel_ids, -weights))[: self.n_best_tels]

        index_tel_combs = get_combinations(len(best_tels_idx), n_tel_combs)

        if self.min_ang_diff is not None and n_tel_combs == 2:
            selected_psis = hillas_psis[best_tels_idx]
            keep = check_ang_diff(
                self.min_ang_diff,
                selected_psis[index_tel_combs[:, 0]],
                selected_psis[index_tel_combs[:, 1]],
            )
            index_tel_combs = index_tel_combs[keep]

            if len(index_tel_combs) == 0:
                return np.nan, np.nan, False, np.array([], dtype=np.int64)

        fov_lons, fov_lats, comb_weights = calc_combs_min_distances(
            index_tel_combs,
            np.array(fov_lon_values)[best_tels_idx],
            np.array(fov_lat_values)[best_tels_idx],
            np.array(weights)[best_tels_idx],
        )

        stereo_fov_lon = np.average(fov_lons, weights=comb_weights)
        stereo_fov_lat = np.average(fov_lats, weights=comb_weights)
        contributing_tel_indices = best_tels_idx[np.unique(index_tel_combs)]
        return stereo_fov_lon, stereo_fov_lat, True, contributing_tel_indices

    def predict_table(self, mono_predictions: Table) -> Table:
        """
        Compute DISP-based directions from a table of mono predictions.

        This is the table-wise / batch version of the DISP stereo combination.
        Each row in ``mono_predictions`` corresponds to a telescope-event.
        The function groups rows by subarray event (obs_id, event_id), performs
        DISP-based direction reconstruction for each subarray event, and returns
        one row per subarray event.

        See :meth:`StereoCombiner.predict_table` for the general
        input/output conventions.
        """
        prefix_tel = f"{self.prefix}_tel"

        self._require_disp_column(mono_predictions, prefix_tel)
        valid = self._get_table_valid_mask(mono_predictions)

        # Returns the FoV coordinates in deg as a ndarray
        fov_lon_values, fov_lat_values = calc_fov_lon_lat(
            mono_predictions["hillas_fov_lon"].quantity.to_value(u.deg),
            mono_predictions["hillas_fov_lat"].quantity.to_value(u.deg),
            mono_predictions["hillas_psi"].quantity.to_value(u.rad),
            mono_predictions[f"{prefix_tel}_parameter"].quantity.to_value(u.deg),
        )

        tel_pointing_alt, tel_pointing_az = get_tel_pointing(mono_predictions)
        subarray_pointing_alt = mono_predictions["subarray_pointing_lat"].quantity[
            :, None
        ]
        subarray_pointing_az = mono_predictions["subarray_pointing_lon"].quantity[
            :, None
        ]

        fov_lon_values, fov_lat_values = self._transform_to_nominal(
            tel_pointing_alt[:, None],
            tel_pointing_az[:, None],
            subarray_pointing_alt,
            subarray_pointing_az,
            fov_lon_values,
            fov_lat_values,
        )
        hillas_psis = u.Quantity(
            np.arctan2(
                np.diff(fov_lat_values, axis=1),
                np.diff(fov_lon_values, axis=1),
            )[:, 0],
            u.rad,
            copy=COPY_IF_NEEDED,
        )

        idx = get_subarray_index(mono_predictions)
        n_array_events = len(idx.obs_id)

        valid_weights = (
            np.asarray(self._calculate_weights(mono_predictions[valid]))
            if np.any(valid)
            else np.empty(0)
        )
        weights = np.zeros(len(valid), dtype=valid_weights.dtype)
        weights[valid] = valid_weights
        # Drop zero weights before grouping telescopes into combinations.
        valid &= weights != 0

        valid = self._apply_n_best_tels_cut(
            weights=weights[valid],
            valid=valid,
            tel_to_array_indices=idx.subarray_event_index,
            tel_ids=mono_predictions["tel_id"],
        )

        stereo_table = self._init_stereo_table(
            mono_predictions, idx.obs_id, idx.event_id
        )
        alt, az, contributing_tel_mask = self._compute_altaz_for_valid(
            mono_predictions=mono_predictions,
            valid=valid,
            tel_to_array_indices=idx.subarray_event_index,
            n_array_events=n_array_events,
            prefix_tel=prefix_tel,
            weights=weights[valid],
            fov_lon_values=fov_lon_values[valid],
            fov_lat_values=fov_lat_values[valid],
            hillas_psis=hillas_psis[valid],
        )

        stereo_table[f"{self.prefix}_alt"] = alt
        stereo_table[f"{self.prefix}_az"] = az
        stereo_table[f"{self.prefix}_is_valid"] = np.logical_and(
            np.isfinite(stereo_table[f"{self.prefix}_alt"]),
            np.isfinite(stereo_table[f"{self.prefix}_az"]),
        )
        stereo_table[f"{self.prefix}_goodness_of_fit"] = np.full(
            len(stereo_table), np.nan
        )

        stereo_table[f"{self.prefix}_telescopes"] = self._collect_telescopes_per_event(
            mono_predictions=mono_predictions,
            valid=contributing_tel_mask,
            tel_to_array_indices=idx.subarray_event_index,
            n_array_events=n_array_events,
        )

        add_defaults_and_meta(stereo_table, _containers[self.property], self.prefix)
        return stereo_table

    def _require_disp_column(self, mono_predictions: Table, prefix_tel: str) -> None:
        disp_col = f"{prefix_tel}_parameter"
        if disp_col not in mono_predictions.colnames:
            raise KeyError(
                f"Required DISP column '{disp_col}' not found in mono prediction table. "
                f"Make sure the mono events were reconstructed with the corresponding "
                f"DispReconstructor (prefix='{self.prefix}') before running "
                f"StereoDispCombiner."
            )

    def _apply_n_best_tels_cut(
        self,
        *,
        weights: np.ndarray,
        valid: np.ndarray,
        tel_to_array_indices: np.ndarray,
        tel_ids: np.ndarray,
    ) -> np.ndarray:
        if self.n_best_tels is None:
            return valid

        valid_idx = np.flatnonzero(valid)
        valid_tel_to_array_indices = tel_to_array_indices[valid]

        if valid_tel_to_array_indices.size == 0:
            return valid

        # Group telescopes by subarray event and, within each event, order them
        # from highest to lowest weight. np.lexsort uses the last key as the
        # primary key, hence the array-event index comes last. For example,
        # event indices [0, 0, 1] with weights [3, 8, 5] produce order [1, 0, 2].
        # Telescope ID is the first key, so lower IDs come first when the event
        # index and weight are both equal.
        order = np.lexsort((tel_ids[valid], -weights, valid_tel_to_array_indices))

        # Locate the start of each array event in the grouped telescope rows.
        starts = np.empty(valid_tel_to_array_indices.size, dtype=bool)
        starts[0] = True
        starts[1:] = valid_tel_to_array_indices[1:] != valid_tel_to_array_indices[:-1]

        # Expand each group start to all rows in that group. Subtracting it from
        # the row positions yields ranks 0, 1, 2, ... independently per event.
        # Since ``order`` only reorders rows within these event groups, the ranks
        # refer to telescopes sorted by decreasing weight and then increasing ID.
        start_pos = np.where(starts, np.arange(valid_tel_to_array_indices.size), 0)
        group_start = np.maximum.accumulate(start_pos)
        rank = np.arange(valid_tel_to_array_indices.size) - group_start

        # Map telescopes outside the requested rank back to the original table
        # positions and invalidate them.
        drop_n = rank >= self.n_best_tels
        if not np.any(drop_n):
            return valid

        valid[valid_idx[order[drop_n]]] = False
        return valid

    def _init_stereo_table(
        self, mono_predictions: Table, obs_ids: np.ndarray, event_ids: np.ndarray
    ) -> Table:
        stereo_table = Table({"obs_id": obs_ids, "event_id": event_ids})
        for colname in ("obs_id", "event_id"):
            stereo_table[colname].description = mono_predictions[colname].description
        return stereo_table

    def _compute_altaz_for_valid(
        self,
        mono_predictions: Table,
        valid: np.ndarray,
        tel_to_array_indices: np.ndarray,
        n_array_events: int,
        prefix_tel: str,
        weights: np.ndarray,
        fov_lon_values: np.ndarray,
        fov_lat_values: np.ndarray,
        hillas_psis: u.Quantity,
    ):
        if np.count_nonzero(valid) == 0:
            nan = u.Quantity(
                np.full(n_array_events, np.nan), u.deg, copy=COPY_IF_NEEDED
            )
            return nan, nan, valid.copy()

        valid_idx = get_subarray_index(mono_predictions[valid])
        valid_multiplicity = valid_idx.multiplicity
        fov_lon_combs_mean = np.full(len(valid_multiplicity), np.nan)
        fov_lat_combs_mean = np.full(len(valid_multiplicity), np.nan)

        if valid_multiplicity.max() >= self.n_tel_combinations:
            combs_array, combs_to_multi_indices = create_combs_array(
                valid_multiplicity.max(), self.n_tel_combinations
            )
            index_tel_combs, n_combs = get_index_combs(
                valid_multiplicity,
                combs_array,
                combs_to_multi_indices,
                self.n_tel_combinations,
            )
            combs_to_array_indices = np.repeat(
                np.arange(len(valid_multiplicity)), n_combs
            )

            contributing_tel_mask = valid.copy()
            if self.min_ang_diff is not None and self.n_tel_combinations == 2:
                keep = check_ang_diff(
                    self.min_ang_diff,
                    hillas_psis[index_tel_combs[:, 0]],
                    hillas_psis[index_tel_combs[:, 1]],
                )
                index_tel_combs = index_tel_combs[keep]
                combs_to_array_indices = combs_to_array_indices[keep]
                n_combs = np.bincount(
                    combs_to_array_indices, minlength=len(valid_multiplicity)
                )

                contributing_valid_tel_mask = (
                    valid_multiplicity[valid_idx.subarray_event_index] == 1
                )
                contributing_valid_tel_mask[index_tel_combs.ravel()] = True
                contributing_tel_mask[np.flatnonzero(valid)] = (
                    contributing_valid_tel_mask
                )

            if len(index_tel_combs) > 0:
                comb_fov_lons, comb_fov_lats, comb_weights = calc_combs_min_distances(
                    index_tel_combs,
                    fov_lon_values,
                    fov_lat_values,
                    weights,
                )

                all_valid = np.ones(len(comb_weights), dtype=bool)
                fov_lon_combs_mean, _ = weighted_mean_std_ufunc(
                    comb_fov_lons,
                    all_valid,
                    combs_to_array_indices,
                    n_combs,
                    weights=comb_weights,
                )
                fov_lat_combs_mean, _ = weighted_mean_std_ufunc(
                    comb_fov_lats,
                    all_valid,
                    combs_to_array_indices,
                    n_combs,
                    weights=comb_weights,
                )

        else:
            contributing_tel_mask = valid.copy()

        valid_tel_to_array_indices = tel_to_array_indices[valid]
        valid_array_indices = np.unique(valid_tel_to_array_indices)

        if self.n_tel_combinations >= 3:
            contributing_valid_tel_mask = fill_lower_multiplicities(
                fov_lon_combs_mean,
                fov_lat_combs_mean,
                self.n_tel_combinations,
                valid_tel_to_array_indices,
                valid_multiplicity,
                fov_lon_values,
                fov_lat_values,
                weights,
                hillas_psis=hillas_psis,
                min_ang_diff=self.min_ang_diff,
            )
            contributing_tel_mask[np.flatnonzero(valid)] &= contributing_valid_tel_mask

        fov_lon_mean = np.full(n_array_events, np.nan)
        fov_lat_mean = np.full(n_array_events, np.nan)
        fov_lon_mean[valid_array_indices] = fov_lon_combs_mean
        fov_lat_mean[valid_array_indices] = fov_lat_combs_mean

        _, indices_first_tel_in_array = np.unique(
            tel_to_array_indices, return_index=True
        )
        alt, az = telescope_to_horizontal(
            lon=u.Quantity(fov_lon_mean, u.deg, copy=COPY_IF_NEEDED),
            lat=u.Quantity(fov_lat_mean, u.deg, copy=COPY_IF_NEEDED),
            pointing_alt=u.Quantity(
                mono_predictions["subarray_pointing_lat"][indices_first_tel_in_array],
                u.deg,
                copy=COPY_IF_NEEDED,
            ),
            pointing_az=u.Quantity(
                mono_predictions["subarray_pointing_lon"][indices_first_tel_in_array],
                u.deg,
                copy=COPY_IF_NEEDED,
            ),
        )

        # Fill single telescope events from mono_predictions
        index_single_tel_events = valid_array_indices[valid_multiplicity == 1]
        if index_single_tel_events.size > 0:
            mask_single_tel_events = valid_tels_of_multi(1, valid_tel_to_array_indices)
            alt[index_single_tel_events] = mono_predictions[f"{prefix_tel}_alt"][valid][
                mask_single_tel_events
            ]
            az[index_single_tel_events] = mono_predictions[f"{prefix_tel}_az"][valid][
                mask_single_tel_events
            ]

        return alt, az, contributing_tel_mask

    @staticmethod
    def _transform_to_nominal(
        tel_pointing_alt: u.Quantity,
        tel_pointing_az: u.Quantity,
        subarray_pointing_alt: u.Quantity,
        subarray_pointing_az: u.Quantity,
        fov_lons: np.ndarray | u.Quantity,
        fov_lats: np.ndarray | u.Quantity,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Transform DISP candidates from telescope frames to a shared nominal frame.

        Parameters
        ----------
        tel_pointing_alt, tel_pointing_az : astropy.units.Quantity
            Telescope pointings defining the input frames, broadcastable with
            the candidate coordinates (e.g. shape ``(n_tel_events, 1)``).
        subarray_pointing_alt, subarray_pointing_az : astropy.units.Quantity
            Subarray pointings defining the nominal frames, broadcastable with
            the candidate coordinates.
        fov_lons, fov_lats : numpy.ndarray | astropy.units.Quantity
            DISP candidate coordinates in degrees, with two candidates per
            telescope event along the last axis.

        Returns
        -------
        nominal_lons, nominal_lats : numpy.ndarray
            Candidate longitudes and latitudes in the nominal frames, in degrees.
        """
        fov_lons = u.Quantity(fov_lons, u.deg, copy=COPY_IF_NEEDED)
        fov_lats = u.Quantity(fov_lats, u.deg, copy=COPY_IF_NEEDED)

        telescope_pointing = SkyCoord(
            alt=tel_pointing_alt,
            az=tel_pointing_az,
            frame=AltAz(),
        )
        array_pointing = SkyCoord(
            alt=subarray_pointing_alt,
            az=subarray_pointing_az,
            frame=AltAz(),
        )
        candidates = SkyCoord(
            fov_lon=fov_lons,
            fov_lat=fov_lats,
            frame=TelescopeFrame(telescope_pointing=telescope_pointing),
        ).transform_to(NominalFrame(origin=array_pointing))
        return (
            candidates.fov_lon.to_value(u.deg),
            candidates.fov_lat.to_value(u.deg),
        )

    def _collect_telescopes_per_event(
        self,
        mono_predictions: Table,
        valid: np.ndarray,
        tel_to_array_indices: np.ndarray,
        n_array_events: int,
    ):
        tel_ids = [[] for _ in range(n_array_events)]
        for index, tel_id in zip(
            tel_to_array_indices[valid], mono_predictions["tel_id"][valid]
        ):
            tel_ids[index].append(tel_id)
        return tel_ids
