"""Module containing classes related to event loading and preprocessing"""

from enum import Enum, auto
from functools import partial

from astropy import units as u
from astropy.coordinates import angular_separation

from ..coordinates import altaz_to_icrs, altaz_to_nominal
from ..core import (
    Component,
    FeatureGenerator,
    QualityQuery,
    ToolConfigurationError,
    traits,
)

__all__ = ["EventPreprocessor"]


from typing import TYPE_CHECKING, Any, Callable

from astropy.table import Table
from traitlets.config import Config

if TYPE_CHECKING:
    from ctapipe.core.tool import Tool
    from ctapipe.instrument.subarray import SubarrayDescription


class FeatureSetRegistry:
    """Registry for custom feature set configurations."""

    _registry = {}

    @classmethod
    def register(cls, name: str):
        """Register a feature set configuration.

        Parameters
        ----------
        name : str
            Name under which to register a feature-set factory.

        Examples
        --------
        >>> @FeatureSetRegistry.register("my_analysis")
        ... def my_config(preprocessor):
        ...     return {
        ...         "features_to_generate": [("custom", "col_a / col_b")],
        ...         "quality_criteria": [("cut", "custom > 0.5")],
        ...         "output_features": ["event_id", "custom"]
        ...     }

        A configuration can also declare what its expressions need, which is
        checked before any features are generated: ``"requires_subarray": True``
        if the preprocessor must be given a subarray, and
        ``"required_attributes"``, the names of objects that must be passed when
        calling the preprocessor.
        """

        def decorator(func: Callable):
            cls._registry[name] = func
            return func

        return decorator

    @classmethod
    def get(cls, name: str):
        """Get a registered configuration function.

        Parameters
        ----------
        name : str
            Name of the registered feature set to look up.
        """
        return cls._registry.get(name)

    @classmethod
    def list_available(cls):
        """List all registered feature set names."""
        return list(cls._registry.keys())


@FeatureSetRegistry.register("dl2_irf")
def _dl2_irf_config(preprocessor):
    """Built-in configuration for DL2 IRF generation."""
    return {
        "features_to_generate": [
            ("reco_energy", f"{preprocessor.energy_reconstructor}_energy"),
            ("reco_alt", f"{preprocessor.geometry_reconstructor}_alt"),
            ("reco_az", f"{preprocessor.geometry_reconstructor}_az"),
            ("gh_score", f"{preprocessor.gammaness_reconstructor}_prediction"),
            ("theta", "angular_separation(reco_az, reco_alt, true_az, true_alt)"),
            (
                "reco_fov_coord",
                "altaz_to_nominal(reco_az, reco_alt, subarray_pointing_lon, subarray_pointing_lat)",
            ),
            (
                "reco_fov_lon",
                "reco_fov_coord.fov_lon",
            ),  # note: GADF IRFs use the negative of this
            ("reco_fov_lat", "reco_fov_coord.fov_lat"),
            (
                "true_fov_coord",
                "altaz_to_nominal(true_az, true_alt, subarray_pointing_lon, subarray_pointing_lat)",
            ),
            (
                "true_fov_lon",
                "true_fov_coord.fov_lon",
            ),  # note: GADF IRFs use the negative of this
            ("true_fov_lat", "true_fov_coord.fov_lat"),
            (
                "true_fov_offset",
                "angular_separation(true_fov_lon, true_fov_lat, 0*u.deg, 0*u.deg)",
            ),
            (
                "reco_fov_offset",
                "angular_separation(reco_fov_lon, reco_fov_lat, 0*u.deg, 0*u.deg)",
            ),
            (
                "multiplicity",
                f"np.count_nonzero({preprocessor.gammaness_reconstructor}_telescopes,axis=1)",
            ),
        ],
        "quality_criteria": [
            ("Valid geometry", f"{preprocessor.geometry_reconstructor}_is_valid"),
            ("valid energy", f"{preprocessor.energy_reconstructor}_is_valid"),
            ("valid gammaness", f"{preprocessor.gammaness_reconstructor}_is_valid"),
            ("sufficient multiplicity", "multiplicity >= 4"),
        ],
        "output_features": [
            "event_id",
            "obs_id",
            "reco_energy",
            "reco_alt",
            "reco_az",
            "gh_score",
            "true_energy",
            "true_alt",
            "true_az",
            "true_fov_offset",
            "reco_fov_offset",
            "theta",
            "reco_fov_lat",
            "true_fov_lat",
            "reco_fov_lon",
            "true_fov_lon",
            "multiplicity",
        ],
    }


@FeatureSetRegistry.register("dl2_to_dl3")
def _dl2_to_dl3_config(preprocessor: "EventPreprocessor"):
    """
    Creates a DL3/Event table that conforms to GADF/VODF column naming and dtypes.

    TIME is the exception: it stays a `~astropy.time.Time` column, to be converted
    when writing the file, along with the corresponding time headers.
    """
    geometry = preprocessor.geometry_reconstructor
    energy = f"{preprocessor.energy_reconstructor}_energy"
    gammaness = f"{preprocessor.gammaness_reconstructor}_prediction"

    # derived values use the input columns, so only the output is reduced to float32
    return {
        "requires_subarray": True,
        "required_attributes": ["gammaness_cut_function", "multiplicity_cut_function"],
        "features_to_generate": [
            ("EVENT_ID", "event_id"),
            ("TIME", "time"),
            ("ALT", f"{geometry}_alt.astype(np.float32)"),
            ("AZ", f"{geometry}_az.astype(np.float32)"),
            (
                "_reco_fov_coord",
                f"altaz_to_nominal({geometry}_az, {geometry}_alt, subarray_pointing_lon, subarray_pointing_lat)",
            ),
            # GADF defines (DETX, DETY) as (FOV_ALTAZ_LON, FOV_ALTAZ_LAT), where the
            # longitude increases with decreasing azimuth, the opposite of fov_lon
            ("DETX", "(-_reco_fov_coord.fov_lon).astype(np.float32)"),
            ("DETY", "_reco_fov_coord.fov_lat.astype(np.float32)"),
            (
                "_reco_icrs_coord",
                f"altaz_to_icrs({geometry}_az, {geometry}_alt, TIME, subarray.reference_location)",
            ),
            ("RA", "_reco_icrs_coord.ra.astype(np.float32)"),
            ("DEC", "_reco_icrs_coord.dec.astype(np.float32)"),
            ("ENERGY", f"{energy}.astype(np.float32)"),
            ("GAMMANESS", f"{gammaness}.astype(np.float32)"),
            (
                "MULTIP",
                f"subarray.multiplicity({geometry}_telescopes).astype(np.int16)",
            ),
            ("HMAX", f"{geometry}_h_max.astype(np.float32)"),
            ("_passed_gh", f"gammaness_cut_function({gammaness}, {energy})"),
            ("_passed_multip", f"multiplicity_cut_function(MULTIP, {energy})"),
        ],
        "quality_criteria": [
            ("VALID_RECO", f"{preprocessor.geometry_reconstructor}_is_valid"),
            ("VALID_ENERGY", f"{preprocessor.energy_reconstructor}_is_valid"),
            ("VALID_GAMMANESS", f"{preprocessor.gammaness_reconstructor}_is_valid"),
            ("PASSED_GH", "_passed_gh"),
            ("PASSED_MULTIP", "_passed_multip"),
        ],
        "output_features": [
            "EVENT_ID",
            "TIME",
            "RA",
            "DEC",
            "ENERGY",
            "ALT",
            "AZ",
            "DETX",
            "DETY",
            "GAMMANESS",
            "MULTIP",
            "HMAX",
        ],
    }


class EventPreprocessorMode(Enum):
    """Mode of output of EventPreprocessor."""

    DROP = auto()  #: drop events that do not pass
    MARK = auto()  #: only mark events as not passing, adding boolean columns


class EventPreprocessor(Component):
    """
    Selects or generates features and filters tables of events.

    In normal use, one only has to specify the ``feature_set`` option, which
    will generate features supports standard use cases. For advanced usage, you
    can set ``feature_set=custom`` and pass in a configured
    `~ctapipe.core.FeatureGenerator` and set the ``features`` property of this
    class with the columns you to retain in the output table.

    In the `~ctapipe.core.FeatureGenerator` used internally, you have access to
    several additional functions useful for DL2 processing:

    - `~astropy.coordinates.angular_separation`
    - `~ctapipe.coordinates.altaz_to_nominal`

    Parameters
    ----------
    config
        Configuration to use when no parent is provided.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    subarray
        Subarray available to feature expressions. Required for DL2-to-DL3
        processing, which uses the reference location for sky coordinates and
        the telescope layout to compute multiplicity.
    **kwargs
        Trait values that override the configuration. Set ``feature_set`` to choose a
        registered feature set or to use a custom list of output features.
    """

    mode = traits.UseEnum(
        EventPreprocessorMode,
        default_value=EventPreprocessorMode.DROP,
        help=(
            "If 'DROP', removes events that do not pass quality cuts. "
            "If 'MARK', generates a new boolean column for each quality criteria "
            "and one for their combination (see QualityQuery.passed_all_column_name), "
            "but keeps all events."
        ),
    ).tag(config=True)

    energy_reconstructor = traits.Unicode(
        default_value="RandomForestRegressor",
        help="Prefix of the reco `_energy` column",
    ).tag(config=True)

    geometry_reconstructor = traits.Unicode(
        default_value="HillasReconstructor",
        help="Prefix of the `_alt` and `_az` reco geometry columns",
    ).tag(config=True)

    gammaness_reconstructor = traits.Unicode(
        default_value="RandomForestClassifier",
        help="Prefix of the classifier `_prediction` column",
    ).tag(config=True)

    feature_set = traits.CaselessStrEnum(
        ["custom"] + FeatureSetRegistry.list_available(),
        default_value="custom",
        help=(
            "Set up the FeatureGenerator.features, output features, and quality criteria "
            "based on standard use cases."
            "Specify 'custom' if you want to set your own in your config file. If this is set to "
            "any value other than 'custom', the feature properties of the configuration "
            "file you pass in will be overridden."
        ),
    ).tag(config=True)

    features = traits.List(
        traits.Unicode(),
        help=(
            "Features (columns) to retain in the output.  "
            "These can include columns generated by the FeatureGenerator. "
            "If you set these, make sure feature_set=custom."
        ),
    ).tag(config=True)

    interpolation_time_resolution = traits.AstroQuantity(
        help=(
            "Time resolution to use for interpolation observation times when converting from "
            "altaz to ICRS. At around 5 minutes, the performance increase is significant for "
            "large numbers of events and within the needed precision."
        ),
        default_value=u.Quantity(5 * u.minute),
        physical_type=u.physical.time,
    ).tag(config=True)

    def __init__(
        self,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        subarray: "SubarrayDescription | None" = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config=config, parent=parent, **kwargs)
        self.subarray = subarray
        self.required_attributes = []

        self.altaz_to_icrs = partial(
            altaz_to_icrs, resolution=self.interpolation_time_resolution
        )

        if self.feature_set == "custom":
            self.feature_generator = FeatureGenerator(parent=self)
            self.quality_query = QualityQuery(parent=self)
        else:  # use a pre-registered feature set
            feature_set = FeatureSetRegistry.get(self.feature_set)(self)
            if feature_set.get("requires_subarray") and subarray is None:
                raise ToolConfigurationError(
                    f"EventPreprocessor with feature_set={self.feature_set} "
                    "requires a subarray, but none was given."
                )
            self.required_attributes = feature_set.get("required_attributes", [])
            self.feature_generator = FeatureGenerator(
                parent=self, features=feature_set["features_to_generate"]
            )
            self.quality_query = QualityQuery(
                parent=self, quality_criteria=feature_set["quality_criteria"]
            )
            self.features = feature_set["output_features"]
        # sanity checks:
        if len(self.features) == 0:
            raise ToolConfigurationError(
                "DL2EventPreprocessor has no output features configured."
                "You have set `feature_set=custom`, but did not provide the list "
                "of features in the configuration (DL2EventPreprocessor.features)."
            )

    def __call__(self, table: Table, **other_attributes: Any) -> Table:
        """
        Return new table with only the columns in features.

        Parameters
        ----------
        table
           Table to process
        **other_attributes
           Other functions or objects that the FeatureGenerator should have
           access to, in addition to the default ones. The ``dl2_to_dl3`` feature
           set requires ``gammaness_cut_function(gammaness, energy)`` and
           ``multiplicity_cut_function(multiplicity, energy)``.

        Notes
        -----
        Features are generated for all events before any quality criteria are
        applied, so these cut functions also receive events with failed
        reconstructions. They must accept NaN gammaness and energy values and
        should return ``False`` for those events.

        Raises
        ------
        TypeError
            If an object required by the feature set is not given.
        """
        missing = [n for n in self.required_attributes if n not in other_attributes]
        if missing:
            raise TypeError(
                f"EventPreprocessor with feature_set={self.feature_set} requires "
                f"these keyword arguments, but they were not given: {missing}"
            )

        # generate new features, which includes renaming columns:
        generated = self.feature_generator(
            table,
            angular_separation=angular_separation,
            altaz_to_nominal=altaz_to_nominal,
            altaz_to_icrs=self.altaz_to_icrs,
            subarray=self.subarray,
            **other_attributes,
        )

        # apply event selection on the resulting table

        if self.mode == EventPreprocessorMode.DROP:
            # return only the columns specified in `self.features`, and rows in
            # `selected_mask`
            selected_mask = self.quality_query.get_table_mask(generated)
            return generated[self.features][selected_mask]
        elif self.mode == EventPreprocessorMode.MARK:
            query = self.quality_query
            generated = query.add_table_mask_columns(generated)
            return generated[
                self.features + query.criteria_names + [query.passed_all_column_name]
            ]
        else:
            raise ValueError("Unsupported mode: {self.mode}")
