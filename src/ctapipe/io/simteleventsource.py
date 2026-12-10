import enum
import pathlib
import warnings
from contextlib import nullcontext
from enum import Enum, IntFlag, auto, unique
from gzip import GzipFile
from io import BufferedReader

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle, EarthLocation, SkyCoord
from astropy.table import Table
from astropy.time import Time

from ..atmosphere import (
    AtmosphereDensityProfile,
    FiveLayerAtmosphereDensityProfile,
    TableAtmosphereDensityProfile,
)
from ..calib.camera.gainselection import GainChannel, GainSelector
from ..compat import COPY_IF_NEEDED
from ..containers import (
    CameraCalibrationContainer,
    CameraMonitoringContainer,
    CoordinateFrameType,
    EventType,
    ObservationBlockContainer,
    ObservationBlockState,
    ObservingMode,
    PixelStatus,
    PointingMode,
    SchedulingBlockContainer,
    SchedulingBlockType,
    SimulatedShowerContainer,
    SimulatedShowerDistribution,
    SimulationConfigContainer,
    SubarrayDL0Container,
    SubarrayEventContainer,
    SubarrayEventIndexContainer,
    SubarrayMonitoringContainer,
    SubarrayPointingContainer,
    SubarraySimulationContainer,
    SubarrayTriggerContainer,
    TelescopeDL0Container,
    TelescopeEventContainer,
    TelescopeEventIndexContainer,
    TelescopeImpactParameterContainer,
    TelescopeMonitoringContainer,
    TelescopePointingContainer,
    TelescopeR0Container,
    TelescopeR1Container,
    TelescopeSimulationConfigurationContainer,
    TelescopeSimulationContainer,
    TelescopeTriggerContainer,
)
from ..coordinates import CameraFrame, shower_impact_distance
from ..core.provenance import Provenance
from ..core.traits import Bool, ComponentName, Float, Int, Undefined, UseEnum
from ..exceptions import InputMissing, OptionalDependencyMissing
from ..instrument import (
    CameraDescription,
    CameraGeometry,
    CameraReadout,
    FocalLengthKind,
    OpticsDescription,
    ReflectorShape,
    SubarrayDescription,
    TelescopeDescription,
)
from ..instrument.camera import UnknownPixelShapeWarning
from ..instrument.guess import (
    GuessingResult,
    guess_telescope,
    type_from_mirror_area,
    unknown_telescope,
)
from ..utils import get_table_dataset
from ..utils.arrays import cached_arange
from .datalevels import DataLevel
from .eventsource import EventSource

try:
    from eventio import SimTelFile
except ModuleNotFoundError:
    SimTelFile = None


__all__ = [
    "SimTelEventSource",
    "read_atmosphere_profile_from_simtel",
    "AtmosphereProfileKind",
    "MirrorClass",
]

# default for MAX_PHOTOELECTRONS in simtel_array is 2_500_000
# so this should be a safe limit to distinguish "dim image true missing"
# from "extremely bright true image missing", see issue #2344
MISSING_IMAGE_BRIGHTNESS_LIMIT = 1_000_000

# Mapping of SimTelArray Calibration trigger types to EventType:
# from simtelarray: type Dark (0), pedestal (1), in-lid LED (2) or laser/LED (3+) data.
SIMTEL_TO_CTA_EVENT_TYPE = {
    0: EventType.DARK_PEDESTAL,
    1: EventType.SKY_PEDESTAL,
    2: EventType.SINGLE_PE,
    3: EventType.FLATFIELD,
    -1: EventType.OTHER_CALIBRATION,
}

_half_pi = 0.5 * np.pi
_half_pi_maxval = (1 + 1e-6) * _half_pi
_float32_nan = np.float32(np.nan)


class SimTelTriggerMask(IntFlag):
    """sim_telarray trigger type mask (teltrg_type_mask)."""

    ANALOG_MAJORITY = auto()
    ANALOG_SUM = auto()
    DIGITAL_SUM = auto()
    DIGITAL_MAJORITY = auto()
    RESERVED4 = auto()
    RESERVED5 = auto()
    RESERVED6 = auto()
    RESERVED7 = auto()
    LONG_EVENT = auto()
    MUON = auto()
    RANDOM_MONO = auto()


def _trigger_mask_to_event_type(trigger_mask):
    trigger_mask = SimTelTriggerMask(int(trigger_mask))

    if SimTelTriggerMask.RANDOM_MONO in trigger_mask:
        return EventType.RANDOM_MONO

    if SimTelTriggerMask.MUON in trigger_mask:
        return EventType.MUON

    if SimTelTriggerMask.LONG_EVENT in trigger_mask:
        return EventType.LONG_EVENT

    return EventType.SUBARRAY


def _clip_altitude_if_close(altitude):
    """
    Round absolute values slightly larger than pi/2 in float64 to pi/2

    These can come from simtel_array because float32(pi/2) > float64(pi/2)
    and simtel using float32.

    Astropy complains about these values, so we fix them here.
    """
    if altitude > _half_pi and altitude < _half_pi_maxval:
        return _half_pi

    if altitude < -_half_pi and altitude > -_half_pi_maxval:
        return -_half_pi

    return altitude


def _split_history(history):
    tel_history = {0: []}
    tel = 0

    for timestamp, line in history:
        line = line.decode("utf-8").strip()

        if line.startswith("# Telescope-specific configuration follows"):
            tel += 1
            tel_history[tel] = []

        tel_history[tel].append((timestamp, line))

    global_history = tel_history.pop(0)
    return global_history, tel_history


def _has_true_image(history):
    global_history, tel_history = _split_history(history)

    # merge_simtel does not include photoelectrons, so always missing
    if "merge_simtel" in global_history[0][1]:
        return False

    # first, check for global default
    save_photons = 0
    global_store_pe = -1
    for _, line in global_history:
        if line.lower().startswith("save_photons"):
            save_photons = int(line.split()[1])

        if line.lower().startswith("store_photoelectrons"):
            global_store_pe = int(line.split()[1])

    if (save_photons & 0b10) > 0:
        return True

    if global_store_pe > 0:
        return True

    # if global default is not set, we still might have true images
    # via the telescope configuration
    store_photoelectrons = {}
    for tel, config in tel_history.items():
        for _, line in config:
            if "store_photoelectrons" in line.lower():
                store_photoelectrons[tel] = int(line.split()[1])

    return any(v > 0 for v in store_photoelectrons.values())


@enum.unique
class MirrorClass(enum.Enum):
    """Enum for the sim_telarray MIRROR_CLASS values"""

    SINGLE_SEGMENTED_MIRROR = 0
    SINGLE_SOLID_PARABOLIC_MIRROR = 1
    DUAL_MIRROR = 2


GRAMMAGE_UNIT = u.g / (u.cm**2)
NANOSECONDS_PER_DAY = (1 * u.day).to_value(u.ns)


def parse_simtel_time(simtel_time):
    """Convert a unix time second / nanosecond tuple into astropy.time.Time"""
    return Time(
        simtel_time[0],
        simtel_time[1] * 1e-9,
        format="unix",
        scale="utc",  # ns to s
    )


def _location_from_meta(global_meta):
    """Extract reference location of subarray from metadata."""
    lat = global_meta.get(b"*LATITUDE")
    lon = global_meta.get(b"*LONGITUDE")
    height = global_meta.get(b"ALTITUDE")

    if lat is None or lon is None or height is None:
        return None

    return EarthLocation(
        lon=float(lon) * u.deg,
        lat=float(lat) * u.deg,
        height=float(height) * u.m,
    )


def build_camera(simtel_telescope, telescope, frame):
    """Create CameraDescription from eventio data structures"""
    camera_settings = simtel_telescope["camera_settings"]
    pixel_settings = simtel_telescope["pixel_settings"]
    camera_organization = simtel_telescope["camera_organization"]

    pixel_shape = camera_settings["pixel_shape"][0]
    try:
        pix_type, pix_rotation = CameraGeometry.simtel_shape_to_type(pixel_shape)
    except ValueError:
        warnings.warn(
            f"Unknown pixel_shape {pixel_shape} for camera_type {telescope.camera_name}",
            UnknownPixelShapeWarning,
        )
        pix_type = "hexagon"
        pix_rotation = "0d"

    pix_coord = SkyCoord(
        u.Quantity(camera_settings["pixel_x"], u.m),
        u.Quantity(camera_settings["pixel_y"], u.m),
        frame=frame,
    )
    geometry = CameraGeometry(
        name=telescope.camera_name,
        pix_id=np.arange(camera_settings["n_pixels"]),
        pix_coord=pix_coord,
        pix_area=u.Quantity(camera_settings["pixel_area"], u.m**2),
        pix_type=pix_type,
        pix_rotation=pix_rotation,
        cam_rotation=-Angle(camera_settings["cam_rot"], u.rad),
        apply_derotation=True,
    )
    readout = CameraReadout(
        telescope.camera_name,
        sampling_rate=u.Quantity(
            1.0 / pixel_settings["time_slice"].astype(np.float64), u.GHz
        ),
        reference_pulse_shape=pixel_settings["ref_shape"].astype(
            "float64", copy=COPY_IF_NEEDED
        ),
        reference_pulse_sample_width=u.Quantity(
            pixel_settings["ref_step"], u.ns, dtype="float64"
        ),
        n_channels=camera_organization["n_gains"],
        n_pixels=camera_organization["n_pixels"],
        n_samples=pixel_settings["sum_bins"],
    )

    return CameraDescription(
        name=telescope.camera_name,
        geometry=geometry,
        readout=readout,
    )


def _telescope_from_meta(telescope_meta, mirror_area):
    optics_name = telescope_meta.get(b"OPTICS_CONFIG_NAME")
    camera_name = telescope_meta.get(b"CAMERA_CONFIG_NAME")
    mirror_class = telescope_meta.get(b"MIRROR_CLASS")

    if optics_name is None or camera_name is None or mirror_class is None:
        return None

    telescope_type = type_from_mirror_area(mirror_area)

    mirror_class = MirrorClass(int(mirror_class))

    reflector_shape = ReflectorShape.UNKNOWN
    if mirror_class is MirrorClass.DUAL_MIRROR:
        reflector_shape = ReflectorShape.SCHWARZSCHILD_COUDER
    elif mirror_class is MirrorClass.SINGLE_SEGMENTED_MIRROR:
        if int(telescope_meta.get(b"PARABOLIC_DISH", 0)) == 1:
            reflector_shape = ReflectorShape.PARABOLIC
        else:
            reflector_shape = ReflectorShape.DAVIES_COTTON

            shape_length = float(telescope_meta.get(b"DISH_SHAPE_Length", 0))
            focal_length = float(telescope_meta.get(b"FOCAL_Length", 0))

            if shape_length != focal_length:
                reflector_shape = ReflectorShape.HYBRID

    n_mirrors = 2 if mirror_class is MirrorClass.DUAL_MIRROR else 1

    return GuessingResult(
        type=telescope_type,
        reflector_shape=reflector_shape,
        name=optics_name.decode("utf-8"),
        camera_name=camera_name.decode("utf-8"),
        n_mirrors=n_mirrors,
    )


def apply_simtel_r1_calibration(r0_waveforms, pedestal, factor, calib_shift=0.0):
    """
    Perform the R1 calibration for R0 simtel waveforms. This includes:
        - Pedestal subtraction
        - Conversion of samples into units proportional to photoelectrons
          (If the full signal in the waveform was integrated, then the resulting
          value would be in photoelectrons.)
          (Also applies flat-fielding)

    Parameters
    ----------
    r0_waveforms : ndarray
        Raw ADC waveforms from a simtel file. All gain channels available.
        Shape: (n_channels, n_pixels, n_samples)
    pedestal : ndarray
        Pedestal stored in the simtel file for each gain channel
        Shape: (n_channels, n_pixels)
    factor : ndarray
        Conversion factor between R0 waveform samples and ~p.e., stored in the
        simtel file for each gain channel
        Shape: (n_channels, n_pixels)
    calib_shift: float
        Shift the resulting R1 output in p.e. for simulating miscalibration.
        Defaults to no shift.

    Returns
    -------
    r1_waveforms : ndarray
        Calibrated waveforms not gain-selected, in units of photoelectrons (p.e.).
        Shape: (n_channels, n_pixels, n_samples)
    """
    ped = pedestal[..., np.newaxis]
    factor = factor[..., np.newaxis]

    r1_waveforms = (r0_waveforms - ped) * factor + calib_shift

    return r1_waveforms


def apply_gain_selection(r0_waveforms, r1_waveforms, gain_selector):
    """
    Apply gain selection to the R1 waveform.

    Parameters
    ----------
    r0_waveforms : ndarray
        Raw ADC waveforms from a simtel file. All gain channels available.
        Shape: (n_channels, n_pixels, n_samples)
    r1_waveforms : ndarray
        Calibrated waveforms not gain-selected, in units of photoelectrons (p.e.).
        Shape: (n_channels, n_pixels, n_samples)
    gain_selector : ctapipe.calib.camera.gainselection.GainSelector
        The GainSelector to use for selecting the gain channel.

    Returns
    -------
    r1_waveforms : ndarray
        Calibrated waveforms after gain selection, in units of photoelectrons (p.e.).
        Shape: (1, n_pixels, n_samples)
    selected_gain_channel : ndarray
        The gain channel selected for each pixel. Shape: (n_pixels,)
    """
    selected_gain_channel = gain_selector(r0_waveforms)
    r1_waveforms = r1_waveforms[
        np.newaxis,
        selected_gain_channel,
        cached_arange(r0_waveforms.shape[-2]),
    ]
    return r1_waveforms, selected_gain_channel


@unique
class AtmosphereProfileKind(Enum):
    """
    choice for which kind of atmosphere density profile to load if more than
    one is present"""

    #: Don't load a profile
    NONE = auto()

    #: Use a TableAtmosphereDensityProfile
    TABLE = auto()

    #: Use a FiveLayerAtmosphereDensityProfile
    FIVELAYER = auto()

    #: Try TABLE first, and if it doesn't exist, use FIVELAYER
    AUTO = auto()


def read_atmosphere_profile_from_simtel(
    simtelfile: str | pathlib.Path | SimTelFile, kind=AtmosphereProfileKind.AUTO
) -> TableAtmosphereDensityProfile | None:
    """Read an atmosphere profile from a SimTelArray file as an astropy Table

    Parameters
    ----------
    simtelfile: str | SimTelFile
        filename of a SimTelArray file containing an atmosphere profile
    kind: AtmosphereProfileKind | str
        which type of model to load. In AUTO mode, table is tried first,
        and if it doesn't exist, fivelayer is used.

    Returns
    -------
    Optional[TableAtmosphereDensityProfile]:
        Profile read from a table, with interpolation

    """
    if not isinstance(kind, AtmosphereProfileKind):
        raise TypeError(
            "read_atmosphere_profile_from_simtel: kind should be a AtmosphereProfileKind"
        )

    profiles = []

    if kind == AtmosphereProfileKind.NONE:
        return None

    if isinstance(simtelfile, str | pathlib.Path):
        context_manager = SimTelFile(simtelfile)
        # FIXME: simtel files currently do not have CTAO reference
        # metadata, should be set to True once we store metadata
        Provenance().add_input_file(
            filename=simtelfile,
            role="ctapipe.atmosphere.AtmosphereDensityProfile",
            add_meta=False,
        )

    else:
        context_manager = nullcontext(simtelfile)

    with context_manager as simtel:
        if (
            not hasattr(simtel, "atmospheric_profiles")
            or len(simtel.atmospheric_profiles) == 0
        ):
            return []

        for atmo in simtel.atmospheric_profiles:
            metadata = dict(
                observation_level=atmo["obslevel"] * u.cm,
                atmosphere_id=atmo["id"],
                # Older iact/atmo versions have a bug truncating after 128 bytes
                # and might contain trailing garbage, use errors="replace" to not crash
                atmosphere_name=atmo["name"].decode("utf-8", errors="replace"),
                atmosphere_height=atmo["htoa"] * u.cm,
            )

            if "altitude_km" in atmo and kind in {
                AtmosphereProfileKind.TABLE,
                AtmosphereProfileKind.AUTO,
            }:
                table = Table(
                    dict(
                        height=atmo["altitude_km"] * u.km,
                        density=atmo["rho"] * u.g / u.cm**3,
                        column_density=atmo["thickness"] * u.g / u.cm**2,
                    ),
                    meta=metadata,
                )
                profiles.append(TableAtmosphereDensityProfile(table=table))

            elif (
                kind == AtmosphereProfileKind.FIVELAYER
                and "five_layer_atmosphere" in atmo
            ):
                profiles.append(
                    FiveLayerAtmosphereDensityProfile.from_array(
                        atmo["five_layer_atmosphere"], metadata=metadata
                    )
                )

            else:
                raise ValueError(f"Couldn't  load requested profile '{kind}'")

    if profiles:
        return profiles[0]

    return None


def _compute_average_pe_arrival_time(photoelectrons, n_pixels):
    times = photoelectrons.get("time")
    if times is None:
        return None

    pixel_ids = photoelectrons["pixel_id"]

    true_arrival_time = np.zeros(n_pixels)
    count = np.zeros(n_pixels, dtype=int)

    np.add.at(true_arrival_time, pixel_ids, times)
    np.add.at(count, pixel_ids, 1)

    valid = count > 0
    np.divide(true_arrival_time, count, out=true_arrival_time, where=valid)
    true_arrival_time[~valid] = np.nan

    return true_arrival_time


class SimTelEventSource(EventSource):
    """
    Read events from a SimTelArray data file (in EventIO format).

    ctapipe makes use of the sim_telarray metadata system to fill some
    information not directly accessible from the data inside the files itself.
    Make sure you set this parameters in the simulation configuration to fully
    make use of ctapipe. In future, ctapipe might require these metadata parameters.

    This includes:

    * Reference Point of the telescope coordinates. Make sure to include the
        user-defined parameters ``LONGITUDE`` and ``LATITUDE`` with the geodetic
        coordinates of the array reference point. Also make sure the ``ALTITUDE``
        config parameter is included in the global metadata.

    * Names of the optical structures and the cameras are read from
        ``OPTICS_CONFIG_NAME`` and ``CAMERA_CONFIG_NAME``, make sure to include
        these in the telescope meta.

    * The ``MIRROR_CLASS`` should also be included in the telescope meta
        to correctly setup coordinate transforms.

    If these parameters are not included in the input data, ctapipe will
    fallback guesses these based on available data and the list of known telescopes
    for `ctapipe.instrument.guess_telescope`.

    Set ``load_tel_optics=True`` to load mirror facet descriptions from service
    data using `~ctapipe.utils.get_table_dataset` (including ``CTAPIPE_SVC_PATH``).
    For each selected telescope, this first looks for
    ``array-elements/{tel_id:03d}/{tel_id:03d}.tel_optics``, then falls back to
    ``array-elements/{optics_name}/{optics_name}.tel_optics``. Supported table
    extensions are discovered automatically. Missing files raise
    `FileNotFoundError`; incompatible optics raise `ValueError`.

    Mirror counts, size, reflector shape, focal lengths and mirror area are
    checked against the input file, allowing relative numerical differences of
    ``1e-5`` for float32 rounding. Unknown values in the input cannot be checked.
    Only the mirror facet description is added; all other instrument data,
    including the focal length used for coordinate transforms, comes from the
    simtel file.
    """

    skip_calibration_events = Bool(True, help="Skip calibration events").tag(
        config=True
    )
    load_tel_optics = Bool(
        False,
        help=(
            "Load mirror facet descriptions from tel_optics service tables. "
            "Requires compatible tables for all selected telescopes."
        ),
    ).tag(config=True)
    back_seekable = Bool(
        False,
        help=(
            "Require the event source to be backwards seekable."
            " This will reduce in slower read speed for gzipped files"
            " and is not possible for zstd compressed files"
        ),
    ).tag(config=True)

    focal_length_choice = UseEnum(
        FocalLengthKind,
        default_value=FocalLengthKind.EFFECTIVE,
        help=(
            "If both nominal and effective focal lengths are available in the"
            " SimTelArray file, which one to use for the `~ctapipe.coordinates.CameraFrame`"
            " attached to the `~ctapipe.instrument.CameraGeometry` instances in"
            " the `~ctapipe.instrument.SubarrayDescription`, which will be used in"
            " CameraFrame to TelescopeFrame coordinate transforms. "
            " The 'nominal' focal length is the one used during "
            " the simulation, the 'effective' focal length is computed using specialized "
            " ray-tracing from a point light source"
        ),
    ).tag(config=True)

    gain_selector_type = ComponentName(
        GainSelector, default_value="ThresholdGainSelector"
    ).tag(config=True)

    select_gain = Bool(
        default_value=None,
        allow_none=True,
        help=(
            "Whether to perform gain selection. The default (None) means only"
            " select gain of physics events, not of calibration events."
        ),
    ).tag(config=True)

    calib_shift = Float(
        default_value=0.0,
        help=(
            "Factor to shift the R1 photoelectron samples. "
            "Can be used to simulate mis-calibration."
        ),
    ).tag(config=True)

    skip_r1_calibration = Bool(
        default_value=False,
        help=(
            "Skip the simtel category-A calibration. The R1 waveforms "
            "(in ADC counts) will be the same as the R0 waveforms."
        ),
    ).tag(config=True)

    atmosphere_profile_choice = UseEnum(
        AtmosphereProfileKind,
        default_value=AtmosphereProfileKind.AUTO,
        help=(
            "Which type of atmosphere density profile to load "
            "from the file, in case more than one exists.  If set "
            "to AUTO, TABLE will be attempted first and if missing, "
            "FIVELAYER will be loaded."
        ),
    ).tag(config=True)

    override_obs_id = Int(
        default_value=None,
        allow_none=True,
        help=(
            "Use the given obs_id instead of the run number from sim_telarray."
            " The original run number will be stored in the simulation configuration."
        ),
    ).tag(config=True)

    obs_id_offset = Int(
        default_value=None,
        allow_none=True,
        help=(
            "Override the obs_id by adding an offset to the run number."
            " This option is useful if a larger number of runs have overlapping run numbers."
            " The original run number will be stored in the simulation configuration."
            " override_obs_id will take precedence if both options are provided."
        ),
    ).tag(config=True)

    def __init__(self, input_url=Undefined, config=None, parent=None, **kwargs):
        """
        EventSource for simtelarray files using the pyeventio library.

        Parameters
        ----------
        config : traitlets.loader.Config
            Configuration specified by config file or cmdline arguments.
            Used to set traitlet values.
            Set to None if no configuration to pass.
        tool : ctapipe.core.Tool
            Tool executable that is calling this component.
            Passes the correct logger to the component.
            Set to None if no Tool to pass.
        gain_selector : ctapipe.calib.camera.gainselection.GainSelector
            The GainSelector to use. If None, then ThresholdGainSelector will be used.
        kwargs
        """
        super().__init__(input_url=input_url, config=config, parent=parent, **kwargs)
        if SimTelFile is None:
            raise OptionalDependencyMissing("eventio")

        if self.input_url is None:
            raise InputMissing(
                "Specifying input_url directly or via config is required."
            )

        self.file_ = SimTelFile(
            self.input_url.expanduser(),
            allowed_telescopes=self.allowed_tels,
            skip_calibration=self.skip_calibration_events,
            zcat=not self.back_seekable,
        )

        # TODO: read metadata from simtel metaparams once we have files that
        # actually provide the reference metadata.
        Provenance().add_input_file(
            str(self.input_url), role="DL0/Event", add_meta=False
        )

        if self.back_seekable and self.is_stream:
            raise OSError("back seekable was required but not possible for inputfile")
        (
            self._scheduling_blocks,
            self._observation_blocks,
        ) = self._fill_scheduling_and_observation_blocks()
        self._simulation_config = self._parse_simulation_header()
        self._subarray_info = self.prepare_subarray_info(
            self.file_.telescope_descriptions, self.file_.header
        )
        self._telescope_simulation_config = self._parse_telescope_simulation_config()
        self.start_pos = self.file_.tell()

        self.gain_selector = GainSelector.from_name(
            self.gain_selector_type, parent=self
        )

        self._atmosphere_density_profile = read_atmosphere_profile_from_simtel(
            self.file_, kind=self.atmosphere_profile_choice
        )

        try:
            self._has_true_image = _has_true_image(self.file_.history)
        except Exception:
            self.log.exception(
                "Error trying to determine whether file has true_image, assuming yes"
            )
            self._has_true_image = True
        self.log.debug(f"Using gain selector {self.gain_selector}")

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self.file_.close()

    @property
    def is_simulation(self):
        return True

    @property
    def datalevels(self):
        return (DataLevel.R0, DataLevel.R1)

    @property
    def simulation_config(self) -> dict[int, SimulationConfigContainer]:
        return self._simulation_config

    @property
    def telescope_simulation_config(
        self,
    ) -> dict[int, dict[int, TelescopeSimulationConfigurationContainer]]:
        return self._telescope_simulation_config

    @property
    def atmosphere_density_profile(self) -> AtmosphereDensityProfile:
        return self._atmosphere_density_profile

    @property
    def observation_blocks(self) -> dict[int, ObservationBlockContainer]:
        """
        Obtain the ObservationConfigurations from the EventSource, indexed by obs_id
        """
        return self._observation_blocks

    @property
    def scheduling_blocks(self) -> dict[int, SchedulingBlockContainer]:
        """
        Obtain the ObservationConfigurations from the EventSource, indexed by obs_id
        """
        return self._scheduling_blocks

    @property
    def is_stream(self):
        # eventio 1.x
        fh = getattr(self.file_, "_filehandle", None)
        # eventio 2.x
        if fh is None:
            fh = self.file_._file._filehandle
        return not isinstance(fh, BufferedReader | GzipFile)

    def prepare_subarray_info(self, telescope_descriptions, header):
        """
        Constructs a SubarrayDescription object from the
        ``telescope_descriptions`` given by ``SimTelFile``

        Parameters
        ----------
        telescope_descriptions: dict
            telescope descriptions as given by ``SimTelFile.telescope_descriptions``
        header: dict
            header as returned by ``SimTelFile.header``

        Returns
        -------
        SubarrayDescription :
            instrumental information
        """

        tel_descriptions = {}  # tel_id : TelescopeDescription
        tel_positions = {}  # tel_id : TelescopeDescription

        self.telescope_indices_original = {}

        for tel_id, telescope_description in telescope_descriptions.items():
            cam_settings = telescope_description["camera_settings"]

            n_pixels = cam_settings["n_pixels"]
            mirror_area = u.Quantity(cam_settings["mirror_area"], u.m**2)

            equivalent_focal_length = u.Quantity(cam_settings["focal_length"], u.m)
            effective_focal_length = u.Quantity(
                cam_settings.get("effective_focal_length", np.nan), u.m
            )

            telescope = _telescope_from_meta(
                self.file_.telescope_meta.get(tel_id, {}),
                mirror_area,
            )

            if telescope is None:
                try:
                    telescope = guess_telescope(
                        n_pixels,
                        equivalent_focal_length,
                        cam_settings["n_mirrors"],
                    )
                except ValueError:
                    telescope = unknown_telescope(mirror_area, n_pixels)

                # TODO: switch to warning or even an exception once
                # we start relying on this.
                self.log.debug(
                    "Could not determine telescope from sim_telarray metadata,"
                    " guessing using builtin lookup-table: %d: %s",
                    tel_id,
                    telescope,
                )

            optics = OpticsDescription(
                name=telescope.name,
                size_type=telescope.type,
                reflector_shape=telescope.reflector_shape,
                n_mirrors=telescope.n_mirrors,
                equivalent_focal_length=equivalent_focal_length,
                effective_focal_length=effective_focal_length,
                mirror_area=mirror_area,
                n_mirror_tiles=cam_settings["n_mirrors"],
            )

            focal_length = optics.get_focal_length(self.focal_length_choice)
            camera = build_camera(
                telescope_description,
                telescope,
                frame=CameraFrame(focal_length=focal_length),
            )

            tel_descriptions[tel_id] = TelescopeDescription(
                name=telescope.name,
                optics=optics,
                camera=camera,
            )

            tel_idx = np.nonzero(header["tel_id"] == tel_id)[0][0]
            self.telescope_indices_original[tel_id] = tel_idx
            tel_positions[tel_id] = header["tel_pos"][tel_idx] * u.m

        name = self.file_.global_meta.get(b"ARRAY_CONFIG_NAME", b"MonteCarloArray")

        reference_location = _location_from_meta(self.file_.global_meta)
        if reference_location is None:
            reference_location = self._make_dummy_location()

        subarray = SubarrayDescription(
            name=name.decode(),
            tel_positions=tel_positions,
            tel_descriptions=tel_descriptions,
            reference_location=reference_location,
        )

        self.n_telescopes_original = len(subarray)

        if self.allowed_tels:
            subarray = subarray.select_subarray(self.allowed_tels)

        if self.load_tel_optics:
            for tel_id, telescope in subarray.tel.items():
                self._load_tel_optics(tel_id, telescope.optics)

        return subarray

    def _load_tel_optics(self, tel_id, optics):
        """Validate service optics and attach facets to the simtel description."""
        ae_id = f"{tel_id:03d}"
        try:
            table = get_table_dataset(
                f"array-elements/{ae_id}/{ae_id}.tel_optics",
                role="dl0.tel.svc.optics",
            )
        except FileNotFoundError:
            table = get_table_dataset(
                f"array-elements/{optics.name}/{optics.name}.tel_optics",
                role="dl0.tel.svc.optics",
            )

        service_optics = OpticsDescription.from_table(table)
        for attribute in (
            "size_type",
            "reflector_shape",
            "n_mirrors",
            "n_mirror_tiles",
        ):
            value = getattr(optics, attribute)
            # Old simtel files may not identify the reflector or telescope size.
            if getattr(value, "value", value) == "UNKNOWN":
                continue
            if value != getattr(service_optics, attribute):
                raise ValueError(
                    f"Incompatible tel_optics for telescope {tel_id}: {attribute} "
                    f"is {getattr(service_optics, attribute)}, simtel has {value}"
                )

        for attribute in (
            "equivalent_focal_length",
            "effective_focal_length",
            "mirror_area",
        ):
            value = getattr(optics, attribute)
            # An unknown effective focal length cannot be checked against simtel.
            if np.isnan(value.value):
                continue
            service_value = getattr(service_optics, attribute).to_value(value.unit)
            # Allow for float32 rounding in simtel array files.
            if not np.isclose(value.value, service_value, rtol=1e-5, atol=1e-6):
                raise ValueError(
                    f"Incompatible tel_optics for telescope {tel_id}: {attribute} "
                    f"is {getattr(service_optics, attribute)}, simtel has {value}"
                )

        mirrors = service_optics.mirror_description
        if mirrors is not None and len(mirrors.facet_id) != optics.n_mirror_tiles:
            raise ValueError(
                f"Incompatible tel_optics for telescope {tel_id}: "
                f"found {len(mirrors.facet_id)} facet rows, "
                f"simtel has {optics.n_mirror_tiles} mirror facets"
            )
        self.log.info(
            "Loaded tel_optics table for tel_id=%d from %s",
            tel_id,
            table.meta["input_path"],
        )
        optics.mirror_description = mirrors

    def _make_dummy_location(self):
        """
        Returns
        -------
        EarthLocation:
            Dummy earth location that is at the correct height (as given in the
            SimulationConfigContainer), but with the lat/lon set to (0,0), i.e.
            on "Null Island"
        """
        return EarthLocation(
            lon=0 * u.deg,
            lat=0 * u.deg,
            height=self._simulation_config[self.obs_id].prod_site_alt,
        )

    @staticmethod
    def is_compatible(file_path):
        try:
            from eventio.file_types import is_eventio
        except ModuleNotFoundError:
            raise OptionalDependencyMissing("eventio") from None

        path = pathlib.Path(file_path).expanduser()
        if not path.is_file():
            return False
        return is_eventio(path)

    @property
    def subarray(self):
        return self._subarray_info

    @property
    def simulated_shower_distributions(self) -> dict[int, SimulatedShowerDistribution]:
        if self.file_.histograms is None:
            warnings.warn(
                "eventio file has no histograms (yet)."
                " Histograms are stored at the end of the file and can only be read after all events have been consumed."
                " Setting max-events will also prevent the histograms from being available."
            )
            return {}

        shower_hist = next(hist for hist in self.file_.histograms if hist["id"] == 6)

        xbins = np.linspace(
            shower_hist["lower_x"],
            shower_hist["upper_x"],
            shower_hist["n_bins_x"] + 1,
        )
        ybins = np.linspace(
            shower_hist["lower_y"],
            shower_hist["upper_y"],
            shower_hist["n_bins_y"] + 1,
        )

        container = SimulatedShowerDistribution(
            obs_id=self.obs_id,
            hist_id=shower_hist["id"],
            n_entries=shower_hist["entries"],
            bins_core_dist=u.Quantity(xbins, u.m, copy=False),
            bins_energy=u.Quantity(10**ybins, u.TeV, copy=False),
            histogram=shower_hist["data"],
        )

        return {self.obs_id: container}

    def _generator(self):
        # FIXME: just forbid back-seeking.
        if hasattr(self.file_, "_next_header_pos"):
            # eventio 1.x
            eventio_file = self.file_
        else:
            # eventio 2.x
            eventio_file = self.file_._file

        if eventio_file.tell() > self.start_pos:
            eventio_file._next_header_pos = 0
            warnings.warn("Backseeking to start of file.")

        try:
            yield from self._generate_events()
        except EOFError:
            msg = 'EOFError reading from "{input_url}". Might be truncated'.format(
                input_url=self.input_url
            )
            self.log.warning(msg)
            warnings.warn(msg)

    def _generate_events(self):
        # for events without event_id, we use negative event_ids
        pseudo_event_id = 0

        for counter, array_event in enumerate(self.file_):
            event_id = array_event.get("event_id", 0)
            if event_id == 0:
                pseudo_event_id -= 1
                event_id = pseudo_event_id

            obs_id = self.obs_id

            subarray_trigger, tel_trigger = self._fill_trigger_info(array_event)
            if subarray_trigger.event_type == EventType.SUBARRAY:
                shower = self._fill_simulated_event_information(array_event)
            else:
                shower = None

            event = SubarrayEventContainer(
                count=counter,
                index=SubarrayEventIndexContainer(obs_id=obs_id, event_id=event_id),
                simulation=SubarraySimulationContainer(shower=shower),
                dl0=SubarrayDL0Container(trigger=subarray_trigger),
                monitoring=SubarrayMonitoringContainer(
                    pointing=self._fill_array_pointing(),
                ),
            )
            event.meta["origin"] = "hessio"
            event.meta["input_url"] = self.input_url
            event.meta["max_events"] = self.max_events
            event.meta["simtel_event"] = array_event

            photoelectron_sums = array_event.get("photoelectron_sums")
            if photoelectron_sums is not None:
                true_image_sums = photoelectron_sums.get(
                    "n_pe", np.full(self.n_telescopes_original, np.nan)
                )
            else:
                true_image_sums = np.full(self.n_telescopes_original, np.nan)

            if event.simulation.shower is not None:
                # compute impact distances of the shower to the telescopes
                impact_distances = shower_impact_distance(
                    shower_geom=event.simulation.shower, subarray=self.subarray
                )
            else:
                impact_distances = np.full(len(self.subarray), np.nan) * u.m

            telescope_events = array_event["telescope_events"]
            tracking_positions = array_event["tracking_positions"]
            for tel_id, telescope_event in telescope_events.items():
                if tel_id not in subarray_trigger.tels_with_trigger:
                    # skip additional telescopes that have data but did not
                    # participate in the subarray trigger decision for this stereo event
                    # see #2660 for details
                    self.log.warning(
                        "Encountered telescope event not present in"
                        " stereo trigger information, skipping."
                        " event_id = %d, tel_id = %d, tels_with_trigger: %s",
                        event_id,
                        tel_id,
                        subarray_trigger.tels_with_trigger,
                    )
                    continue

                adc_samples = telescope_event.get("adc_samples")
                if adc_samples is None:
                    adc_samples = telescope_event["adc_sums"][:, :, np.newaxis]

                n_pixels = adc_samples.shape[1]

                photoelectrons = array_event.get("photoelectrons", {}).get(
                    tel_id - 1, {}
                )
                true_image = photoelectrons.get("photoelectrons", None)
                tel_idx_original = self.telescope_indices_original[tel_id]
                true_image_sum = true_image_sums[tel_idx_original]
                true_arrival_time = _compute_average_pe_arrival_time(
                    photoelectrons, n_pixels
                )

                if self._has_true_image and true_image is None:
                    if true_image_sum > MISSING_IMAGE_BRIGHTNESS_LIMIT:
                        self.log.warning(
                            "Encountered extremely bright telescope event with missing true_image in"
                            "file that has true images: event_id = %d, tel_id = %d."
                            "event might be truncated, skipping telescope event",
                            event_id,
                            tel_id,
                        )
                        continue
                    else:
                        self.log.info(
                            "telescope event event_id = %d, tel_id = %d is missing true image",
                            event_id,
                            tel_id,
                        )
                        true_image = np.full(n_pixels, -1, dtype=np.int32)

                if event.simulation is not None:
                    if event.simulation.shower is not None:
                        impact_container = TelescopeImpactParameterContainer(
                            distance=impact_distances[
                                self.subarray.tel_index_array[tel_id]
                            ],
                            distance_uncert=0 * u.m,
                            prefix="true_impact",
                        )
                    else:
                        impact_container = TelescopeImpactParameterContainer(
                            prefix="true_impact",
                        )

                    simulation = TelescopeSimulationContainer(
                        true_image_sum=true_image_sum,
                        true_image=true_image,
                        true_arrival_time=true_arrival_time,
                        impact=impact_container,
                    )
                else:
                    simulation = None

                r0 = TelescopeR0Container(waveform=adc_samples)

                cam_mon = array_event["camera_monitorings"][tel_id]
                pedestal = cam_mon["pedestal"] / cam_mon["n_ped_slices"]
                factor = array_event["laser_calibrations"][tel_id]["calib"]
                disabled_pixel_mask = self._get_disabled_pixel_mask(tel_id)

                if self.skip_r1_calibration:
                    # Skip the simtel R1 calibration
                    r1_waveform = adc_samples.astype(np.float32)
                else:
                    # Apply the simtel R1 calibration to get waveforms in units of photoelectrons (p.e.)
                    r1_waveform = apply_simtel_r1_calibration(
                        adc_samples,
                        pedestal,
                        factor,
                        calib_shift=self.calib_shift,
                    )
                # Perform the gain selection if requested.
                # By default, the cosmic events will be gain-selected, not for calibration events.
                select_gain = self.select_gain is True or (
                    self.select_gain is None
                    and subarray_trigger.event_type is EventType.SUBARRAY
                )
                if select_gain:
                    r1_waveform, selected_gain_channel = apply_gain_selection(
                        adc_samples, r1_waveform, self.gain_selector
                    )
                else:
                    selected_gain_channel = None

                pixel_status = self._get_r1_pixel_status(
                    tel_id=tel_id,
                    selected_gain_channel=selected_gain_channel,
                )
                r1 = TelescopeR1Container(
                    waveform=r1_waveform,
                    selected_gain_channel=selected_gain_channel,
                    pixel_status=pixel_status,
                    event_type=tel_trigger[tel_id].event_type,
                )
                # Fill some monitoring information from the simtel file. This can
                # be overwritten by using a monitoring file during the processing.
                camera_calibration = CameraCalibrationContainer(
                    time_shift=array_event["laser_calibrations"][tel_id]["tm_calib"],
                    outlier_mask=disabled_pixel_mask,
                )
                camera_monitoring = CameraMonitoringContainer(
                    coefficients=camera_calibration,
                )

                event.tel[tel_id] = TelescopeEventContainer(
                    index=TelescopeEventIndexContainer(
                        obs_id=event.index.obs_id,
                        event_id=event.index.event_id,
                        tel_id=tel_id,
                    ),
                    r0=r0,
                    r1=r1,
                    dl0=TelescopeDL0Container(
                        trigger=tel_trigger[tel_id],
                    ),
                    simulation=simulation,
                    monitoring=TelescopeMonitoringContainer(
                        pointing=self._fill_event_pointing(tracking_positions[tel_id]),
                        camera=camera_monitoring,
                    ),
                )

            subarray_trigger.tels_with_data = np.array(list(event.tel), dtype=np.uint16)
            yield event

    def _get_r1_pixel_status(self, tel_id, selected_gain_channel):
        tel_desc = self.file_.telescope_descriptions[tel_id]
        n_pixels = tel_desc["camera_organization"]["n_pixels"]
        pixel_status = np.zeros(n_pixels, dtype=np.uint8)

        if selected_gain_channel is None:
            # Without gain selection, all available channels are stored.
            pixel_status |= np.uint8(PixelStatus.HIGH_GAIN_STORED)
            if tel_desc["camera_organization"]["n_gains"] > 1:
                pixel_status |= np.uint8(PixelStatus.LOW_GAIN_STORED)
        else:
            high_gain_stored = selected_gain_channel == GainChannel.HIGH
            low_gain_stored = selected_gain_channel == GainChannel.LOW
            pixel_status[high_gain_stored] |= np.uint8(PixelStatus.HIGH_GAIN_STORED)
            pixel_status[low_gain_stored] |= np.uint8(PixelStatus.LOW_GAIN_STORED)

        # reset gain bits for completely disabled pixels
        disabled = np.zeros(n_pixels, dtype=bool)
        disabled[tel_desc["disabled_pixels"]["HV_disabled"]] = True
        channel_bits = PixelStatus.HIGH_GAIN_STORED | PixelStatus.LOW_GAIN_STORED
        pixel_status[disabled] &= ~np.uint8(channel_bits)

        # set DVR bits to "stored, no DVR applied", the expected value in R1
        pixel_status[~disabled] |= np.uint8(PixelStatus.DVR_0)

        return pixel_status

    def _get_disabled_pixel_mask(self, tel_id):
        tel = self.file_.telescope_descriptions[tel_id]
        n_pixels = tel["camera_organization"]["n_pixels"]
        n_gains = tel["camera_organization"]["n_gains"]

        disabled_ids = tel["disabled_pixels"]["HV_disabled"]
        disabled_pixels = np.zeros((n_gains, n_pixels), dtype=bool)
        disabled_pixels[:, disabled_ids] = True

        return disabled_pixels

    @staticmethod
    def _fill_event_pointing(tracking_position):
        azimuth_raw = tracking_position["azimuth_raw"]
        altitude_raw = tracking_position["altitude_raw"]
        azimuth_cor = tracking_position.get("azimuth_cor", np.nan)
        altitude_cor = tracking_position.get("altitude_cor", np.nan)

        # take pointing corrected position if available
        if np.isnan(azimuth_cor):
            azimuth = u.Quantity(azimuth_raw, u.rad, copy=COPY_IF_NEEDED)
        else:
            azimuth = u.Quantity(azimuth_cor, u.rad, copy=COPY_IF_NEEDED)

        # take pointing corrected position if available
        if np.isnan(altitude_cor):
            altitude = u.Quantity(
                _clip_altitude_if_close(altitude_raw), u.rad, copy=COPY_IF_NEEDED
            )
        else:
            altitude = u.Quantity(
                _clip_altitude_if_close(altitude_cor), u.rad, copy=COPY_IF_NEEDED
            )

        return TelescopePointingContainer(azimuth=azimuth, altitude=altitude)

    def _fill_trigger_info(self, array_event):
        trigger = array_event["trigger_information"]

        if array_event["type"] == "data":
            event_type = EventType.SUBARRAY

        elif array_event["type"] == "calibration":
            # if using eventio >= 1.1.1, we can use the calibration_type
            event_type = SIMTEL_TO_CTA_EVENT_TYPE.get(
                array_event.get("calibration_type", -1), EventType.OTHER_CALIBRATION
            )

        else:
            event_type = EventType.UNKNOWN

        if self.allowed_tels:
            tels_with_trigger = np.intersect1d(
                trigger["triggered_telescopes"],
                self.subarray.tel_ids,
                assume_unique=True,
            )
        else:
            tels_with_trigger = trigger["triggered_telescopes"]

        central_time = parse_simtel_time(trigger["gps_time"])

        array_trigger = SubarrayTriggerContainer(
            event_type=event_type,
            time=central_time,
            tels_with_trigger=tels_with_trigger,
        )
        tel = {}
        for tel_id, time, trigger_mask in zip(
            trigger["triggered_telescopes"],
            trigger["trigger_times"],
            trigger["teltrg_type_mask"],
        ):
            if self.allowed_tels and tel_id not in self.allowed_tels:
                continue

            # telescope time is relative to central trigger in ns
            time = Time(
                central_time.jd1,
                central_time.jd2 + time / NANOSECONDS_PER_DAY,
                scale=central_time.scale,
                format="jd",
            )

            # triggered pixel info
            n_trigger_pixels = -1
            trigger_pixels = None

            tel_event = array_event["telescope_events"].get(tel_id)
            if tel_event:
                # code 0 = trigger pixels
                pixel_list = tel_event["pixel_lists"].get(0)
                if pixel_list:
                    n_trigger_pixels = pixel_list["pixels"]
                    trigger_pixels = pixel_list["pixel_list"]

            tel[tel_id] = TelescopeTriggerContainer(
                time=time,
                event_type=_trigger_mask_to_event_type(trigger_mask),
                n_trigger_pixels=n_trigger_pixels,
                trigger_pixels=trigger_pixels,
            )

        return array_trigger, tel

    def _fill_array_pointing(self):
        if self.file_.header["tracking_mode"] == 0:
            az, alt = self.file_.header["direction"]
            return SubarrayPointingContainer(
                altitude=u.Quantity(alt, u.rad),
                azimuth=u.Quantity(az, u.rad),
            )
        else:
            ra, dec = self.file_.header["direction"]
            return SubarrayPointingContainer(
                ra=u.Quantity(ra, u.rad),
                dec=u.Quantity(dec, u.rad),
            )

    def _parse_simulation_header(self):
        """
        Parse the simulation infos and return a dict with
        observation ids mapped to SimulationConfigContainers.
        As merged simtel files are not supported at this
        point in time, this dictionary will always have
        length 1.
        """
        obs_id = self.obs_id
        # With only one run, we can take the first entry:
        mc_run_head = self.file_.mc_run_headers[-1]

        nsb_scaling_factor = self.file_.global_meta.get(b"NSB_SCALING_FACTOR")
        if nsb_scaling_factor is not None:
            nsb_scaling_factor = float(nsb_scaling_factor)

        simulation_config = SimulationConfigContainer(
            run_number=self.file_.header["run"],
            detector_prog_start=mc_run_head["detector_prog_start"],
            detector_prog_id=mc_run_head["detector_prog_id"],
            corsika_version=mc_run_head["shower_prog_vers"],
            simtel_version=mc_run_head["detector_prog_vers"],
            energy_range_min=mc_run_head["E_range"][0] * u.TeV,
            energy_range_max=mc_run_head["E_range"][1] * u.TeV,
            prod_site_B_total=mc_run_head["B_total"] * u.uT,
            prod_site_B_declination=Angle(mc_run_head["B_declination"], u.rad),
            prod_site_B_inclination=Angle(mc_run_head["B_inclination"], u.rad),
            prod_site_alt=mc_run_head["obsheight"] * u.m,
            spectral_index=mc_run_head["spectral_index"],
            shower_prog_start=mc_run_head["shower_prog_start"],
            shower_prog_id=mc_run_head["shower_prog_id"],
            n_showers=mc_run_head["n_showers"],
            shower_reuse=mc_run_head["n_use"],
            max_alt=_clip_altitude_if_close(mc_run_head["alt_range"][1]) * u.rad,
            min_alt=_clip_altitude_if_close(mc_run_head["alt_range"][0]) * u.rad,
            max_az=mc_run_head["az_range"][1] * u.rad,
            min_az=mc_run_head["az_range"][0] * u.rad,
            diffuse=mc_run_head["diffuse"],
            max_viewcone_radius=mc_run_head["viewcone"][1] * u.deg,
            min_viewcone_radius=mc_run_head["viewcone"][0] * u.deg,
            max_scatter_range=mc_run_head["core_range"][1] * u.m,
            min_scatter_range=mc_run_head["core_range"][0] * u.m,
            core_pos_mode=mc_run_head["core_pos_mode"],
            atmosphere=mc_run_head["atmosphere"],
            corsika_iact_options=mc_run_head["corsika_iact_options"],
            corsika_low_E_model=mc_run_head["corsika_low_E_model"],
            corsika_high_E_model=mc_run_head["corsika_high_E_model"],
            corsika_bunchsize=mc_run_head["corsika_bunchsize"],
            corsika_wlen_min=mc_run_head["corsika_wlen_min"] * u.nm,
            corsika_wlen_max=mc_run_head["corsika_wlen_max"] * u.nm,
            corsika_low_E_detail=mc_run_head["corsika_low_E_detail"],
            corsika_high_E_detail=mc_run_head["corsika_high_E_detail"],
            nsb_scaling_factor=nsb_scaling_factor,
        )
        return {obs_id: simulation_config}

    def _parse_telescope_simulation_config(self):
        configs = {}
        for tel_id in self.subarray.tel:
            meta = self.file_.telescope_meta.get(tel_id, {})
            probability = float(meta.get(b"RANDOM_MONO_PROBability", np.nan))
            configs[tel_id] = TelescopeSimulationConfigurationContainer(
                random_mono_probability=probability
            )

        return {self.obs_id: configs}

    def _fill_scheduling_and_observation_blocks(self):
        """fill scheduling and observation blocks must be run after the
        simulation config is filled
        """

        header = self.file_.header
        az, alt = header["direction"]

        # this event source always contains only a single OB, so we can
        # also assign a single obs_id
        if self.override_obs_id is not None:
            self.obs_id = self.override_obs_id
        elif self.obs_id_offset is not None:
            self.obs_id = self.obs_id_offset + header["run"]
        else:
            self.obs_id = header["run"]

        if self.obs_id != header["run"]:
            self.log.info("Setting obs_id=%d for run=%d", self.obs_id, header["run"])

        # simulations at the moment do not have SBs, use OB id
        self.sb_id = self.obs_id

        sb_dict = {
            self.sb_id: SchedulingBlockContainer(
                sb_id=np.uint64(self.sb_id),
                sb_type=SchedulingBlockType.OBSERVATION,
                producer_id="simulation",
                observing_mode=ObservingMode.UNKNOWN,
                pointing_mode=PointingMode.DRIFT,
            )
        }

        ob_dict = {
            self.obs_id: ObservationBlockContainer(
                obs_id=np.uint64(self.obs_id),
                sb_id=np.uint64(self.sb_id),
                producer_id="simulation",
                state=ObservationBlockState.COMPLETED_SUCCEDED,
                subarray_pointing_lat=alt * u.rad,
                subarray_pointing_lon=az * u.rad,
                subarray_pointing_frame=CoordinateFrameType.ALTAZ,
                actual_start_time=Time(header["time"], format="unix"),
                scheduled_start_time=Time(header["time"], format="unix"),
            )
        }

        return sb_dict, ob_dict

    @staticmethod
    def _fill_simulated_event_information(array_event):
        mc_event = array_event["mc_event"]
        mc_shower = array_event["mc_shower"]
        if mc_shower is None:
            return

        alt = _clip_altitude_if_close(mc_shower["altitude"])

        return SimulatedShowerContainer(
            energy=u.Quantity(mc_shower["energy"], u.TeV),
            alt=Angle(alt, u.rad),
            az=Angle(mc_shower["azimuth"], u.rad),
            core_x=u.Quantity(mc_event["xcore"], u.m),
            core_y=u.Quantity(mc_event["ycore"], u.m),
            h_first_int=u.Quantity(mc_shower["h_first_int"], u.m),
            x_max=u.Quantity(mc_shower["xmax"], GRAMMAGE_UNIT),
            shower_primary_id=mc_shower["primary_id"],
            starting_grammage=u.Quantity(
                mc_shower.get("depth_start", _float32_nan), GRAMMAGE_UNIT
            ),
        )
