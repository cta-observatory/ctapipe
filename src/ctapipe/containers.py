"""
Container structures for data that should be read or written to disk
"""

import enum
import warnings
from functools import partial

import numpy as np
from astropy import units as u
from astropy.time import Time
from numpy import nan
from numpy.typing import NDArray

from .core.container import Container, Field, Map, TimeResolution

__all__ = [
    "CameraCalibrationContainer",
    "CameraDisplacementContainer",
    "CameraMonitoringContainer",
    "ChunkContainer",
    "ChunkHistogramContainer",
    "ChunkStatisticsContainer",
    "ConcentrationContainer",
    "CoordinateFrameType",
    "CoreParametersContainer",
    "DispContainer",
    "DL0CameraContainer",
    "EventType",
    "FRAMMonitoringContainer",
    "HillasParametersContainer",
    "ImageParametersContainer",
    "ImageStatisticsContainer",
    "IntensityStatisticsContainer",
    "LeakageContainer",
    "MorphologyContainer",
    "MuonContainer",
    "MuonEfficiencyContainer",
    "MuonParametersContainer",
    "MuonRingContainer",
    "ObservationBlockContainer",
    "ObservationBlockState",
    "ObservingMode",
    "ParticleClassificationContainer",
    "PeakTimeStatisticsContainer",
    "PixelStatisticsContainer",
    "PixelStatus",
    "PointingMode",
    "ReconstructedEnergyContainer",
    "ReconstructedGeometryContainer",
    "ReconstructedShowerContainer",
    "SchedulingBlockContainer",
    "SchedulingBlockType",
    "SimulatedShowerContainer",
    "SimulatedShowerDistribution",
    "SimulationConfigContainer",
    "StatisticsContainer",
    "SubarrayDL0Container",
    "SubarrayDL2Container",
    "SubarrayEventContainer",
    "SubarrayEventIndexContainer",
    "SubarrayMonitoringContainer",
    "SubarrayPointingContainer",
    "SubarraySimulationContainer",
    "SubarrayTriggerContainer",
    "TelescopeConfigurationIndexContainer",
    "TelescopeCorrectedPointingContainer",
    "TelescopeDL0Container",
    "TelescopeDL1Container",
    "TelescopeDL2Container",
    "TelescopeEventContainer",
    "TelescopeEventIndexContainer",
    "TelescopeImpactParameterContainer",
    "TelescopeMonitoringContainer",
    "TelescopePointingContainer",
    "TelescopeStructureDisplacementContainer",
    "TelescopeStructurePointingContainer",
    "TelescopeR0Container",
    "TelescopeR1Container",
    "TelescopeSimulationConfigurationContainer",
    "TelescopeSimulationContainer",
    "TelescopeTriggerContainer",
    "TimingParametersContainer",
    "WeatherMonitoringContainer",
]


# see https://github.com/astropy/astropy/issues/6509
NAN_TIME = Time(0, format="mjd", scale="tai")

#: Used for unsigned integer obs_id or sb_id default values:
UNKNOWN_ID = np.uint64(np.iinfo(np.uint64).max)
#: Used for unsigned integer tel_id default value
UNKNOWN_TEL_ID = np.uint16(np.iinfo(np.uint16).max)


obs_id_field = partial(Field, UNKNOWN_ID, description="Observation Block ID")
event_id_field = partial(Field, UNKNOWN_ID, description="Array Event ID")
tel_id_field = partial(Field, UNKNOWN_TEL_ID, description="Telescope ID")
pixel_status_field = partial(
    Field,
    default=None,
    description=(
        "Array of pixel status values, see PixelStatus for definition of the values"
    ),
    dtype=np.uint8,
    ndim=1,
)

pedestal_intensity_field = partial(
    Field,
    None,
    "Pedestal intensity in each pixel in DC",
    dtype=np.float32,
    ndim=1,
)


class SchedulingBlockType(enum.Enum):
    """
    Types of Scheduling Block.
    """

    UNKNOWN = -1
    OBSERVATION = 0
    CALIBRATION = 1
    ENGINEERING = 2


class ObservationBlockState(enum.Enum):
    """
    Observation Block States.

    Part of the Observation Configuration data model.
    """

    UNKNOWN = -1
    FAILED = 0
    COMPLETED_SUCCEDED = 1
    COMPLETED_CANCELED = 2
    COMPLETED_TRUNCATED = 3
    ARCHIVED = 4


class ObservingMode(enum.Enum):
    """
    SchedulingBlock observation mode.

    Part of the Observation Configuration data model.
    """

    UNKNOWN = -1
    WOBBLE = 0
    ON_OFF = 1
    GRID = 2
    CUSTOM = 3


class PointingMode(enum.Enum):
    """
    Describes how the telescopes move.

    Part of the Observation Configuration data model.
    """

    UNKNOWN = -1
    #: drives track a point that moves with the sky
    TRACK = 0
    #: drives stay fixed at an alt/az point while the sky drifts by
    DRIFT = 1


class CoordinateFrameType(enum.Enum):
    """Coordinate frame type used in ObservationBlockContainers.

    Part of the Observation Configuration data model.
    """

    UNKNOWN = -1
    ALTAZ = 0
    ICRS = 1
    GALACTIC = 2


class EventType(enum.Enum):
    """R1/DL0 telescope event type.

    Defined in :cite:p:`ctao-r1-event-data-model`.
    """

    #: Flatfield event
    FLATFIELD = 0
    #: Single PE event
    SINGLE_PE = 1
    #: Generic pedestal, assigned if no further distinction on the type could be made
    PEDESTAL = 2
    #: Dark pedestal, taken with HV on, shutter closed.
    DARK_PEDESTAL = 3
    #: Electronics pedestal, taken with HV off.
    ELECTRONIC_PEDESTAL = 4
    #: Sky pedestal, taken with HV on, shutter open
    SKY_PEDESTAL = 5
    OTHER_CALIBRATION = 15

    #: Muon event candidate
    MUON = 16
    #: (LST) hardware-stereo trigger
    HARDWARE_STEREO = 17
    #: Random mono trigger, used in simulations to force storage
    #: of event regardless of subarray trigger for certain studies.
    RANDOM_MONO = 18

    #: ACADA (DAQ) software trigger
    DAQ = 24

    #: Standard Physics trigger
    SUBARRAY = 32
    #: Standard Physics trigger with extended readout window
    LONG_EVENT = 33

    UNKNOWN = 255


PEDESTAL_EVENT_TYPES = (
    EventType.PEDESTAL,
    EventType.SKY_PEDESTAL,
    EventType.DARK_PEDESTAL,
    EventType.ELECTRONIC_PEDESTAL,
)


class VarianceType(enum.Enum):
    """Enum of variance types used for the VarianceContainer"""

    # Simple variance of waveform
    WAVEFORM = 0
    # Variance of integrated samples of a waveform
    INTEGRATED = 1


class PixelStatus(enum.IntFlag):
    """
    Pixel status information.

    See DL0 Data Model specification:
    https://redmine.cta-observatory.org/dmsf/files/17552/view
    """

    DVR_0 = enum.auto()
    DVR_1 = enum.auto()
    HIGH_GAIN_STORED = enum.auto()
    LOW_GAIN_STORED = enum.auto()
    SATURATED = enum.auto()
    PIXEL_TRIGGER_0 = enum.auto()
    PIXEL_TRIGGER_1 = enum.auto()
    PIXEL_TRIGGER_2 = enum.auto()

    #: DVR status uses two bits:
    #: 0 = not stored;
    #: 1 = stored, passthrough (i.e. no DVR algorithm applied in R1->DL0 step);
    #: 2 = stored, but not identified as signal (e.g. neighbors of signal pixels);
    #: 3 = stored, identified as signal;
    DVR_STATUS = DVR_0 | DVR_1

    #: Pixel trigger information, TBD
    PIXEL_TRIGGER = PIXEL_TRIGGER_0 | PIXEL_TRIGGER_1 | PIXEL_TRIGGER_2

    @staticmethod
    def get_dvr_status(
        pixel_status: "int | np.integer | NDArray[np.integer]",
    ) -> int | np.integer | NDArray[np.integer]:
        """
        Return only the bits corresponding to the DVR_STATUS

        Parameters
        ----------
        pixel_status
            Bit field for one pixel, or an array of pixel-status bit fields from the
            event.

        Returns
        -------
        dvr_status: int or array[uint8]
            0 = pixel not stored
            1 = stored, passthrough (i.e. no DVR algorithm applied in R1->DL0 step)
            2 = stored, but not identified as signal (e.g. neighbors of signal pixels)
            3 = stored, identified as signal
        """
        return pixel_status & PixelStatus.DVR_STATUS

    @staticmethod
    def get_channel_info(
        pixel_status: "int | np.integer | NDArray[np.integer]",
    ) -> int | np.integer | NDArray[np.integer]:
        """
        Return only the bits corresponding to the channel info (high/low gain stored)

        Parameters
        ----------
        pixel_status
            Bit field for one pixel, or an array of pixel-status bit fields from the
            event.

        Returns
        -------
        channel_info: int or array[uint8]
            0 = pixel broken / disabled
            1 = only high gain read out
            2 = only low gain read out
            3 = both gains read out
        """
        gain_bits = PixelStatus.HIGH_GAIN_STORED | PixelStatus.LOW_GAIN_STORED
        return (pixel_status & gain_bits) >> 2

    @staticmethod
    def is_invalid(
        pixel_status: "int | np.integer | NDArray[np.integer]",
    ) -> bool | np.bool_ | NDArray[np.bool_]:
        """Return if pixel values are marked as invalid

        This is encoded in the data model as neither high gain nor low gain marked as stored

        Parameters
        ----------
        pixel_status
            Bit field for one pixel, or an array of pixel-status bit fields from the
            event.
        """
        gain_bits = PixelStatus.HIGH_GAIN_STORED | PixelStatus.LOW_GAIN_STORED
        return (pixel_status & gain_bits) == 0


class TelescopeConfigurationIndexContainer(Container):
    """Index to include for per-OB telescope configuration"""

    default_prefix = ""
    obs_id = obs_id_field()
    tel_id = tel_id_field()


class SubarrayEventIndexContainer(Container):
    """Index columns to include in event lists.

    Common to all data levels.
    """

    default_prefix = ""
    obs_id = obs_id_field()
    event_id = event_id_field()


class TelescopeEventIndexContainer(Container):
    """
    index columns to include in telescope-wise event lists

    Common to all data levels that have telescope-wise information.
    """

    default_prefix = ""
    obs_id = obs_id_field()
    event_id = event_id_field()
    tel_id = tel_id_field()


# Trigger containers
class TelescopeTriggerContainer(Container):
    """Telescope-level trigger information."""

    default_prefix = ""
    time = Field(
        NAN_TIME,
        description="Telescope trigger time",
        time_resolution=TimeResolution.HIGH,
    )
    n_trigger_pixels = Field(
        -1, description="Number of trigger groups (sectors) listed"
    )
    trigger_pixels = Field(None, description="pixels involved in the camera trigger")
    event_type = Field(EventType.UNKNOWN, description="Event type")


class SubarrayTriggerContainer(Container):
    """Subarray-level trigger information."""

    default_prefix = ""
    time = Field(
        NAN_TIME,
        description="central average time stamp",
        time_resolution=TimeResolution.HIGH,
    )
    tels_with_trigger = Field(
        None,
        description=(
            "List of telescope ids that triggered the array event."
            " This may contain telescopes that triggered, but could not read out"
            " data due to being in dead time (busy triggers)."
        ),
    )
    tels_with_data = Field(
        None,
        description="List of telescope ids that provided DL0 data for the array event",
    )
    event_type = Field(EventType.SUBARRAY, description="Event type")


class HillasParametersContainer(Container):
    """
    Store Hillas parameters in the telescope frame.

    The spherical frame is centered on the pointing direction. The centroid is given as
    longitude and latitude offsets in degrees.
    """

    default_prefix = "hillas"

    intensity = Field(nan, "Total integrated charge (often called 'size')")
    skewness = Field(nan, "Longitudinal asymmetry of the image")
    kurtosis = Field(
        nan,
        "measure of the longitudinal tailedness of the charges distribution (following Pearson's definition: equals 3.0 for a normal distribution)",
    )

    fov_lon = Field(
        nan * u.deg,
        "Centroid longitude angle in a spherical system centered on the pointing position",
        unit=u.deg,
    )
    fov_lat = Field(
        nan * u.deg,
        "Centroid latitude angle in a spherical system centered on the pointing position",
        unit=u.deg,
    )
    r = Field(nan * u.deg, "Radial coordinate of the centroid", unit=u.deg)
    phi = Field(nan * u.deg, "Polar coordinate of the centroid", unit=u.deg)

    length = Field(nan * u.deg, "standard deviation along the major-axis", unit=u.deg)
    length_uncertainty = Field(nan * u.deg, "uncertainty of length", unit=u.deg)
    width = Field(nan * u.deg, "standard spread along the minor-axis", unit=u.deg)
    width_uncertainty = Field(nan * u.deg, "uncertainty of width", unit=u.deg)
    psi = Field(
        nan * u.deg, "Orientation (angle) of major axis relative to X-axis", unit=u.deg
    )
    psi_uncertainty = Field(nan * u.deg, "uncertainty of psi", unit=u.deg)
    transverse_cog_uncertainty = Field(
        nan * u.deg,
        "uncertainty on the centroid along the transverse axis of the image",
        unit=u.deg,
    )


class LeakageContainer(Container):
    """
    Leakage image parameters.

    Fraction of signal in 1 or 2-pixel width border from the edge of the
    camera, measured in number of signal pixels or in intensity.
    """

    default_prefix = "leakage"

    pixels_width_1 = Field(
        nan, "fraction of pixels after cleaning that are in camera border of width=1"
    )
    pixels_width_2 = Field(
        nan, "fraction of pixels after cleaning that are in camera border of width=2"
    )
    intensity_width_1 = Field(
        np.float32(nan),
        "Intensity in photo-electrons after cleaning"
        " that are in the camera border of width=1 pixel",
    )
    intensity_width_2 = Field(
        np.float32(nan),
        "Intensity in photo-electrons after cleaning"
        " that are in the camera border of width=2 pixels",
    )


class ConcentrationContainer(Container):
    """
    Concentration image paraemters.

    Concentrations are ratios between light amount
    in certain areas of the image and the full image.
    """

    default_prefix = "concentration"
    cog = Field(nan, "Fraction of light within 1 pixel diameter of the COG")
    core = Field(nan, "Fraction of light within the 1-sigma Hillas ellipse boundary")
    pixel = Field(nan, "Fraction of light in the brightest pixel")


class TimingParametersContainer(Container):
    """
    Shower-axis time parameters computed in `~ctapipe.coordinates.TelescopeFrame`.

    Slope and Intercept of a linear regression of the arrival times
    along the shower main axis.
    """

    default_prefix = "timing"
    slope = Field(
        nan / u.deg, "Time gradient along the main shower axis (1/deg)", unit=1 / u.deg
    )
    intercept = Field(nan, "Arrival time at the COG (longitudinal = 0)")
    deviation = Field(
        nan,
        "Temporal dispersion around the linear model (RMSE)",
    )


class MorphologyContainer(Container):
    """Parameters related to pixels surviving image cleaning"""

    n_pixels = Field(-1, "Number of pixels surviving cleaning")
    n_islands = Field(-1, "Number of distinct pixel clusters (connected components)")
    n_small_islands = Field(-1, "Number of islands with size <= 2 pixels")
    n_medium_islands = Field(-1, "Number of islands with 3 <= size <= 50 pixels")
    n_large_islands = Field(-1, "Number of islands with size > 50 pixels")


class ImageStatisticsContainer(Container):
    """Descriptive statistics of the image."""

    max = Field(np.float32(nan), "Value of pixel with maximum intensity")
    min = Field(np.float32(nan), "Value of pixel with minimum intensity")
    mean = Field(np.float32(nan), "Mean intensity of pixels in the image")
    std = Field(
        np.float32(nan), "standard deviation of intensity of pixels in the image"
    )
    skewness = Field(
        nan, "Fisher skewness measuring the asymmetry of the intensity distribution)"
    )
    kurtosis = Field(
        nan,
        "Fisher kurtosis measuring the tailedness of the intensity distribution (equals 0.0 for a normal distribution)",
    )


class IntensityStatisticsContainer(ImageStatisticsContainer):
    """Descriptive statistics of the dl1 image."""

    default_prefix = "intensity"


class PeakTimeStatisticsContainer(ImageStatisticsContainer):
    """Descriptive statistics of the dl1 peak_time."""

    default_prefix = "peak_time"


class CoreParametersContainer(Container):
    """Telescope-wise shower's direction in the Tilted/Ground Frame"""

    default_prefix = "core"
    psi = Field(
        nan * u.deg, "Orientation of major axis in the Tilted/Ground Frame", unit="deg"
    )


class ImageParametersContainer(Container):
    """Collection of image parameters."""

    default_prefix = "params"
    hillas = Field(
        default_factory=HillasParametersContainer,
        description="Hillas Parameters",
    )
    timing = Field(
        default_factory=TimingParametersContainer,
        description="Timing Parameters",
        type=TimingParametersContainer,
    )
    leakage = Field(
        default_factory=LeakageContainer,
        description="Leakage Parameters",
    )
    concentration = Field(
        default_factory=ConcentrationContainer,
        description="Concentration Parameters",
    )
    morphology = Field(
        default_factory=MorphologyContainer, description="Image Morphology Parameters"
    )
    intensity_statistics = Field(
        default_factory=IntensityStatisticsContainer,
        description="Intensity image statistics",
    )
    peak_time_statistics = Field(
        default_factory=PeakTimeStatisticsContainer,
        description="Peak time image statistics",
    )
    core = Field(
        default_factory=CoreParametersContainer,
        description="Image direction in the Tilted/Ground Frame",
    )


class TelescopeDL1Container(Container):
    """Telescope-level DL1 information."""

    image = Field(
        None,
        "Numpy array of camera image, after waveform extraction."
        "Shape: (n_pixel) if n_channels is 1 or data is gain selected"
        "else: (n_channels, n_pixel)",
    )
    peak_time = Field(
        None,
        "Numpy array containing position of the peak of the pulse as determined by "
        "the extractor."
        "Shape: (n_pixel) if n_channels is 1 or data is gain selected"
        "else: (n_channels, n_pixel)",
    )
    image_mask = Field(
        None,
        "Boolean numpy array where True means the pixel has passed cleaning."
        " Shape: (n_pixel, )",
        dtype=np.bool_,
        ndim=1,
    )
    pixel_status = pixel_status_field()
    is_valid = Field(
        False,
        (
            "True if image extraction succeeded, False if failed "
            "or in the case of TwoPass methods, that the first "
            "pass only was returned."
        ),
    )
    parameters = Field(
        None, description="Image parameters", type=ImageParametersContainer
    )


class TelescopeR0Container(Container):
    """Telescope-level R0 information."""

    waveform = Field(
        None, ("numpy array containing ADC samples: (n_channels, n_pixels, n_samples)")
    )


class TelescopeR1Container(Container):
    """Telescope-level R1 information."""

    event_type = Field(EventType.UNKNOWN, "type of event", type=EventType)
    event_time = Field(NAN_TIME, "event timestamp", time_resolution=TimeResolution.HIGH)

    waveform = Field(
        None,
        (
            "numpy array containing a set of images, one per ADC sample"
            "Shape: (n_channels, n_pixels, n_samples)"
        ),
    )

    pixel_status = pixel_status_field()

    first_cell_id = Field(
        None,
        "Array of first cell ids of the readout chips. Only used by LST and SST.",
        dtype=np.uint16,
        ndim=1,
    )

    module_hires_local_clock_counter = Field(
        None,
        "Clock counter values of the camera modules. See R1 data model for details.",
        dtype=np.uint64,
        ndim=1,
    )

    pedestal_intensity = pedestal_intensity_field()

    calibration_monitoring_id = Field(
        None,
        "ID of the CalibrationMonitoringSet containing the applied pre-calibration parameters",
    )

    selected_gain_channel = Field(
        None,
        (
            "Numpy array containing the gain channel chosen for each pixel. "
            "Note: should be replaced by using ``pixel_status`` "
            "Shape: (n_pixels)"
        ),
    )

    pixel_time_shift = Field(
        None,
        (
            "Numpy array containing a time shift value in nanoseconds"
            " for each pixel and each gain, originating from the DRS4 sampling"
            " time interval inhomogeneity. This value must be subtracted from"
            " the reconstructed time to achieve uniform time response for all"
            " pixels. If the input data is gain selected, the pixel_time_shift"
            " is gain selected."
            " Shape: (num_channels, num_pixels)"
        ),
        dtype=np.float32,
        ndim=2,
    )


class DL0CameraContainer(Container):
    """
    Telescope-level DL0 information.

    See DL0 Data Model specification:
    https://redmine.cta-observatory.org/dmsf/files/17552/view
    """

    event_type = Field(EventType.UNKNOWN, "type of event", type=EventType)
    event_time = Field(NAN_TIME, "event timestamp", time_resolution=TimeResolution.HIGH)

    waveform = Field(
        None,
        (
            "numpy array containing data volume reduced "
            "p.e. samples"
            "(n_channels, n_pixels, n_samples). Note this may be a masked array, "
            "if pixels or time slices are zero-suppressed"
        ),
    )

    pixel_status = pixel_status_field()

    first_cell_id = Field(
        None,
        "Array of first cell ids of the readout chips. Only used by LST and SST.",
        dtype=np.uint16,
        ndim=1,
    )

    calibration_monitoring_id = Field(
        None,
        "ID of the CalibrationMonitoringSet containing the applied pre-calibration parameters",
    )

    pedestal_intensity = pedestal_intensity_field()

    selected_gain_channel = Field(
        None,
        (
            "Numpy array containing the gain channel chosen for each pixel. "
            "Note: this should be replaced by only using ``pixel_status`` "
            "Shape: (n_pixels)"
        ),
    )

    pixel_time_shift = Field(
        None,
        (
            "Numpy array containing a time shift value in nanoseconds"
            " for each pixel and each gain, originating from the DRS4 sampling"
            " time interval inhomogeneity. This value must be subtracted from"
            " the reconstructed time to achieve uniform time response for all"
            " pixels. If the input data is gain selected, the pixel_time_shift"
            " is gain selected."
            " Shape: (num_channels, num_pixels)"
        ),
        dtype=np.float32,
        ndim=2,
    )


class TelescopeDL0Container(Container):
    """Telescope trigger information and optional DL0 camera data."""

    trigger = Field(
        default_factory=TelescopeTriggerContainer,
        description="telescope trigger information",
    )
    camera = Field(None, description="DL0 camera data", type=DL0CameraContainer)


class SubarrayDL0Container(Container):
    """
    Subarray-level DL0 information.
    """

    trigger = Field(
        default_factory=SubarrayTriggerContainer,
        description="subarray trigger information",
    )


class TelescopeImpactParameterContainer(Container):
    """
    Impact Parameter computed from reconstructed or true shower geometry
    """

    default_prefix = "impact"

    distance = Field(
        nan * u.m, "distance of the telescope to the shower axis", unit=u.m
    )
    distance_uncert = Field(nan * u.m, "uncertainty in impact_parameter", unit=u.m)


# Simulation containers
class SimulatedShowerContainer(Container):
    """Store the Monte Carlo truth for one simulated air shower.

    The fields describe the primary particle, its energy and direction, the
    ground impact position, and the longitudinal development of the shower.
    Use these values as a reference for evaluating reconstruction.
    """

    default_prefix = "true"
    energy = Field(nan * u.TeV, "Simulated Energy", unit=u.TeV)
    alt = Field(nan * u.deg, "Simulated altitude", unit=u.deg)
    az = Field(nan * u.deg, "Simulated azimuth", unit=u.deg)
    core_x = Field(nan * u.m, "Simulated core position (x)", unit=u.m)
    core_y = Field(nan * u.m, "Simulated core position (y)", unit=u.m)
    h_first_int = Field(nan * u.m, "Height of first interaction", unit=u.m)
    x_max = Field(nan * u.g / u.cm**2, "Simulated Xmax value", unit=u.g / u.cm**2)
    starting_grammage = Field(
        nan * u.g / u.cm**2,
        "Grammage (mass overburden) where the particle was injected into the atmosphere",
        unit=u.g / u.cm**2,
    )
    shower_primary_id = Field(
        np.int16(np.iinfo(np.int16).max),
        "Simulated shower primary ID 0 (gamma), 1(e-),"
        "2(mu-), 100*A+Z for nucleons and nuclei,"
        "negative for antimatter.",
    )


class TelescopeSimulationContainer(Container):
    """
    Per-telescope simulations truths and derived parameters.
    """

    default_prefix = ""

    true_image_sum = Field(
        np.int32(-1), "Total number of detected Cherenkov photons in the camera"
    )
    true_image = Field(
        None,
        "Numpy array of camera image in PE as simulated before noise has been added. "
        "Shape: (n_pixel)",
        dtype=np.int32,
        ndim=1,
    )

    true_parameters = Field(
        None,
        description="Parameters derived from the true_image",
        type=ImageParametersContainer,
    )

    impact = Field(
        default_factory=TelescopeImpactParameterContainer,
        description="true impact parameter",
    )


class SubarraySimulationContainer(Container):
    """Store simulated shower truth at the subarray event level.

    The ``shower`` field holds the properties shared by all telescopes for
    this event. Telescope-specific simulation data are stored separately.
    """

    shower = Field(
        default_factory=SimulatedShowerContainer,
        description="True event information",
    )


# Reconstruction containers
class ReconstructedGeometryContainer(Container):
    """
    Standard output of algorithms reconstructing shower geometry
    """

    default_prefix = ""

    alt = Field(nan * u.deg, "reconstructed altitude", unit=u.deg)
    alt_uncert = Field(nan * u.deg, "reconstructed altitude uncertainty", unit=u.deg)
    az = Field(nan * u.deg, "reconstructed azimuth", unit=u.deg)
    az_uncert = Field(nan * u.deg, "reconstructed azimuth uncertainty", unit=u.deg)
    ang_distance_uncert = Field(
        nan * u.deg,
        "uncertainty radius of reconstructed altitude-azimuth position",
        unit=u.deg,
    )
    core_x = Field(
        nan * u.m, "reconstructed x coordinate of the core position", unit=u.m
    )
    core_y = Field(
        nan * u.m, "reconstructed y coordinate of the core position", unit=u.m
    )
    core_uncert_x = Field(
        nan * u.m,
        "reconstructed core position uncertainty along ground frame X axis",
        unit=u.m,
    )
    core_uncert_y = Field(
        nan * u.m,
        "reconstructed core position uncertainty along ground frame Y axis",
        unit=u.m,
    )
    core_tilted_x = Field(
        nan * u.m, "reconstructed x coordinate of the core position", unit=u.m
    )
    core_tilted_y = Field(
        nan * u.m, "reconstructed y coordinate of the core position", unit=u.m
    )
    core_tilted_uncert_x = Field(
        nan * u.m,
        "reconstructed core position uncertainty along tilted frame X axis",
        unit=u.m,
    )
    core_tilted_uncert_y = Field(
        nan * u.m,
        "reconstructed core position uncertainty along tilted frame Y axis",
        unit=u.m,
    )
    h_max = Field(
        nan * u.m,
        "reconstructed vertical height above sea level of the shower maximum",
        unit=u.m,
    )
    h_max_uncert = Field(nan * u.m, "uncertainty of h_max", unit=u.m)

    is_valid = Field(
        False,
        (
            "Geometry validity flag. True if the shower geometry"
            "was properly reconstructed by the algorithm"
        ),
    )
    average_intensity = Field(
        nan, "average intensity of the intensities used for reconstruction"
    )
    goodness_of_fit = Field(nan, "measure of algorithm success (if fit)")
    telescopes = Field(None, "Telescopes used if stereo, or None if Mono")


class ReconstructedEnergyContainer(Container):
    """
    Standard output of algorithms estimating energy
    """

    default_prefix = ""

    energy = Field(nan * u.TeV, "reconstructed energy", unit=u.TeV)
    energy_uncert = Field(nan * u.TeV, "reconstructed energy uncertainty", unit=u.TeV)
    is_valid = Field(
        False,
        (
            "energy reconstruction validity flag. True if "
            "the energy was properly reconstructed by the "
            "algorithm"
        ),
    )
    goodness_of_fit = Field(nan, "goodness of the algorithm fit")
    telescopes = Field(None, "Telescopes used if stereo, or None if Mono")


class ParticleClassificationContainer(Container):
    """
    Standard output of gamma/hadron classification algorithms
    """

    default_prefix = ""

    prediction = Field(
        nan,
        (
            " prediction of the classifier, defined between [0,1]"
            ", where values close to 1 mean that the positive class"
            " (e.g. gamma in gamma-ray analysis) is more likely"
        ),
    )
    is_valid = Field(False, "true if classification parameters are valid")
    goodness_of_fit = Field(nan, "goodness of the algorithm fit")
    telescopes = Field(None, "Telescopes used if stereo, or None if Mono")


class DispContainer(Container):
    """
    Standard output of disp reconstruction algorithms for origin reconstruction
    """

    default_prefix = "disp"

    parameter = Field(
        nan * u.deg, "reconstructed value for disp (= sign * norm)", unit=u.deg
    )
    sign_score = Field(
        nan,
        "Score for how certain the disp sign classification was."
        " 0 means completely uncertain, 1 means very certain.",
    )


class ReconstructedShowerContainer(Container):
    """
    Reconstructed shower information.

    May contain reconstructions of multiple algorithms for
    each property, mapping algorithm name to container.
    """

    geometry = Field(
        default_factory=partial(Map, ReconstructedGeometryContainer),
        description="map of algorithm to reconstructed shower parameters",
    )
    energy = Field(
        default_factory=partial(Map, ReconstructedEnergyContainer),
        description="map of algorithm to reconstructed energy parameters",
    )
    particle_type = Field(
        default_factory=partial(Map, ParticleClassificationContainer),
        description="map of algorithm to classification parameters",
    )

    @staticmethod
    def _warn_classification_deprecated():
        from ctapipe.utils.deprecation import CTAPipeDeprecationWarning

        warnings.warn(
            "The 'classification' field was renamed and will be deleted "
            "in future versions. Use "
            "'particle_type' instead. "
            "E.g. switch from 'event.dl2.classification' to "
            "'event.dl2.particle_type', or from "
            "'event.tel[tel_id].dl2.classification' to "
            "'event.tel[tel_id].dl2.particle_type'.",
            CTAPipeDeprecationWarning,
            stacklevel=3,
        )

    @property
    def classification(self) -> Map:
        """
        Return the particle type through its deprecated alias.

        Accessing this property emits a deprecation warning. Use
        `particle_type` to access the reconstruction results.
        """
        self._warn_classification_deprecated()
        return self.particle_type

    @classification.setter
    def classification(self, value: Map) -> None:
        self._warn_classification_deprecated()
        self.particle_type = value


class SubarrayDL2Container(ReconstructedShowerContainer):
    """
    DL2 subarray-wise information (reconstructed air shower properties)
    """


class TelescopeDL2Container(ReconstructedShowerContainer):
    """DL2 telescope-wise quantities"""

    impact = Field(
        default_factory=partial(Map, TelescopeImpactParameterContainer),
        description="map of algorithm to impact parameter info",
    )

    disp = Field(
        default_factory=partial(Map, DispContainer),
        description="map of algorithm to reconstructed disp parameters",
    )


# Pointing-related containers
class TelescopeStructurePointingContainer(Container):
    """
    Store the measured pointing of the telescope structure.

    The pointing is in local altitude and azimuth coordinates and comes from the
    telescope hardware, such as drive encoders.
    """

    default_prefix = "structure_pointing"
    azimuth = Field(
        nan * u.rad, "Raw azimuth measured by structure encoders", unit=u.rad
    )
    altitude = Field(
        nan * u.rad, "Raw altitude measured by structure encoders", unit=u.rad
    )


class TelescopeStructureDisplacementContainer(Container):
    """
    Store the offset between the nominal and actual telescope axes.

    The offset is given in local coordinates for a specified elevation, for example from
    a structural bending model.
    """

    default_prefix = "structure_displacement"
    delta_azimuth = Field(
        nan * u.rad,
        "Azimuth offset due to structure bending/deformation",
        unit=u.rad,
    )
    delta_altitude = Field(
        nan * u.rad,
        "Altitude offset due to structure bending/deformation",
        unit=u.rad,
    )


class CameraDisplacementContainer(Container):
    """
    Store the displacement and tilt of the camera.

    Both are relative to the nominal camera position in the telescope structure.
    """

    default_prefix = "camera_displacement"
    translation_x = Field(
        nan * u.m, "Camera displacement along X axis (horizontal)", unit=u.m
    )
    translation_y = Field(
        nan * u.m, "Camera displacement along Y axis (vertical)", unit=u.m
    )
    translation_z = Field(
        nan * u.m, "Camera displacement along optical Z axis (focal offset)", unit=u.m
    )
    rotation_x = Field(
        nan * u.rad, "Camera tilt angle around X axis (pitch)", unit=u.rad
    )
    rotation_y = Field(nan * u.rad, "Camera tilt angle around Y axis (yaw)", unit=u.rad)
    rotation_z = Field(
        nan * u.rad, "Camera rotation angle around optical Z axis (roll)", unit=u.rad
    )


class TelescopeCorrectedPointingContainer(Container):
    """
    Corrected for residual sky-pointing offsets pointing in local coordinates (Alt/Az).

    This container holds corrected pointing in local coordinates regardless of how they were
    derived (e.g. analytical StarTracker, auxiliary hardware devices,
    or a combination/fusion model).
    """

    default_prefix = "corrected_pointing"
    altitude = Field(nan * u.rad, "Residual Altitude offset correction", unit=u.rad)
    azimuth = Field(nan * u.rad, "Residual Azimuth offset correction", unit=u.rad)

    # Optional uncertainty tracking
    altitude_uncertainty = Field(nan * u.rad, "Uncertainty on Altitude", unit=u.rad)
    azimuth_uncertainty = Field(nan * u.rad, "Uncertainty on Azimuth", unit=u.rad)


class TelescopePointingContainer(Container):
    """
    Store the calibrated pointing of a single telescope.

    Use this pointing in reconstruction to transform between camera and sky coordinates.
    """

    default_prefix = "telescope_pointing"
    azimuth = Field(nan * u.rad, "Azimuth, measured N->E", unit=u.rad)
    altitude = Field(nan * u.rad, "Altitude", unit=u.rad)


class SubarrayPointingContainer(Container):
    """Subarray-level pointing information."""

    azimuth = Field(nan * u.rad, "Array pointing azimuth", unit=u.rad)
    altitude = Field(nan * u.rad, "Array pointing altitude", unit=u.rad)
    ra = Field(nan * u.rad, "Array pointing right ascension", unit=u.rad)
    dec = Field(nan * u.rad, "Array pointing declination", unit=u.rad)


class SubarrayMonitoringContainer(Container):
    """Subarray-level monitoring information."""

    pointing = Field(
        default_factory=SubarrayPointingContainer,
        description="Subarray pointing position.",
    )


# Environmental Monitoring containers
class WeatherMonitoringContainer(Container):
    """
    Environmental parameters at the observatory site.

    Note: Astronomical refraction derived from weather measurements SHALL ONLY
    be used when fitting star positions during offline optical pointing calibration.
    It SHALL NOT be applied during Cherenkov atmospheric shower direction reconstruction.
    """

    default_prefix = "weather"
    temperature = Field(
        nan * u.K, "Ambient air temperature at observatory site", unit=u.K
    )
    pressure = Field(
        nan * u.hPa, "Atmospheric pressure at observatory site", unit=u.hPa
    )
    relative_humidity = Field(
        nan,
        "Relative humidity fraction (0.0 to 1.0)",
    )


# Camera containers
class CameraCalibrationContainer(Container):
    """
    Storage of camera calibration coefficients for a given time.
    """

    time = Field(
        NAN_TIME,
        "validity time of the camera calibration coefficients.",
        time_resolution=TimeResolution.LOW,
    )
    pedestal_offset = Field(
        None,
        "Residual mean pedestal of the waveforms for each pixel."
        " This value is subtracted from the waveforms of each pixel before"
        " the pulse extraction. Shape: (n_channels, n_pixels)",
        ndim=2,
    )
    factor = Field(
        None,
        "Multiplicative coefficients for the calibration of extracted charge"
        " into physical units (e.g. photoelectrons or photons) for each pixel."
        " The coefficients include the relative correction between pixels to"
        " achieve a uniform charge response. Shape: (n_channels, n_pixels)",
        ndim=2,
    )
    time_shift = Field(
        None,
        "Additive coefficients for the timing correction before charge extraction"
        " for each pixel. Shape: (n_channels, n_pixels)",
        ndim=2,
    )
    outlier_mask = Field(
        None,
        "Boolean mask indicating which pixels are considered outliers."
        " Shape: (n_channels, n_pixels)",
        ndim=2,
        dtype=np.bool_,
    )
    is_valid = Field(
        False,
        (
            "True if the coefficients are valid, False if they are not valid or "
            "if a high fraction of faulty pixels exceeding the pre-defined threshold "
            "is detected during the time period."
        ),
    )


class StatisticsContainer(Container):
    """Container for descriptive statistics"""

    mean = Field(None, description="mean value")
    median = Field(None, description="median value")
    std = Field(None, description="standard deviation")
    q05 = Field(None, description="0.05 quantile")
    q10 = Field(None, description="0.10 quantile")
    q16 = Field(None, description="0.1587 quantile")
    q25 = Field(None, description="0.25 quantile")
    q68 = Field(None, description="0.68 quantile")
    q75 = Field(None, description="0.75 quantile")
    q84 = Field(None, description="0.8413 quantile")
    q90 = Field(None, description="0.90 quantile")
    q95 = Field(None, description="0.95 quantile")
    n_events = Field(
        None, description="Sample size used for the statistics calculation, if known."
    )


class ChunkContainer(Container):
    """Store values of a chunk"""

    time_start = Field(
        NAN_TIME,
        "high resolution start time of the chunk",
        time_resolution=TimeResolution.LOW,
    )
    time_end = Field(
        NAN_TIME,
        "high resolution end time of the chunk",
        time_resolution=TimeResolution.LOW,
    )
    event_id_start = Field(None, "event id of the first event of the chunk")
    event_id_end = Field(None, "event id of the last event of the chunk")
    outlier_mask = Field(None, "boolean mask indicating outliers in the chunk")
    is_valid = Field(False, "true if chunk values are valid")


# Containers cannot inherit from two field-defining Containers (ContainerMeta
# allocates __slots__ per class, giving an instance lay-out conflict). Subclass
# ChunkContainer and merge the StatisticsContainer fields instead; note that
# isinstance(..., StatisticsContainer) is therefore False.
# Warning: fields with the same name in both containers are overwritten silently
# by the StatisticsContainer definition, so keep the field names disjoint.
ChunkStatisticsContainer = type(
    "ChunkStatisticsContainer",
    (ChunkContainer,),
    {
        **StatisticsContainer.fields,
        "__module__": __name__,
        "__doc__": "Container for descriptive statistics of the chunk distribution",
    },
)


class ChunkHistogramContainer(ChunkContainer):
    """Container for histograms of the chunk distribution"""

    histogram = Field(None, "histogram of the chunk distribution")
    n_events = Field(None, description="Sample size used to fill the histogram.")


class PixelStatisticsContainer(Container):
    """
    Container for pixel statistics from flat-field and sky pedestal events
    """

    flatfield_image = Field(
        default_factory=StatisticsContainer,
        description="Statistical description from the image charge of flat-field event distributions",
    )
    flatfield_peak_time = Field(
        default_factory=StatisticsContainer,
        description="Statistical description from the peak arrival time of flat-field event distributions",
    )
    pedestal_image = Field(
        default_factory=StatisticsContainer,
        description="Statistical description from the image charge of pedestal event distributions",
    )


class CameraMonitoringContainer(Container):
    """
    Container for camera monitoring data
    """

    pixel_statistics = Field(
        default_factory=PixelStatisticsContainer,
        description="Pixel statistics from the flat-field and sky pedestal events",
    )

    coefficients = Field(
        default_factory=CameraCalibrationContainer,
        description="Camera calibration coefficients calculated from the monitoring data",
    )

    camera_displacement = Field(
        default=None,
        type=CameraDisplacementContainer,
        description="Displacement and tilt of the camera w.r.t. its nominal position in the telescope structure.",
    )


class TelescopeMonitoringContainer(Container):
    """
    Root container for telescope monitoring data (MON)
    """

    # create the camera container
    camera = Field(
        default_factory=CameraMonitoringContainer,
        description="Container for monitoring data for camera",
    )

    pointing = Field(
        default=None,
        type=TelescopePointingContainer,
        description="Telescope pointing positions",
    )


# Muon containers
class MuonRingContainer(Container):
    """Container for the result of a ring fit in telescope frame"""

    center_fov_lon = Field(
        nan * u.deg, "center (fov_lon) of the fitted muon ring", unit=u.deg
    )
    center_fov_lat = Field(
        nan * u.deg, "center (fov_lat) of the fitted muon ring", unit=u.deg
    )
    radius = Field(nan * u.deg, "radius of the fitted muon ring", unit=u.deg)
    center_fov_lon_err = Field(
        nan * u.deg, "center (fov_lon) of the fitted muon ring error", unit=u.deg
    )
    center_fov_lat_err = Field(
        nan * u.deg, "center (fov_lat) of the fitted muon ring error", unit=u.deg
    )
    radius_err = Field(nan * u.deg, "radius of the fitted muon ring error", unit=u.deg)
    center_phi = Field(
        nan * u.deg, "Angle of ring center within camera plane", unit=u.deg
    )
    center_distance = Field(
        nan * u.deg, "Distance from the ring center to camera center", unit=u.deg
    )


class MuonEfficiencyContainer(Container):
    """Container for the result of the MuonIntensityFitter"""

    width = Field(nan * u.deg, "width of the muon ring in degrees")
    impact = Field(nan * u.m, "distance of muon impact position from center of mirror")
    impact_x = Field(nan * u.m, "impact parameter x position")
    impact_y = Field(nan * u.m, "impact parameter y position")
    optical_efficiency = Field(nan, "optical efficiency muon")
    is_valid = Field(False, "True if the fit converged successfully")
    parameters_at_limit = Field(
        False, "True if any bounded parameter was fitted close to a bound"
    )
    likelihood_value = Field(nan, "cost function value at the minimum")


class MuonParametersContainer(Container):
    """Container for muon-ring-related image parameters"""

    containment = Field(nan, "containment of the ring inside the camera")
    completeness = Field(
        nan,
        "Complenetess of the muon ring"
        ", estimated by dividing the ring into segments"
        " and counting segments above a threshold",
    )
    intensity_ratio = Field(nan, "Intensity ratio of pixels in the ring to all pixels")
    mean_squared_error = Field(
        nan * u.deg**2,
        "MSE of the deviation of all pixels after cleaning from the ring fit",
    )
    ring_intensity = Field(
        nan, "Sum of the pixel charges inside the integration area around a ring"
    )
    intensity_outside_ring = Field(nan, "Sum of the pixel charges outside the ring")
    n_pixels_in_ring = Field(
        -1,
        "Number of pixels inside the ring integration area that passed the cleaning",
    )
    mean_intensity_outside_ring = Field(
        nan,
        "Mean intensity of pixels inside the region limited by ring integration width and outer ring width.",
    )
    radial_std_dev = Field(
        nan * u.deg,
        "Standard deviation of the radial light distribution.",
    )
    skewness = Field(nan, "Skewness of the light distribution along the ring radius.")
    excess_kurtosis = Field(
        nan, "Excess kurtosis of the light distribution along the ring radius."
    )


class MuonContainer(Container):
    """
    Container for muon analysis
    """

    ring = Field(default_factory=MuonRingContainer, description="muon ring fit")
    parameters = Field(
        default_factory=MuonParametersContainer, description="muon parameters"
    )
    efficiency = Field(
        default_factory=MuonEfficiencyContainer, description="muon efficiency"
    )


class TelescopeEventContainer(Container):
    """Single-telescope data. Absent data levels are represented by ``None``."""

    index = Field(
        default_factory=TelescopeEventIndexContainer,
        description="event indexing information",
    )

    simulation = Field(
        None,
        description="Simulated Event Information",
        type=TelescopeSimulationContainer,
    )

    r0 = Field(None, description="Raw Data", type=TelescopeR0Container)
    r1 = Field(None, description="R1 Calibrated Data", type=TelescopeR1Container)
    dl0 = Field(
        None,
        type=TelescopeDL0Container,
        description="DL0 Data Volume Reduced Data",
    )
    dl1 = Field(
        None, description="DL1 images and parameters", type=TelescopeDL1Container
    )
    dl2 = Field(
        None,
        type=TelescopeDL2Container,
        description="DL2 reconstructed event properties",
    )
    count = Field(0, description="number of events processed")
    monitoring = Field(
        default_factory=TelescopeMonitoringContainer,
        description="container for event-wise monitoring data (MON)",
    )
    muon = Field(
        None, description="Container for muon analysis results", type=MuonContainer
    )


class SubarrayEventContainer(Container):
    """All event information, with ``None`` for absent data levels."""

    count = Field(0, description="number of events processed")

    index = Field(
        default_factory=SubarrayEventIndexContainer,
        description="event indexing information",
    )

    simulation = Field(
        None,
        description="Simulated Event Information",
        type=SubarraySimulationContainer,
    )

    dl0 = Field(
        None,
        type=SubarrayDL0Container,
        description="DL0 subarray wide information",
    )

    dl2 = Field(
        None,
        type=SubarrayDL2Container,
        description="DL2 reconstructed event properties",
    )

    monitoring = Field(
        default_factory=SubarrayMonitoringContainer,
        description="Subrray monitoring information",
    )

    tel = Field(
        default_factory=partial(Map, TelescopeEventContainer),
        description="Telescope Events",
    )

    def validate_data_levels(self) -> None:
        """Require the same data levels and DL1 products for every telescope.

        Missing information within a present data level is allowed. Images and
        image parameters are checked separately to support either DL1 sublevel.
        Subarray and telescope DL2 are independent.

        Raises
        ------
        ValueError
            If a data level or DL1 product is present for only some telescopes.
        """
        paths = (
            "r0",
            "r1",
            "dl0",
            "dl0.camera",
            "dl1",
            "dl1.image",
            "dl1.parameters",
            "dl2",
            "muon",
        )
        for path in paths:
            present = []
            absent = []
            for tel_id, tel_event in self.tel.items():
                value = tel_event
                for name in path.split("."):
                    value = getattr(value, name) if value is not None else None
                (present if value is not None else absent).append(tel_id)
            if present and absent:
                raise ValueError(
                    f"Inconsistent telescope data: {path} is present for telescopes "
                    f"{present} but missing for telescopes {absent}"
                )


class SchedulingBlockContainer(Container):
    """Stores information about the scheduling block.

    This is a simplified version of the SB model, only storing what is necessary for analysis.
    From :cite:p:`cta-sb-ob-data-model`.
    """

    default_prefix = ""

    sb_id = Field(UNKNOWN_ID, "Scheduling block ID", type=np.uint64)
    sb_type = Field(
        SchedulingBlockType.UNKNOWN,
        description="Type of scheduling block",
        type=SchedulingBlockType,
    )
    producer_id = Field(
        "unknown",
        "Origin of the sb_id, i.e. name of the telescope site or 'simulation'",
        type=str,
    )
    observing_mode = Field(
        ObservingMode.UNKNOWN,
        "Defines how observations within the Scheduling Block are distributed in space",
        type=ObservingMode,
    )
    pointing_mode = Field(
        PointingMode.UNKNOWN, "Defines how the telescope drives move", type=PointingMode
    )


class ObservationBlockContainer(Container):
    """Stores information about the observation"""

    default_prefix = ""
    obs_id = obs_id_field()
    sb_id = Field(UNKNOWN_ID, "ID of the parent SchedulingBlock", type=np.uint64)
    producer_id = Field(
        "unknown",
        "Origin of the obs_id, i.e. name of the telescope site or 'simulation'",
        type=str,
    )

    state = Field(
        ObservationBlockState.UNKNOWN, "State of this OB", type=ObservationBlockState
    )

    subarray_pointing_lat = Field(
        nan * u.deg,
        "latitude of the nominal center coordinate of this observation",
        unit=u.deg,
    )

    subarray_pointing_lon = Field(
        nan * u.deg,
        "longitude of the nominal center coordinate of this observation",
        unit=u.deg,
    )

    subarray_pointing_frame = Field(
        CoordinateFrameType.UNKNOWN,
        (
            "Frame in which the subarray_target is non-moving. If the frame is ALTAZ, "
            "the meaning of (lon,lat) is (azimuth, altitude) while for ICRS it is "
            "(right-ascension, declination)"
        ),
        type=CoordinateFrameType,
    )

    scheduled_duration = Field(
        nan * u.min, "expected duration from scheduler", unit=u.min
    )
    scheduled_start_time = Field(
        NAN_TIME,
        "expected start time from scheduler",
        time_resolution=TimeResolution.LOW,
    )
    actual_start_time = Field(
        NAN_TIME, "true start time", time_resolution=TimeResolution.LOW
    )
    actual_duration = Field(nan * u.min, "true duration", unit=u.min)


class SimulationConfigContainer(Container):
    """
    Configuration parameters of the simulation
    """

    run_number = Field(np.int32(-1), description="Original sim_telarray run number")
    corsika_version = Field(nan, description="CORSIKA version * 1000")
    simtel_version = Field(nan, description="sim_telarray version * 1000")
    energy_range_min = Field(
        nan * u.TeV,
        description="Lower limit of energy range of primary particle",
        unit=u.TeV,
    )
    energy_range_max = Field(
        nan * u.TeV,
        description="Upper limit of energy range of primary particle",
        unit=u.TeV,
    )
    prod_site_B_total = Field(
        nan * u.uT, description="total geomagnetic field", unit=u.uT
    )
    prod_site_B_declination = Field(
        nan * u.rad, description="magnetic declination", unit=u.rad
    )
    prod_site_B_inclination = Field(
        nan * u.rad, description="magnetic inclination", unit=u.rad
    )
    prod_site_alt = Field(
        nan * u.m, description="height of observation level", unit=u.m
    )
    spectral_index = Field(nan, description="Power-law spectral index of spectrum")
    shower_prog_start = Field(
        nan, description="Time when shower simulation started, CORSIKA: only date"
    )
    shower_prog_id = Field(nan, description="CORSIKA=1, ALTAI=2, KASCADE=3, MOCCA=4")
    detector_prog_start = Field(
        nan, description="Time when detector simulation started"
    )
    detector_prog_id = Field(nan, description="simtelarray=1")
    n_showers = Field(nan, description="Number of showers simulated")
    shower_reuse = Field(nan, description="Numbers of uses of each shower")
    max_alt = Field(nan * u.rad, description="Maximum shower altitude", unit=u.rad)
    min_alt = Field(nan * u.rad, description="Minimum shower altitude", unit=u.rad)
    max_az = Field(nan * u.rad, description="Maximum shower azimuth", unit=u.rad)
    min_az = Field(nan * u.rad, description="Minimum shower azimuth", unit=u.rad)
    diffuse = Field(False, description="Diffuse Mode On/Off")
    max_viewcone_radius = Field(
        nan * u.deg, description="Maximum viewcone radius", unit=u.deg
    )
    min_viewcone_radius = Field(
        nan * u.deg, description="Minimum viewcone radius", unit=u.deg
    )
    max_scatter_range = Field(nan * u.m, description="Maximum scatter range", unit=u.m)
    min_scatter_range = Field(nan * u.m, description="Minimum scatter range", unit=u.m)
    core_pos_mode = Field(
        nan, description="Core Position Mode (0=Circular, 1=Rectangular)"
    )
    atmosphere = Field(nan * u.m, description="Atmospheric model number")
    corsika_iact_options = Field(
        nan, description="CORSIKA simulation options for IACTs"
    )
    corsika_low_E_model = Field(
        nan, description="CORSIKA low-energy simulation physics model"
    )
    corsika_high_E_model = Field(
        nan,
        "CORSIKA physics model ID for high energies "
        "(1=VENUS, 2=SIBYLL, 3=QGSJET, 4=DPMJET, 5=NeXus, 6=EPOS) ",
    )
    corsika_bunchsize = Field(nan, description="Number of Cherenkov photons per bunch")
    corsika_wlen_min = Field(
        nan * u.m, description="Minimum wavelength of cherenkov light", unit=u.nm
    )
    corsika_wlen_max = Field(
        nan * u.m, description="Maximum wavelength of cherenkov light", unit=u.nm
    )
    corsika_low_E_detail = Field(
        nan, description="More details on low E interaction model (version etc.)"
    )
    corsika_high_E_detail = Field(
        nan, description="More details on high E interaction model (version etc.)"
    )

    nsb_scaling_factor = Field(
        None, description="Simulated NSB as multiple of the nominal dark night NSB."
    )


class TelescopeSimulationConfigurationContainer(Container):
    """Simulation configuration for a telescope in an observation block."""

    default_prefix = ""

    random_mono_probability = Field(
        nan,
        description=(
            "Probability that a telescope trigger passes stereo selection "
            "as a random mono event. NaN if unavailable."
        ),
    )


class SimulatedShowerDistribution(Container):
    """
    Store the simulated shower counts in energy and core distance bins.

    The counts form a two-dimensional histogram.
    """

    default_prefix = ""

    obs_id = obs_id_field()
    hist_id = Field(-1, description="Histogram ID")
    n_entries = Field(-1, description="Number of entries in the histogram")
    bins_energy = Field(
        None,
        description="array of energy bin lower edges, as in np.histogram",
        unit=u.TeV,
    )
    bins_core_dist = Field(
        None,
        description="array of core-distance bin lower edges, as in np.histogram",
        unit=u.m,
    )
    histogram = Field(
        None, description="array of histogram entries, size (n_bins_x, n_bins_y)"
    )


# ACE calibration instruments containers
class FRAMMonitoringContainer(Container):
    """
    Aerosol optical depth measured by the FRAM telescope.

    One entry per FRAM image, fields are 1D arrays over the Voronoi
    cells of that image.
    """

    default_prefix = "fram"
    ra = Field(None, "Right ascension of the Voronoi cell", unit=u.rad, ndim=1)
    dec = Field(None, "Declination of the Voronoi cell", unit=u.rad, ndim=1)
    aerosol_optical_depth = Field(
        None, "Slant aerosol optical depth per Voronoi cell", ndim=1
    )
    aerosol_optical_depth_uncertainty = Field(
        None, "Uncertainty on the slant aerosol optical depth per Voronoi cell", ndim=1
    )
    zero_point = Field(nan, "Photometric zero point magnitude of the image")
    peak_wavelength = Field(nan * u.nm, "Peak wavelength of the filter used", unit=u.nm)
    image_id = Field(-1, "FRAM image identifier")
    observation_id = Field(-1, "FRAM internal observation identifier")
