"""Read ctapipe HDF5 event data and its observation metadata.

`HDF5EventSource` assembles event containers from stored waveform, image,
parameter, and reconstruction tables where available. The module can also
identify which data levels a file contains and load its atmospheric profile.
"""

import logging
import warnings
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np
import tables
from astropy.table import QTable
from astropy.utils.decorators import lazyproperty
from traitlets.config import Config

from ctapipe.core.component import Component

from ..atmosphere import AtmosphereDensityProfile
from ..containers import (
    ConcentrationContainer,
    CoordinateFrameType,
    DispContainer,
    HillasParametersContainer,
    ImageParametersContainer,
    IntensityStatisticsContainer,
    LeakageContainer,
    MorphologyContainer,
    MuonContainer,
    MuonEfficiencyContainer,
    MuonParametersContainer,
    MuonRingContainer,
    ObservationBlockContainer,
    ParticleClassificationContainer,
    PeakTimeStatisticsContainer,
    ReconstructedEnergyContainer,
    ReconstructedGeometryContainer,
    SchedulingBlockContainer,
    SimulatedShowerContainer,
    SimulatedShowerDistribution,
    SimulationConfigContainer,
    SubarrayDL0Container,
    SubarrayDL2Container,
    SubarrayEventContainer,
    SubarrayEventIndexContainer,
    SubarraySimulationContainer,
    SubarrayTriggerContainer,
    TelescopeConfigurationIndexContainer,
    TelescopeDL0Container,
    TelescopeDL1Container,
    TelescopeDL2Container,
    TelescopeEventContainer,
    TelescopeEventIndexContainer,
    TelescopeImpactParameterContainer,
    TelescopePointingContainer,
    TelescopeR1Container,
    TelescopeSimulationConfigurationContainer,
    TelescopeSimulationContainer,
    TelescopeTriggerContainer,
    TimingParametersContainer,
)
from ..core import Container, Field, Provenance
from ..core.traits import UseEnum
from ..exceptions import InputMissing
from ..instrument import SubarrayDescription
from ..instrument.optics import FocalLengthKind
from ..utils import IndexFinder
from ..utils.deprecation import CTAPipeDeprecationWarning
from .astropy_helpers import read_table
from .datalevels import DataLevel
from .eventsource import EventSource
from .hdf5dataformat import (
    ATMOSPHERE_DENSITY_PROFILE_TABLE,
    DL0_SUBARRAY_TRIGGER_TABLE,
    DL0_TEL_POINTING_GROUP,
    DL0_TEL_TRIGGER_TABLE,
    DL1_SUBARRAY_TRIGGER_TABLE,
    DL1_TEL_IMAGES_GROUP,
    DL1_TEL_MUON_GROUP,
    DL1_TEL_PARAMETERS_GROUP,
    DL1_TEL_POINTING_GROUP,
    DL1_TEL_TRIGGER_TABLE,
    DL2_GROUP,
    DL2_SUBARRAY_GROUP,
    DL2_TEL_GROUP,
    FIXED_POINTING_GROUP,
    OBSERVATION_BLOCK_TABLE,
    R1_TEL_GROUP,
    SCHEDULING_BLOCK_TABLE,
    SHOWER_DISTRIBUTION_TABLE,
    SIMULATION_GROUP,
    SIMULATION_IMPACT_GROUP,
    SIMULATION_PARAMETERS_GROUP,
    SIMULATION_RUN_TABLE,
    SIMULATION_SHOWER_TABLE,
    SIMULATION_TEL_TABLE,
    SIMULATION_TELESCOPE_CONFIG_GROUP,
)
from .hdf5tableio import HDF5TableReader, get_column_attrs
from .metadata import (
    CTAO_METADATA_VERSION_KEY,
    get_compatible_metadata_versions,
    read_ctao_metadata,
)

if TYPE_CHECKING:
    from ctapipe.core.tool import Tool

__all__ = ["HDF5EventSource"]


logger = logging.getLogger(__name__)


DL2_CONTAINERS = {
    "energy": ReconstructedEnergyContainer,
    "geometry": ReconstructedGeometryContainer,
    "particle_type": ParticleClassificationContainer,
    "impact": TelescopeImpactParameterContainer,
    "disp": DispContainer,
}


COMPATIBLE_DATA_MODEL_VERSIONS = [
    "v4.0.0",
    "v5.0.0",
    "v5.1.0",
    "v6.0.0",
    "v7.0.0",
    "v7.1.0",
    "v7.2.0",
    "v7.3.0",
    "v7.4.0",
    "v7.5.0",
    "v7.6.0",
    "v7.7.0",
    "v8.0.0",
    "v8.1.0",
]


def get_hdf5_datalevels(h5file: tables.File | str | Path) -> tuple[DataLevel, ...]:
    """Get the data levels present in the hdf5 file

    Parameters
    ----------
    h5file
        ctapipe HDF5 event file, as a path or open PyTables handle.
    """
    datalevels = []

    with ExitStack() as stack:
        if not isinstance(h5file, tables.File):
            h5file = stack.enter_context(tables.open_file(h5file))

        if R1_TEL_GROUP in h5file.root:
            datalevels.append(DataLevel.R1)

        if DL1_TEL_IMAGES_GROUP in h5file.root:
            datalevels.append(DataLevel.DL1_IMAGES)

        if DL1_TEL_PARAMETERS_GROUP in h5file.root:
            datalevels.append(DataLevel.DL1_PARAMETERS)

        if DL1_TEL_MUON_GROUP in h5file.root:
            datalevels.append(DataLevel.DL1_MUON)

        if DL2_GROUP in h5file.root:
            datalevels.append(DataLevel.DL2)

    return tuple(datalevels)


def read_atmosphere_density_profile(
    h5file: tables.File, path=ATMOSPHERE_DENSITY_PROFILE_TABLE
):
    """Read an atmospheric density profile from an HDF5 table.

    Parameters
    ----------
    h5file : tables.File
        file handle of HDF5 file
    path : str
        path in the file where the serialized model is stored as an
        astropy.table.Table

    Returns
    -------
    AtmosphereDensityProfile or None
        Deserialized profile, or None if the table is missing.
    """
    if path not in h5file:
        return None

    table = read_table(h5file=h5file, path=path)
    return AtmosphereDensityProfile.from_table(table)


class HDF5EventSource(EventSource):
    """
    Event source for files in the ctapipe DL1 format.

    For general information about the concept of event sources,
    take a look at the parent class ctapipe.io.EventSource.

    To use this event source, create an instance of this class
    specifying the file to be read.

    Looping over the EventSource yields events from the _generate_events
    method. An event equals an SubarrayEventContainer instance.
    See ctapipe.containers.SubarrayEventContainer for details.

    Parameters
    ----------
    input_url
        Path to the HDF5 event file. With None, use the configured input path.
    config
        Configuration to use when no parent is provided.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    **kwargs
        Trait values that override the configuration. For example, restrict the
        telescope IDs with ``allowed_tels``.

    Attributes
    ----------
    input_url: str
        Path to the input event file.
    file: tables.File
        File object
    metadata: ctao_datamodel.models.dataproducts.Product
        Validated CTAO product metadata read from the file. Legacy ctapipe
        metadata is converted to the current model.
    obs_ids: list
        Observation ids of the recorded runs. For unmerged files, this
        should only contain a single number.
    subarray: ctapipe.instrument.SubarrayDescription
        The subarray configuration of the recorded run.
    datalevels: Tuple
        One or both of ctapipe.io.datalevels.DataLevel.DL1_IMAGES
        and ctapipe.io.datalevels.DataLevel.DL1_PARAMETERS
        depending on the information present in the file.
    is_simulation: Boolean
        Whether the events are simulated or observed.
    simulation_configs: Dict
        Mapping of obs_id to ctapipe.containers.SimulationConfigContainer
        if the file contains simulated events.
    has_simulated_dl1: Boolean
        Whether the file contains simulated camera images and/or
        image parameters evaluated on these.
    """

    focal_length_choice = UseEnum(
        FocalLengthKind,
        default_value=FocalLengthKind.EFFECTIVE,
        help=(
            "If both nominal and effective focal lengths are available, "
            " which one to use for the `~ctapipe.coordinates.CameraFrame` attached"
            " to the `~ctapipe.instrument.CameraGeometry` instances in the"
            " `~ctapipe.instrument.SubarrayDescription` which will be used in"
            " CameraFrame to TelescopeFrame coordinate transforms."
            " The 'nominal' focal length is the one used during "
            " the simulation, the 'effective' focal length is computed using specialized "
            " ray-tracing from a point light source"
        ),
    ).tag(config=True)

    def __init__(
        self,
        input_url: str | Path | None = None,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> None:
        """
        EventSource for dl1 files in the standard DL1 data format

        Parameters
        ----------
        input_url
            Path of the file to load
        config
            Configuration specified by config file or cmdline arguments.
            Used to set traitlet values.
            Set to None if no configuration to pass.
        parent
            Parent from which the config is used. Mutually exclusive with config
        **kwargs
            Trait values that override the configuration.
        """
        super().__init__(input_url=input_url, config=config, parent=parent, **kwargs)

        if self.input_url is None:
            raise InputMissing(
                "Specifying input_url directly or via config is required."
            )

        self.file_ = tables.open_file(self.input_url)
        self.metadata = read_ctao_metadata(self.file_)
        Provenance().add_input_file(
            str(self.input_url),
            role="Event",
            reference_meta=self.metadata.model_dump(mode="json"),
        )

        self._full_subarray = SubarrayDescription.from_hdf(
            self.input_url,
            focal_length_choice=self.focal_length_choice,
        )

        if self.allowed_tels:
            self._subarray = self._full_subarray.select_subarray(self.allowed_tels)
        else:
            self._subarray = self._full_subarray
        self._simulation_configs = self._parse_simulation_configs()
        (
            self._scheduling_block,
            self._observation_block,
        ) = self._parse_sb_and_ob_configs()

        version = self.metadata.model.version
        self.datamodel_version = tuple(map(int, version.lstrip("v").split(".")))
        self._obs_ids = tuple(
            self.file_.root.configuration.observation.observation_block.col("obs_id")
        )
        pointing_key = FIXED_POINTING_GROUP
        # for ctapipe <0.21
        legacy_pointing_key = DL1_TEL_POINTING_GROUP
        self._legacy_tel_pointing_finders = {}
        self._legacy_tel_pointing_tables = {}

        self._constant_telescope_pointing = {}
        if pointing_key in self.file_.root:
            for h5table in self.file_.root[pointing_key]._f_iter_nodes("Table"):
                tel_id = int(h5table._v_name.partition("tel_")[-1])
                table = QTable(read_table(self.file_, h5table._v_pathname), copy=False)
                table.add_index("obs_id")
                self._constant_telescope_pointing[tel_id] = table
        elif legacy_pointing_key in self.file_.root:
            self.log.info(
                "Found file written using ctapipe<0.21, using legacy pointing information"
            )
            for node in self.file_.root[legacy_pointing_key]:
                tel_id = int(node.name.removeprefix("tel_"))
                table = QTable(read_table(self.file_, node._v_pathname), copy=False)
                self._legacy_tel_pointing_tables[tel_id] = table
                self._legacy_tel_pointing_finders[tel_id] = IndexFinder(
                    table["time"].mjd
                )

        self._simulated_shower_distributions = (
            self._read_simulated_shower_distributions()
        )

    def _read_simulated_shower_distributions(self):
        if SHOWER_DISTRIBUTION_TABLE not in self.file_.root:
            return {}

        reader = HDF5TableReader(self.file_).read(
            SHOWER_DISTRIBUTION_TABLE, containers=SimulatedShowerDistribution
        )
        return {dist.obs_id: dist for dist in reader}

    @property
    @override
    def simulated_shower_distributions(self) -> dict[int, SimulatedShowerDistribution]:
        return self._simulated_shower_distributions

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @override
    def close(self) -> None:
        self.file_.close()

    @staticmethod
    @override
    def is_compatible(file_path: str | Path) -> bool:
        path = Path(file_path).expanduser()
        if not path.is_file():
            return False

        with path.open("rb") as f:
            magic_number = f.read(8)

        if magic_number != b"\x89HDF\r\n\x1a\n":
            return False

        with tables.open_file(path) as f:
            metadata = f.root._v_attrs

            # First check compatible metadata versions
            compatible_versions = get_compatible_metadata_versions()

            if (
                CTAO_METADATA_VERSION_KEY in metadata._v_attrnames
                and metadata[CTAO_METADATA_VERSION_KEY] not in compatible_versions
            ):
                metadata_version = metadata[CTAO_METADATA_VERSION_KEY]

                logger.error(
                    "File is a ctapipe HDF5 file but has unsupported CTAO metadata"
                    f" version {metadata_version}, supported versions are {compatible_versions}."
                    " The installed ctao-datamodel package cannot migrate this metadata"
                    " version to the current version."
                )
                return False

            # data model version: current metadata first, then legacy fallback
            if "model.version" in metadata._v_attrnames:
                version = metadata["model.version"]
            elif "CTA PRODUCT DATA MODEL VERSION" in metadata._v_attrnames:
                version = metadata["CTA PRODUCT DATA MODEL VERSION"]
            else:
                return False

            if version not in COMPATIBLE_DATA_MODEL_VERSIONS:
                logger.error(
                    "File is a ctapipe HDF5 file but has unsupported data model"
                    f" version {version}"
                    f", supported versions are {COMPATIBLE_DATA_MODEL_VERSIONS}."
                    " You may need to downgrade ctapipe (if the file version is older)"
                    ", update ctapipe (if the file version is newer) or"
                    " reproduce the file with your current ctapipe version."
                )
                return False

            # we can now read both R1 and DL1
            has_sim = SIMULATION_TEL_TABLE in f.root
            has_trigger = any(
                table in f
                for table in (
                    DL0_SUBARRAY_TRIGGER_TABLE,
                    DL0_TEL_TRIGGER_TABLE,
                    DL1_SUBARRAY_TRIGGER_TABLE,
                    DL1_TEL_TRIGGER_TABLE,
                )
            )

            datalevels = get_hdf5_datalevels(f)

            if not any(
                [
                    datalevels,
                    has_sim,
                    has_trigger,
                ]
            ):
                return False

        return True

    @property
    def is_simulation(self) -> bool:
        """
        True for files with a simulation group at the root of the file.
        """
        return SIMULATION_GROUP in self.file_.root

    @property
    def has_simulated_dl1(self) -> bool:
        """
        True for files with telescope-wise event information in the simulation group
        """
        if self.is_simulation:
            if "telescope" in self.file_.root.simulation.event:
                return True
        return False

    @lazyproperty
    def has_muon_parameters(self) -> bool:
        """
        True for files that contain muon parameters
        """
        return DL1_TEL_MUON_GROUP in self.file_.root

    @property
    @override
    def subarray(self) -> SubarrayDescription:
        return self._subarray

    @lazyproperty
    @override
    def datalevels(self) -> tuple[DataLevel, ...]:
        return get_hdf5_datalevels(self.file_)

    @lazyproperty
    @override
    def atmosphere_density_profile(self) -> AtmosphereDensityProfile:
        return read_atmosphere_density_profile(self.file_)

    @property
    @override
    def obs_ids(self) -> list[int]:
        return self._obs_ids

    @property
    @override
    def scheduling_blocks(self) -> dict[int, SchedulingBlockContainer]:
        return self._scheduling_block

    @property
    @override
    def observation_blocks(self) -> dict[int, ObservationBlockContainer]:
        return self._observation_block

    @property
    def simulation_config(self) -> dict[int, SimulationConfigContainer]:
        """
        Return the simulation configuration for each observation ID.
        """
        return self._simulation_configs

    @lazyproperty
    def telescope_simulation_config(
        self,
    ) -> dict[int, dict[int, TelescopeSimulationConfigurationContainer]]:
        """Telescope simulation configurations indexed by obs_id, then tel_id."""
        if SIMULATION_TELESCOPE_CONFIG_GROUP not in self.file_:
            return {}

        reader = HDF5TableReader(self.file_)
        configs = {}
        for tel_id in self.subarray.tel:
            path = f"{SIMULATION_TELESCOPE_CONFIG_GROUP}/tel_{tel_id:03d}"
            if path not in self.file_:
                continue

            for index, config in reader.read(
                path,
                containers=(
                    TelescopeConfigurationIndexContainer,
                    TelescopeSimulationConfigurationContainer,
                ),
            ):
                configs.setdefault(index.obs_id, {})[tel_id] = config

        return configs

    def __len__(self):
        trigger_table = DL0_SUBARRAY_TRIGGER_TABLE

        # backwards compatibility with data format < 8
        old = DL1_SUBARRAY_TRIGGER_TABLE
        if old in self.file_.root:
            trigger_table = old

        n_events = len(self.file_.root[trigger_table])
        if self.max_events is not None:
            return min(n_events, self.max_events)
        return n_events

    def _parse_simulation_configs(self):
        """
        Read the simulation configurations from the file.

        Read the run configuration from ``self.file_.root.configuration.simulation.run``
        so that each event can be matched to its header.
        """

        # Just returning next(reader) would work as long as there are no merged files
        # The reader ignores obs_id making the setup somewhat tricky
        # This is ugly but supports multiple headers so each event can have
        # the correct mcheader assigned by matching the obs_id
        # Alternatively this becomes a flat list
        # and the obs_id matching part needs to be done in _generate_events()
        class ObsIdContainer(Container):
            default_prefix = ""
            obs_id = Field(-1)

        if SIMULATION_GROUP in self.file_.root.configuration:
            reader = HDF5TableReader(self.file_).read(
                SIMULATION_RUN_TABLE,
                containers=(SimulationConfigContainer, ObsIdContainer),
            )
            return {index.obs_id: config for (config, index) in reader}
        else:
            return {}

    def _parse_sb_and_ob_configs(self):
        """Read Observation and Scheduling block configurations"""
        sb_reader = HDF5TableReader(self.file_).read(
            SCHEDULING_BLOCK_TABLE,
            containers=SchedulingBlockContainer,
        )

        scheduling_blocks = {sb.sb_id: sb for sb in sb_reader}

        ob_reader = HDF5TableReader(self.file_).read(
            OBSERVATION_BLOCK_TABLE,
            containers=ObservationBlockContainer,
        )
        observation_blocks = {ob.obs_id: ob for ob in ob_reader}

        return scheduling_blocks, observation_blocks

    def _is_hillas_in_camera_frame(self):
        parameters_group = self.file_.root.dl1.event.telescope.parameters
        telescope_tables = parameters_group._v_children.values()

        # in case of no parameters, it doesn't matter, we just return False
        if len(telescope_tables) == 0:
            return False

        # check the first telescope table
        one_telescope = parameters_group._v_children.values()[0]
        return "camera_frame_hillas_intensity" in one_telescope.colnames

    def _generator(self):
        """
        Yield SubarrayEventContainer to iterate through events.
        """
        self.reader = HDF5TableReader(self.file_)

        waveform_readers = self._init_r1_readers()
        image_readers = self._init_dl1_image_readers()
        true_image_readers = self._init_dl1_true_image_readers()
        param_readers = self._init_dl1_parameter_readers()
        true_param_readers = self._init_dl1_true_parameter_readers()
        muon_readers = self._init_muon_readers()
        dl2_readers = self._init_dl2_stereo_readers()
        dl2_tel_readers = self._init_dl2_telescope_readers()
        mc_shower_reader = self._init_simulation_readers()
        true_impact_readers = self._init_true_impact_readers()

        events = self._init_event_iterator()
        telescope_trigger_reader = self._init_telescope_trigger_reader()
        pointing_interpolator = self._init_pointing_interpolator()

        counter = 0
        for trigger, index in events:
            event = self._create_array_event_container(trigger, index, counter)
            full_tels_with_data = self._update_telescope_lists(event)

            self._fill_telescope_triggers(
                event,
                full_tels_with_data,
                telescope_trigger_reader,
            )

            if self.is_simulation:
                event.simulation.shower = next(mc_shower_reader)

            self._fill_dl2_subarray(event, dl2_readers)

            # this needs to stay *after* reading the telescope trigger table
            # and after reading all subarray event information, so that we don't
            # go out of sync
            if len(event.tel) == 0:
                continue

            self._fill_array_pointing(event)
            self._fill_telescope_pointing(event, pointing_interpolator)

            self._fill_telescopes(
                event=event,
                waveform_readers=waveform_readers,
                image_readers=image_readers,
                true_image_readers=true_image_readers,
                param_readers=param_readers,
                true_param_readers=true_param_readers,
                muon_readers=muon_readers,
                dl2_tel_readers=dl2_tel_readers,
                true_impact_readers=true_impact_readers,
            )

            yield event
            counter += 1

    # -------------------------------------------------------------------------
    # Init Readers
    # -------------------------------------------------------------------------

    def _init_r1_readers(self):
        if DataLevel.R1 not in self.datalevels:
            return {}

        return {
            table.name: self.reader.read(
                f"{R1_TEL_GROUP}/{table.name}", TelescopeR1Container
            )
            for table in self.file_.root.r1.event.telescope
        }

    def _init_dl1_image_readers(self):
        if DataLevel.DL1_IMAGES not in self.datalevels:
            return {}

        ignore_columns = {"parameters"}
        if DataLevel.DL1_PARAMETERS not in self.datalevels:
            # if there are no parameters, there are no image_mask, avoids warnings
            ignore_columns.add("image_mask")

        image_readers = {
            table.name: self.reader.read(
                f"{DL1_TEL_IMAGES_GROUP}/{table.name}",
                TelescopeDL1Container,
                ignore_columns=ignore_columns,
            )
            for table in self.file_.root.dl1.event.telescope.images
        }

        return image_readers

    def _init_dl1_true_image_readers(self):
        if DataLevel.DL1_IMAGES not in self.datalevels:
            return {}

        true_image_readers = {}
        if self.has_simulated_dl1:
            true_image_readers = {
                table.name: self.file_.root.simulation.event.telescope.images[
                    table.name
                ].iterrows()
                for table in self.file_.root.simulation.event.telescope.images
            }

        return true_image_readers

    def _init_dl1_parameter_readers(self):
        if DataLevel.DL1_PARAMETERS not in self.datalevels:
            return {}

        (
            hillas_cls,
            timing_cls,
            hillas_prefix,
            timing_prefix,
        ) = self._get_hillas_and_timing_classes()

        param_readers = {
            table.name: self.reader.read(
                f"{DL1_TEL_PARAMETERS_GROUP}/{table.name}",
                containers=(
                    hillas_cls,
                    timing_cls,
                    LeakageContainer,
                    ConcentrationContainer,
                    MorphologyContainer,
                    IntensityStatisticsContainer,
                    PeakTimeStatisticsContainer,
                ),
                prefixes=[
                    hillas_prefix,
                    timing_prefix,
                    "leakage",
                    "concentration",
                    "morphology",
                    "intensity",
                    "peak_time",
                ],
            )
            for table in self.file_.root.dl1.event.telescope.parameters
        }

        return param_readers

    def _init_dl1_true_parameter_readers(self):
        if DataLevel.DL1_PARAMETERS not in self.datalevels:
            return {}

        if not self.has_simulated_dl1:
            return {}

        (
            hillas_cls,
            _,
            hillas_prefix,
            _,
        ) = self._get_hillas_and_timing_classes()

        true_param_readers = {
            table.name: self.reader.read(
                f"{SIMULATION_PARAMETERS_GROUP}/{table.name}",
                containers=[
                    hillas_cls,
                    LeakageContainer,
                    ConcentrationContainer,
                    MorphologyContainer,
                    IntensityStatisticsContainer,
                ],
                prefixes=[
                    f"true_{hillas_prefix}",
                    "true_leakage",
                    "true_concentration",
                    "true_morphology",
                    "true_intensity",
                ],
            )
            for table in self.file_.root.dl1.event.telescope.parameters
        }

        return true_param_readers

    def _get_hillas_and_timing_classes(self):
        hillas_cls = HillasParametersContainer
        timing_cls = TimingParametersContainer
        hillas_prefix = "hillas"
        timing_prefix = "timing"

        if self._is_hillas_in_camera_frame():
            raise KeyError(
                "Found DL1 parameters in camera frame. Please reprocess your files with a newer version of ctapipe."
            )

        return hillas_cls, timing_cls, hillas_prefix, timing_prefix

    def _init_muon_readers(self):
        if not self.has_muon_parameters:
            return {}

        return {
            table.name: self.reader.read(
                f"{DL1_TEL_MUON_GROUP}/{table.name}",
                containers=[
                    MuonRingContainer,
                    MuonParametersContainer,
                    MuonEfficiencyContainer,
                ],
            )
            for table in self.file_.root.dl1.event.telescope.muon
        }

    def _init_dl2_stereo_readers(self):
        dl2_readers = {}
        if DL2_SUBARRAY_GROUP not in self.file_.root:
            return dl2_readers

        dl2_group = self.file_.root[DL2_SUBARRAY_GROUP]
        for kind, group in dl2_group._v_children.items():
            if kind == "classification":
                warnings.warn(
                    "Support for datamodel version <7.2.0 will be removed in a future release.",
                    CTAPipeDeprecationWarning,
                )
                kind = "particle_type"
            try:
                container = DL2_CONTAINERS[kind]
            except KeyError:
                self.log.warning("Unknown DL2 stereo group %s", kind)
                continue

            dl2_readers[kind] = {
                algorithm: HDF5TableReader(self.file_).read(
                    table._v_pathname,
                    containers=container,
                    prefixes=(algorithm,),
                )
                for algorithm, table in group._v_children.items()
            }

        return dl2_readers

    def _init_dl2_telescope_readers(self):
        dl2_tel_readers = {}
        if DL2_TEL_GROUP not in self.file_.root:
            return dl2_tel_readers

        dl2_group = self.file_.root[DL2_TEL_GROUP]
        for kind, group in dl2_group._v_children.items():
            if kind == "classification":
                warnings.warn(
                    "Support for datamodel version <7.2.0 will be removed in a future release.",
                    CTAPipeDeprecationWarning,
                )
                kind = "particle_type"
            try:
                container = DL2_CONTAINERS[kind]
            except KeyError:
                self.log.warning("Unknown DL2 telescope group %s", kind)
                continue

            dl2_tel_readers[kind] = self._init_single_dl2_tel_group(group, container)

        return dl2_tel_readers

    def _init_single_dl2_tel_group(self, group, container):
        tel_group_readers = {}
        for algorithm, algorithm_group in group._v_children.items():
            tel_group_readers[algorithm] = {}
            for key, table in algorithm_group._v_children.items():
                column_attrs = get_column_attrs(table)

                # workaround for missing prefix-information in tables written
                # by apply-models tool before ctapipe v0.27.0
                if any(v.get("PREFIX", "") != "" for v in column_attrs.values()):
                    prefixes = None  # prefix are there and will be found by reader
                else:
                    # prefix not stored, assume data written by write_table with this prefix
                    prefixes = algorithm + "_tel"

                tel_group_readers[algorithm][key] = HDF5TableReader(self.file_).read(
                    table._v_pathname,
                    containers=container,
                    prefixes=prefixes,
                )

        return tel_group_readers

    def _init_simulation_readers(self):
        if not self.is_simulation:
            return None

        mc_shower_reader = HDF5TableReader(self.file_).read(
            SIMULATION_SHOWER_TABLE,
            SimulatedShowerContainer,
            prefixes="true",
        )

        return mc_shower_reader

    def _init_true_impact_readers(self):
        if not self.is_simulation:
            return {}

        if "impact" not in self.file_.root.simulation.event.telescope:
            return {}

        true_impact_readers = {
            table.name: self.reader.read(
                f"{SIMULATION_IMPACT_GROUP}/{table.name}",
                containers=TelescopeImpactParameterContainer,
                prefixes=["true_impact"],
            )
            for table in self.file_.root.simulation.event.telescope.impact
        }

        return true_impact_readers

    def _init_event_iterator(self):
        trigger_table = DL0_SUBARRAY_TRIGGER_TABLE

        # backwards compatibility with data format < 8
        old = DL1_SUBARRAY_TRIGGER_TABLE
        if old in self.file_.root:
            trigger_table = old

        events = HDF5TableReader(self.file_).read(
            trigger_table,
            [SubarrayTriggerContainer, SubarrayEventIndexContainer],
        )

        return events

    def _init_telescope_trigger_reader(self):
        trigger_table = DL0_TEL_TRIGGER_TABLE

        # backwards compatibility with data format < 8
        old = DL1_TEL_TRIGGER_TABLE
        if old in self.file_.root:
            trigger_table = old

        telescope_trigger_reader = HDF5TableReader(self.file_).read(
            trigger_table,
            [TelescopeEventIndexContainer, TelescopeTriggerContainer],
            ignore_columns={"trigger_pixels"},
        )
        return telescope_trigger_reader

    def _init_pointing_interpolator(self):
        if DL0_TEL_POINTING_GROUP not in self.file_.root:
            return None

        from ..monitoring.interpolation import PointingInterpolator

        return PointingInterpolator(
            h5file=self.file_,
            parent=self,
        )

    # -------------------------------------------------------------------------
    # Event-Object and Trigger
    # -------------------------------------------------------------------------

    def _create_array_event_container(self, trigger, index, counter):
        event = SubarrayEventContainer(
            dl0=SubarrayDL0Container(trigger=trigger),
            count=counter,
            index=index,
            simulation=SubarraySimulationContainer() if self.is_simulation else None,
        )
        # Maybe take some other metadata, but there are still some 'unknown'
        # written out by the process tool
        event.meta["origin"] = self.metadata.data.type
        event.meta["input_url"] = self.input_url
        event.meta["max_events"] = self.max_events
        return event

    def _update_telescope_lists(self, event: SubarrayEventContainer):
        trigger = event.dl0.trigger
        # Older files only stored the trigger mask, assuming that all triggered
        # telescopes provided data.
        if trigger.tels_with_data is None:
            trigger.tels_with_data = trigger.tels_with_trigger

        full_tels_with_data = None
        for field in ("tels_with_trigger", "tels_with_data"):
            tel_ids = self._full_subarray.tel_mask_to_tel_ids(getattr(trigger, field))
            if field == "tels_with_data":
                full_tels_with_data = tel_ids

            if self.allowed_tels:
                tel_ids = np.intersect1d(tel_ids, list(self.allowed_tels))
            setattr(trigger, field, tel_ids)

        return full_tels_with_data

    def _fill_telescope_triggers(
        self, event, full_tels_with_data, telescope_trigger_reader
    ):
        # the telescope trigger table contains triggers for all telescopes
        # that participated in the event, so we need to read a row for each
        # of them, ignoring the ones not in allowed_tels after reading
        for tel_id in full_tels_with_data:
            tel_index, tel_trigger = next(telescope_trigger_reader)

            if self.allowed_tels and tel_id not in self.allowed_tels:
                continue

            event.tel[tel_index.tel_id] = TelescopeEventContainer(
                index=tel_index,
                dl0=TelescopeDL0Container(
                    trigger=tel_trigger,
                ),
            )

    # -------------------------------------------------------------------------
    # DL2 and Tel-wise
    # -------------------------------------------------------------------------

    def _fill_dl2_subarray(self, data, dl2_readers):
        if dl2_readers:
            data.dl2 = SubarrayDL2Container()
        for kind, readers in dl2_readers.items():
            c = getattr(data.dl2, kind)
            for algorithm, reader in readers.items():
                c[algorithm] = next(reader)

    def _fill_telescopes(
        self,
        event,
        waveform_readers,
        image_readers,
        true_image_readers,
        param_readers,
        true_param_readers,
        muon_readers,
        dl2_tel_readers,
        true_impact_readers,
    ):
        for tel_id, tel_event in event.tel.items():
            key = f"tel_{tel_id:03d}"

            if self.allowed_tels and tel_id not in self.allowed_tels:
                continue

            if self.is_simulation:
                tel_event.simulation = TelescopeSimulationContainer()

            if key in true_impact_readers:
                tel_event.simulation.impact = next(true_impact_readers[key])

            self._fill_r1_for_tel(tel_event, tel_id, key, waveform_readers)

            self._fill_images_for_tel(
                tel_event,
                key,
                image_readers,
                true_image_readers,
            )
            self._fill_parameters_for_tel(
                tel_event,
                key,
                param_readers,
                true_param_readers,
            )
            self._fill_muons_for_tel(tel_event, key, muon_readers)
            self._fill_dl2_for_tel(tel_event, tel_id, dl2_tel_readers)

    def _fill_r1_for_tel(self, tel_event, tel_id, key, waveform_readers):
        if DataLevel.R1 not in self.datalevels:
            return

        if key not in waveform_readers:
            raise ValueError(f"Input provides R1 data but no waveforms for {key}")
        tel_event.r1 = next(waveform_readers[key])

        r1_waveform = tel_event.r1.waveform
        if r1_waveform is None:
            return

        if r1_waveform.ndim == 2:
            warnings.warn(
                "Support for datamodel version <6.0.0 will be removed in a future release.",
                CTAPipeDeprecationWarning,
            )
            tel_event.r1.waveform = r1_waveform[np.newaxis, ...]

    def _fill_images_for_tel(
        self,
        tel_event,
        key,
        image_readers,
        true_image_readers,
    ):
        if DataLevel.DL1_IMAGES not in self.datalevels:
            return

        if key not in image_readers:
            raise ValueError(f"Input provides DL1 images but no image table for {key}")
        tel_event.dl1 = next(image_readers[key])

        if not self.has_simulated_dl1:
            return

        simulated_image_row = next(true_image_readers[key])
        tel_event.simulation.true_image = simulated_image_row["true_image"]
        tel_event.simulation.true_image_sum = simulated_image_row["true_image_sum"]

    def _fill_parameters_for_tel(
        self,
        tel_event,
        key,
        param_readers,
        true_param_readers,
    ):
        if DataLevel.DL1_PARAMETERS not in self.datalevels:
            return

        if key not in param_readers:
            raise ValueError(
                f"Input provides DL1 parameters but no parameter table for {key}"
            )
        params = next(param_readers[key])
        if tel_event.dl1 is None:
            tel_event.dl1 = TelescopeDL1Container()
        tel_event.dl1.parameters = ImageParametersContainer(
            hillas=params[0],
            timing=params[1],
            leakage=params[2],
            concentration=params[3],
            morphology=params[4],
            intensity_statistics=params[5],
            peak_time_statistics=params[6],
        )

        if not self.has_simulated_dl1:
            return

        simulated_params = next(true_param_readers[key])
        tel_event.simulation.true_parameters = ImageParametersContainer(
            hillas=simulated_params[0],
            leakage=simulated_params[1],
            concentration=simulated_params[2],
            morphology=simulated_params[3],
            intensity_statistics=simulated_params[4],
        )

    def _fill_muons_for_tel(self, tel_event, key, muon_readers):
        if not self.has_muon_parameters:
            return

        if key not in muon_readers:
            raise ValueError(f"Input provides muon results but no muon table for {key}")
        ring, parameters, efficiency = next(muon_readers[key])
        tel_event.muon = MuonContainer(
            ring=ring,
            parameters=parameters,
            efficiency=efficiency,
        )

    def _fill_dl2_for_tel(self, tel_event, tel_id, dl2_tel_readers):
        for kind, algorithms in dl2_tel_readers.items():
            for algorithm, readers in algorithms.items():
                key = f"tel_{tel_id:03d}"
                if key not in readers:
                    continue

                if tel_event.dl2 is None:
                    tel_event.dl2 = TelescopeDL2Container()
                c = getattr(tel_event.dl2, kind)
                c[algorithm] = next(readers[key])

                # change prefix to new data model
                if kind == "impact" and self.datamodel_version == (4, 0, 0):
                    prefix = f"{algorithm}_tel_{c[algorithm].default_prefix}"
                    c[algorithm].prefix = prefix

    def _fill_array_pointing(self, event):
        """
        Fill the array pointing information of a given event
        """
        obs_id = event.index.obs_id
        ob = self.observation_blocks[obs_id]
        frame = ob.subarray_pointing_frame

        if np.isnan(ob.subarray_pointing_lon) or np.isnan(ob.subarray_pointing_lat):
            return

        if frame is CoordinateFrameType.ALTAZ:
            event.monitoring.pointing.azimuth = ob.subarray_pointing_lon
            event.monitoring.pointing.altitude = ob.subarray_pointing_lat
        elif frame is CoordinateFrameType.ICRS:
            event.monitoring.pointing.ra = ob.subarray_pointing_lon
            event.monitoring.pointing.dec = ob.subarray_pointing_lat
        else:
            raise ValueError(f"Unsupported pointing frame: {frame}")

    def _fill_telescope_pointing(self, event, tel_pointing_interpolator=None):
        """
        Fill the telescope pointing information of a given event
        """
        if tel_pointing_interpolator is not None:
            for tel_id, tel_event in event.tel.items():
                time = tel_event.dl0.trigger.time
                alt, az = tel_pointing_interpolator(tel_id, time)
                tel_event.monitoring.pointing = TelescopePointingContainer(
                    altitude=alt,
                    azimuth=az,
                )
            return

        for tel_id in event.tel:
            if (
                tel_pointing := self._constant_telescope_pointing.get(tel_id)
            ) is not None:
                current = tel_pointing.loc[event.index.obs_id]
                event.tel[tel_id].monitoring.pointing = TelescopePointingContainer(
                    altitude=current["telescope_pointing_altitude"],
                    azimuth=current["telescope_pointing_azimuth"],
                )
            elif (finder := self._legacy_tel_pointing_finders.get(tel_id)) is not None:
                index = finder.closest(event.dl0.trigger.time.mjd)
                row = self._legacy_tel_pointing_tables[tel_id][index]
                event.tel[tel_id].monitoring.pointing = TelescopePointingContainer(
                    altitude=row["altitude"],
                    azimuth=row["azimuth"],
                )
