"""Tests for SubarrayDescriptions"""

from copy import deepcopy

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.coordinates.earth import EarthLocation

from ctapipe.coordinates import TelescopeFrame
from ctapipe.instrument import (
    CameraDescription,
    OpticsDescription,
    SubarrayDescription,
    TelescopeDescription,
)

LOCATION = EarthLocation(lon=-17 * u.deg, lat=28 * u.deg, height=2200 * u.m)


def create_subarray(tel_type, n_tels=10):
    """generate a simple subarray for testing purposes"""
    rng = np.random.default_rng(0)

    pos = {}
    tel = {}

    for tel_id in range(1, n_tels + 1):
        tel[tel_id] = tel_type
        pos[tel_id] = rng.uniform(-100, 100, size=3) * u.m

    return SubarrayDescription(
        "test array",
        tel_positions=pos,
        tel_descriptions=tel,
        reference_location=LOCATION,
    )


def test_subarray_description(prod5_mst_nectarcam):
    """Test SubarrayDescription functionality"""
    n_tels = 10
    sub = create_subarray(prod5_mst_nectarcam, n_tels)

    assert len(sub.telescope_types) == 1

    assert str(sub) == "test array"
    assert sub.subarray_id is None
    assert sub.n_tels == n_tels
    assert len(sub.tel_ids) == n_tels
    assert sub.tel_ids[0] == 1
    assert sub.tel[1].camera is not None
    assert 0 not in sub.tel  # check that there is no tel 0 (1 is first above)
    assert len(sub.camera_types) == 1  # only 1 camera type
    assert isinstance(sub.camera_types[0], CameraDescription)
    assert isinstance(sub.telescope_types[0], TelescopeDescription)
    assert isinstance(sub.optics_types[0], OpticsDescription)
    assert len(sub.telescope_types) == 1  # only have one type in this array
    assert len(sub.optics_types) == 1  # only have one type in this array
    assert len(sub.camera_types) == 1  # only have one type in this array
    assert u.isclose(sub.optics_types[0].equivalent_focal_length, 16.0 * u.m)
    assert u.isclose(sub.optics_types[0].effective_focal_length, 16.445 * u.m)
    assert isinstance(sub.tel_coords, SkyCoord)
    assert len(sub.tel_coords) == n_tels

    assert sub.tel_coords.reference_location == LOCATION

    subsub = sub.select_subarray([2, 3, 4, 6], name="newsub")
    assert subsub.n_tels == 4
    assert set(subsub.tels.keys()) == {2, 3, 4, 6}
    assert subsub.tel_indices[6] == 3
    assert subsub.tel_ids[3] == 6

    assert len(sub.to_table(kind="optics")) == 1
    assert sub.telescope_types[0] == sub.tel[1]


def test_subarray_peek(prod5_mst_nectarcam):
    pytest.importorskip("matplotlib")
    sub = create_subarray(prod5_mst_nectarcam, 10)
    sub.peek()


def test_to_table(example_subarray):
    """Check that we can generate astropy Tables from the SubarrayDescription"""
    sub = example_subarray
    sub_meta_hdf_table = sub.to_table(kind="subarray")
    sub_meta_fits_table = sub.to_table(kind="subarray", meta_convention="fits")

    assert len(sub_meta_hdf_table) == sub.n_tels
    assert len(sub.to_table(kind="optics")) == len(sub.optics_types)
    assert "OBSGEO-X" in sub_meta_fits_table.meta
    assert "reference_itrs_x" in sub_meta_hdf_table.meta

    with pytest.raises(ValueError):
        sub.to_table(kind="NON_EXISTENT_KIND")
    with pytest.raises(ValueError):
        sub.to_table(meta_convention="NON_EXISTENT_META_CONVENTION")


def test_tel_indexing(example_subarray):
    """Check that we can convert between telescope_id and telescope_index"""
    sub = example_subarray

    assert sub.tel_indices[1] == 0  # first tel_id is in slot 0
    for tel_id in sub.tel_ids:
        assert sub.tel_index_array[tel_id] == sub.tel_indices[tel_id]

    assert sub.tel_ids_to_indices(1) == 0
    assert np.all(sub.tel_ids_to_indices([1, 2, 3]) == np.array([0, 1, 2]))


def test_tel_ids_to_mask(prod5_lst, reference_location):
    subarray = SubarrayDescription(
        "someone_counted_in_binary",
        tel_positions={1: [0, 0, 0] * u.m, 10: [50, 0, 0] * u.m},
        tel_descriptions={1: prod5_lst, 10: prod5_lst},
        reference_location=reference_location,
    )

    assert np.all(subarray.tel_ids_to_mask([]) == [False, False])
    assert np.all(subarray.tel_ids_to_mask([1]) == [True, False])
    assert np.all(subarray.tel_ids_to_mask([10]) == [False, True])
    assert np.all(subarray.tel_ids_to_mask([1, 10]) == [True, True])


def test_get_tel_ids_for_type(example_subarray):
    """
    check that we can get a list of telescope ids by a telescope type, which can
    be passed by string or `TelescopeDescription` instance
    """
    sub = example_subarray
    types = sub.telescope_types

    for teltype in types:
        assert len(sub.get_tel_ids_for_type(teltype)) > 0
        assert len(sub.get_tel_ids_for_type(str(teltype))) > 0

    with pytest.raises(ValueError):
        sub.get_tel_ids_for_type("NON_EXISTENT_TYPE")


@pytest.mark.parametrize("subarray_id", [None, 0, 42])
def test_hdf(example_subarray, tmp_path, subarray_id):
    import tables

    example_subarray = example_subarray.select_subarray(
        example_subarray.tel_ids, subarray_id=subarray_id
    )
    path = tmp_path / "subarray.h5"

    example_subarray.to_hdf(path)
    read = SubarrayDescription.from_hdf(path, focal_length_choice="EQUIVALENT")

    assert example_subarray == read
    assert read.subarray_id == subarray_id

    # test we can write the read subarray
    read.to_hdf(path, overwrite=True)

    # test we have a frame attached to the geometry with correction information
    for tel in read.tel.values():
        assert (
            tel.camera.geometry.frame.focal_length == tel.optics.equivalent_focal_length
        )
        # test if transforming works
        tel.camera.geometry.transform_to(TelescopeFrame())

    # Test we can also write and read to an already opened h5file
    with tables.open_file(path, "w") as h5file:
        example_subarray.to_hdf(h5file)

    with tables.open_file(path, "r") as h5file:
        read = SubarrayDescription.from_hdf(h5file, focal_length_choice="EQUIVALENT")
        assert read == example_subarray


def test_hdf_same_camera(tmp_path, prod5_lst, prod5_mst_flashcam, reference_location):
    """Test writing / reading subarray to hdf5 with a subarray that has two
    different telescopes with the same camera
    """
    frankenstein_lst = TelescopeDescription(
        name="LST",
        optics=prod5_lst.optics,
        camera=prod5_mst_flashcam.camera,
    )
    tel = {
        1: prod5_lst,
        2: frankenstein_lst,
    }
    pos = {1: [0, 0, 0] * u.m, 2: [50, 0, 0] * u.m}

    array = SubarrayDescription(
        "test array",
        tel_positions=pos,
        tel_descriptions=tel,
        reference_location=reference_location,
    )

    path = tmp_path / "subarray.h5"
    array.to_hdf(path)
    read = SubarrayDescription.from_hdf(path, focal_length_choice="EQUIVALENT")
    assert array == read


def test_hdf_duplicate_string_repr(tmp_path, prod5_lst, reference_location):
    """Test writing and reading of a subarray with two telescopes that
    are different but have the same name.
    """
    # test with a subarray that has two different telescopes with the same
    # camera
    tel1 = prod5_lst

    # second telescope is almost the same and as the same str repr
    tel2 = deepcopy(tel1)
    # e.g. one mirror fell off
    tel2.optics.n_mirror_tiles = tel1.optics.n_mirror_tiles - 1

    array = SubarrayDescription(
        "test array",
        tel_positions={1: [0, 0, 0] * u.m, 2: [50, 0, 0] * u.m},
        tel_descriptions={1: tel1, 2: tel2},
        reference_location=reference_location,
    )

    # defensive checks to make sure we are actually testing this
    assert len(array.telescope_types) == 2
    assert str(tel1) == str(tel2)
    assert tel1 != tel2

    path = tmp_path / "subarray.h5"
    array.to_hdf(path)
    read = SubarrayDescription.from_hdf(path, focal_length_choice="EQUIVALENT")
    assert array == read
    assert read.tel[1].optics.n_mirror_tiles == read.tel[2].optics.n_mirror_tiles + 1


def test_get_tel_ids(example_subarray, prod3_astri):
    """Test for SubarrayDescription.get_tel_ids"""
    subarray = example_subarray

    telescopes = [1, 2, "MST_MST_FlashCam", prod3_astri]
    tel_ids = subarray.get_tel_ids(telescopes)

    true_tel_ids = (
        subarray.get_tel_ids_for_type("MST_MST_FlashCam")
        + subarray.get_tel_ids_for_type(prod3_astri)
        + (1, 2)
    )

    assert sorted(tel_ids) == sorted(true_tel_ids)

    # test invalid telescope type
    with pytest.raises(ValueError, match="not in subarray"):
        subarray.get_tel_ids(["It's a-me, Mario!"])

    # test single string
    assert subarray.get_tel_ids("LST_LST_LSTCam") == (1, 2, 3, 4)

    # test single id
    assert subarray.get_tel_ids(1) == (1,)

    # test invalid id
    with pytest.raises(ValueError):
        subarray.get_tel_ids(500)

    # test invalid description
    with pytest.raises(ValueError):
        subarray.get_tel_ids("It's a-me, Mario!")


def test_unknown_telescopes(example_subarray):
    from ctapipe.instrument import UnknownTelescopeID

    with pytest.raises(UnknownTelescopeID):
        example_subarray.select_subarray([300, 201])


def test_multiplicity(subarray_prod5_paranal):
    subarray = subarray_prod5_paranal.select_subarray([1, 2, 20, 21, 80, 81])

    mask = np.array([True, False, True, True, False, False])

    assert subarray.multiplicity(mask) == 3
    assert subarray.multiplicity(mask, "LST_LST_LSTCam") == 1
    assert subarray.multiplicity(mask, "MST_MST_FlashCam") == 2
    assert subarray.multiplicity(mask, "SST_ASTRI_CHEC") == 0

    masks = np.array(
        [
            [True, False, True, True, False, False],
            [True, True, False, True, False, True],
        ]
    )

    np.testing.assert_equal(subarray.multiplicity(masks), [3, 4])
    np.testing.assert_equal(subarray.multiplicity(masks, "LST_LST_LSTCam"), [1, 2])
    np.testing.assert_equal(subarray.multiplicity(masks, "MST_MST_FlashCam"), [2, 1])
    np.testing.assert_equal(subarray.multiplicity(masks, "SST_ASTRI_CHEC"), [0, 1])


def test_subarrays(subarray_prod5_paranal: SubarrayDescription):
    """
    Check that constructing a new SubarrayDescription by using
    `select_subarray()` works as expected.
    """
    subarray = subarray_prod5_paranal.select_subarray([1, 2, 3, 4], name="NewArray")
    assert subarray.name == "NewArray"
    assert isinstance(subarray.reference_location, EarthLocation)
    assert subarray.reference_location == subarray_prod5_paranal.reference_location


def test_subarray_id(prod5_mst_nectarcam):
    subarray = SubarrayDescription(
        "CTAO subarray",
        tel_positions={1: [0, 0, 0] * u.m, 2: [50, 0, 0] * u.m},
        tel_descriptions={1: prod5_mst_nectarcam, 2: prod5_mst_nectarcam},
        reference_location=LOCATION,
        subarray_id=42,
    )
    assert subarray.subarray_id == 42
    assert subarray.select_subarray([1]).subarray_id is None
    assert subarray.select_subarray([1], subarray_id=0).subarray_id == 0
    assert subarray.select_subarray(subarray.tel_ids).subarray_id is None
    assert subarray.subarray_id == 42

    other = deepcopy(subarray)
    assert other == subarray
    other.subarray_id = None
    assert other != subarray


@pytest.mark.parametrize("subarray_id", [None, 0, 42])
@pytest.mark.parametrize("kind", ["subarray", "joined"])
@pytest.mark.parametrize("format", ["fits", "ascii.ecsv"])
def test_subarray_id_table(example_subarray, tmp_path, subarray_id, kind, format):
    from astropy.table import Table

    subarray = example_subarray.select_subarray(
        example_subarray.tel_ids, subarray_id=subarray_id
    )
    table = subarray.to_table(kind=kind, meta_convention="fits")
    path = tmp_path / "subarray.table"
    table.write(path, format=format)
    read = Table.read(path, format=format)
    assert read.meta.get("SUBARRID") == subarray_id


def test_hdf_without_subarray_id(example_subarray, tmp_path):
    import tables

    path = tmp_path / "legacy.h5"
    subarray = example_subarray.select_subarray(
        example_subarray.tel_ids, subarray_id=42
    )
    subarray.to_hdf(path)
    with tables.open_file(path, "a") as h5file:
        del h5file.root.configuration.instrument.subarray.layout.attrs["SUBARRAY_ID"]

    read = SubarrayDescription.from_hdf(path, focal_length_choice="EQUIVALENT")
    assert read.subarray_id is None


def test_check_matchings_subarray(example_subarray, subarray_prod5_paranal):
    """Test SubarrayDescription.check_matching_subarrays static method"""
    assert SubarrayDescription.check_matching_subarrays(
        [example_subarray, example_subarray]
    )
    assert not SubarrayDescription.check_matching_subarrays(
        [example_subarray, subarray_prod5_paranal]
    )


def test_tel_earth_locations(example_subarray):
    """Test cached tel_earth_locations property"""
    # Get the cached property
    earth_locs = example_subarray.tel_earth_locations

    assert isinstance(earth_locs, dict)
    assert len(earth_locs) == example_subarray.n_tels

    # Check all telescope IDs are present
    for tel_id in example_subarray.tel_ids:
        assert tel_id in earth_locs
        assert isinstance(earth_locs[tel_id], EarthLocation)

    # Verify conversion is correct by comparing with manual conversion
    tel_id = example_subarray.tel_ids[0]
    tel_index = example_subarray.tel_index_array[tel_id]
    manual_location = example_subarray.tel_coords[tel_index].to_earth_location()

    assert u.isclose(earth_locs[tel_id].x, manual_location.x)
    assert u.isclose(earth_locs[tel_id].y, manual_location.y)
    assert u.isclose(earth_locs[tel_id].z, manual_location.z)

    # Verify it's cached (same object returned)
    earth_locs_2 = example_subarray.tel_earth_locations
    assert earth_locs is earth_locs_2


def test_from_service_data_complete(svc_path):
    """Test loading SubarrayDescription from complete service data fixture"""
    import warnings

    from ctapipe.core.provenance import MissingReferenceMetadata

    # Suppress expected warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MissingReferenceMetadata)

        # Load subarray ID 1 (LST subarray)
        subarray = SubarrayDescription.from_service_data(subarray_id=1)

    # Verify basic properties
    assert isinstance(subarray, SubarrayDescription)
    assert subarray.name == "CTAO-N LST Subarray"
    assert subarray.subarray_id == 1
    assert subarray.n_tels == 4  # 4 LSTs in test data
    assert len(subarray.tel_ids) == 4

    # Verify reference location
    assert isinstance(subarray.reference_location, EarthLocation)
    assert subarray.reference_location.geodetic.lon.value == pytest.approx(
        -17.8920, abs=0.01
    )
    assert subarray.reference_location.geodetic.lat.value == pytest.approx(
        28.7569, abs=0.01
    )

    # Verify all telescopes have proper descriptions
    for tel_id in [1, 2, 3, 4]:
        assert tel_id in subarray.tel
        tel_desc = subarray.tel[tel_id]
        assert isinstance(tel_desc, TelescopeDescription)
        assert tel_desc.camera is not None
        # Note: Camera name case may vary between different test fixture files
        # (e.g., "LSTCam" from simtel files vs "LSTcam" from FITS files)
        assert tel_desc.camera.name.lower() == "lstcam"
        assert tel_desc.optics is not None
        assert tel_desc.optics.name == "LSTN"
        assert tel_desc.name.startswith("LSTN-")

    # Test mixed subarray (LSTs + MSTs)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MissingReferenceMetadata)

        subarray_mixed = SubarrayDescription.from_service_data(subarray_id=3)

    assert subarray_mixed.name == "CTAO-N Test Array"
    assert subarray_mixed.subarray_id == 3
    assert subarray_mixed.n_tels == 4  # 2 LSTs + 2 MSTs
    assert len(subarray_mixed.telescope_types) == 2  # LST and MST
    assert len(subarray_mixed.camera_types) == 2  # LST and Nectar cameras

    # Verify LSTs
    lst_ids = [1, 2]
    for tel_id in lst_ids:
        # Note: Camera name case may vary between different test fixture files
        assert subarray_mixed.tel[tel_id].camera.name.lower() == "lstcam"
        assert subarray_mixed.tel[tel_id].optics.name == "LSTN"

    # Verify MSTs
    mst_ids = [5, 6]
    for tel_id in mst_ids:
        assert subarray_mixed.tel[tel_id].camera.name == "NectarCam"
        assert subarray_mixed.tel[tel_id].optics.name == "MSTN"


def test_from_service_data_unknown_subarray(svc_path):
    """Test that loading an unknown subarray ID raises an error"""
    from ctapipe.instrument import UnknownSubarray

    with pytest.raises(UnknownSubarray, match="Subarray ID 999 not found"):
        SubarrayDescription.from_service_data(subarray_id=999)


def test_from_service_data_aeid_specific(svc_path_aeid_specific):
    """Test loading from service data with ae_id-specific files (no deduplication)"""
    import warnings

    from ctapipe.core.provenance import MissingReferenceMetadata

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MissingReferenceMetadata)

        subarray = SubarrayDescription.from_service_data(subarray_id=1)

    # Verify basic properties
    assert isinstance(subarray, SubarrayDescription)
    assert subarray.name == "CTAO-N Test Subarray"
    assert subarray.n_tels == 2

    # Telescope 001 should have ae_id-specific optics (001.optics.ecsv)
    tel_001 = subarray.tel[1]
    assert tel_001.optics.name == "LSTN-01-Custom"
    # Verify custom parameters from 001.optics.ecsv
    assert u.isclose(tel_001.optics.effective_focal_length, 29.5 * u.m)
    assert u.isclose(tel_001.optics.mirror_area, 390.0 * u.m**2)

    # Telescope 002 should fall back to shared telescope-type files (LSTN.optics.ecsv)
    tel_002 = subarray.tel[2]
    assert tel_002.optics.name == "LSTN"
    # Verify default parameters from LSTN.optics.ecsv
    assert u.isclose(tel_002.optics.effective_focal_length, 29.3 * u.m)
    assert u.isclose(tel_002.optics.mirror_area, 386.0 * u.m**2)

    # Both should have the same camera (LSTcam)
    assert tel_001.camera.name.lower() == "lstcam"
    assert tel_002.camera.name.lower() == "lstcam"

    assert tel_002.camera.name.lower() == "lstcam"


@pytest.mark.parametrize("subarray_id_override", [None, 7])
def test_service_data_roundtrip(tmp_path, monkeypatch, subarray_id_override):
    """Test that we can write to service data format and read it back"""
    import os
    import warnings

    from ctapipe.core.provenance import MissingReferenceMetadata
    from ctapipe.io import EventSource
    from ctapipe.tools.dump_instrument import DumpInstrumentTool

    # Use a prod5 simulation file to create a subarray
    from ctapipe.utils import get_dataset_path

    input_file = get_dataset_path("gamma_prod5.simtel.zst")

    # Load the original subarray from simulation file
    with EventSource(input_file) as source:
        original_subarray = source.subarray
    assert original_subarray.subarray_id is None
    original_subarray.subarray_id = 42

    # Write to service data format using the tool
    tool = DumpInstrumentTool()
    tool.subarray = original_subarray
    tool.infile = input_file
    tool.is_simulation = True
    tool.outdir = tmp_path
    tool.format = "service"
    tool.write_service_data(subarray_id=subarray_id_override, site="CTAO-South")
    expected_id = 42 if subarray_id_override is None else subarray_id_override

    # Set CTAPIPE_SVC_PATH to point to the service data directory
    # Files are now organized under instrument/, so add those directories to search paths
    # Include array-element-specific directories for telescope descriptions
    instrument_dir = tmp_path / "instrument"
    positions_dir = instrument_dir / "positions"
    array_elements_dir = instrument_dir / "array-elements"

    search_paths = [
        str(tmp_path),
        str(instrument_dir),
        str(positions_dir),
        str(array_elements_dir),
    ]

    # Add individual array element directories
    for tel_id in original_subarray.tel_ids:
        ae_id_str = f"{tel_id:03d}"
        search_paths.append(str(array_elements_dir / ae_id_str))

    monkeypatch.setenv("CTAPIPE_SVC_PATH", os.pathsep.join(search_paths))

    # Read back from service data format
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MissingReferenceMetadata)
        loaded_subarray = SubarrayDescription.from_service_data(subarray_id=expected_id)
    assert loaded_subarray.subarray_id == expected_id

    # Compare the original and loaded subarrays
    assert loaded_subarray.n_tels == original_subarray.n_tels
    assert set(loaded_subarray.tel_ids) == set(original_subarray.tel_ids)
    assert len(loaded_subarray.telescope_types) == len(
        original_subarray.telescope_types
    )
    assert len(loaded_subarray.camera_types) == len(original_subarray.camera_types)
    assert len(loaded_subarray.optics_types) == len(original_subarray.optics_types)

    # Check reference location (allow some tolerance due to round-trip precision)
    assert u.isclose(
        loaded_subarray.reference_location.geodetic.lon,
        original_subarray.reference_location.geodetic.lon,
        atol=0.01 * u.deg,
    )
    assert u.isclose(
        loaded_subarray.reference_location.geodetic.lat,
        original_subarray.reference_location.geodetic.lat,
        atol=0.01 * u.deg,
    )
    assert u.isclose(
        loaded_subarray.reference_location.geodetic.height,
        original_subarray.reference_location.geodetic.height,
        atol=1 * u.m,
    )

    # Check telescope positions
    for tel_id in original_subarray.tel_ids:
        assert tel_id in loaded_subarray.tel
        orig_pos = original_subarray.positions[tel_id]
        loaded_pos = loaded_subarray.positions[tel_id]
        assert u.allclose(orig_pos, loaded_pos, atol=0.01 * u.m)

    # Check optics descriptions
    for tel_id in original_subarray.tel_ids:
        orig_optics = original_subarray.tel[tel_id].optics
        loaded_optics = loaded_subarray.tel[tel_id].optics

        assert orig_optics.size_type == loaded_optics.size_type
        assert orig_optics.reflector_shape == loaded_optics.reflector_shape
        assert orig_optics.n_mirrors == loaded_optics.n_mirrors
        assert u.isclose(
            orig_optics.equivalent_focal_length,
            loaded_optics.equivalent_focal_length,
            rtol=0.01,
        )
        assert u.isclose(
            orig_optics.effective_focal_length,
            loaded_optics.effective_focal_length,
            rtol=0.01,
        )
        assert u.isclose(orig_optics.mirror_area, loaded_optics.mirror_area, rtol=0.01)

    # Check camera geometry
    for tel_id in original_subarray.tel_ids:
        orig_camera = original_subarray.tel[tel_id].camera
        loaded_camera = loaded_subarray.tel[tel_id].camera

        assert orig_camera.geometry.n_pixels == loaded_camera.geometry.n_pixels
        assert np.allclose(
            orig_camera.geometry.pix_x.value, loaded_camera.geometry.pix_x.value
        )
        assert np.allclose(
            orig_camera.geometry.pix_y.value, loaded_camera.geometry.pix_y.value
        )


def test_hdf_mirror_facets(tmp_path, prod5_lst, lstn_01_mirror_facets_path):
    """Preserve distinct and shared facets, while allowing missing tables."""
    import tables

    telescope = deepcopy(prod5_lst)
    telescope.optics = OpticsDescription.from_table(
        lstn_01_mirror_facets_path, format="ascii.ecsv"
    )
    different_facets = deepcopy(telescope)
    different_facets.optics.mirror_description.x[0] += 1 * u.cm
    no_facets = deepcopy(telescope)
    no_facets.optics.mirror_description = None

    subarray = create_subarray(telescope, n_tels=4)
    subarray.tels[3] = different_facets
    subarray.tels[4] = no_facets
    path = tmp_path / "subarray.h5"
    subarray.to_hdf(path)

    with tables.open_file(path) as h5file:
        # Telescopes 1 and 2 share one facet table; telescope 4 has none.
        assert (
            h5file.root.configuration.instrument.telescope.tel_optics._v_nchildren == 2
        )
        read = SubarrayDescription.from_hdf(h5file)
    assert read == subarray
    assert read.tel[1].optics.mirror_description == telescope.optics.mirror_description
    assert read.tel[3].optics.mirror_description == (
        different_facets.optics.mirror_description
    )
    assert read.tel[4].optics.mirror_description is None

    # Absence of even one facet table must not prevent loading the subarray.
    optics_index = subarray.optics_types.index(telescope.optics)
    with tables.open_file(path, "a") as h5file:
        h5file.remove_node(
            f"/configuration/instrument/telescope/tel_optics/optics_{optics_index}"
        )
    read = SubarrayDescription.from_hdf(path)
    assert read.tel[1].optics.mirror_description is None
    assert read.tel[3].optics.mirror_description is not None

    # Overwriting with no facet information must remove the old tables.
    for optics in subarray.optics_types:
        optics.mirror_description = None
    subarray.to_hdf(path, overwrite=True)
    assert SubarrayDescription.from_hdf(path) == subarray
    with tables.open_file(path) as h5file:
        assert "/configuration/instrument/telescope/tel_optics" not in h5file.root
