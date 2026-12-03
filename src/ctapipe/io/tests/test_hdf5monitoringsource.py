import shutil
import warnings
from copy import deepcopy

import astropy.units as u
import numpy as np
import pytest
import tables
from astropy.time import Time

from ctapipe.containers import (
    DL0CameraContainer,
    PixelStatus,
    SubarrayEventContainer,
    TelescopeDL0Container,
    TelescopeDL1Container,
    TelescopeR1Container,
)
from ctapipe.exceptions import InputMissing
from ctapipe.image import NSBImageCleaner
from ctapipe.io import (
    EventSource,
    HDF5MonitoringSource,
    MonitoringType,
    get_hdf5_monitoring_types,
    read_table,
)
from ctapipe.io.hdf5dataformat import (
    DL0_TEL_POINTING_GROUP,
    DL1_CAMERA_COEFFICIENTS_GROUP,
    DL1_FLATFIELD_PEAK_TIME_GROUP,
    DL1_SKY_PEDESTAL_IMAGE_GROUP,
)
from ctapipe.io.monitoringtypes import TelescopeMonitoringType
from ctapipe.utils import get_dataset_path


@pytest.fixture(scope="module")
def calibpipe_camcalib_obslike_same_chunks_fixed_meta(
    calibpipe_camcalib_obslike_same_chunks,
    tmp_path_factory,
):
    path = (
        tmp_path_factory.mktemp("obslike_monitoring")
        / calibpipe_camcalib_obslike_same_chunks.name
    )

    shutil.copy2(calibpipe_camcalib_obslike_same_chunks, path)

    # The metadata contains "CTA PROCESS TYPE = Simulation", so the file is
    # classified as simulation data even though this test treats it as observation-like.
    with (
        tables.open_file(path, mode="a") as f,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", tables.NaturalNameWarning)
        f.root._v_attrs["CTA PROCESS TYPE"] = "Observation"

    return path


def test_hdf5_monitoring_source_subarray():
    """test a simple subarray"""
    file = get_dataset_path("calibpipe_camcalib_sims_single_chunk_i0.2.0.dl1.h5")
    with HDF5MonitoringSource(input_files=[file]) as source:
        assert source.subarray.telescope_types
        assert source.subarray.camera_types
        assert source.subarray.optics_types


def test_passing_subarray(dl1_file, calibpipe_camcalib_obslike_same_chunks_fixed_meta):
    """test the functionality of passing a subarray from an EventSource"""
    allowed_tels = {1}
    with EventSource(input_url=dl1_file, allowed_tels=allowed_tels) as source:
        monitoring_source = HDF5MonitoringSource(
            subarray=source.subarray,
            input_files=[calibpipe_camcalib_obslike_same_chunks_fixed_meta],
        )
        assert monitoring_source.subarray.tel_ids == source.subarray.tel_ids


def test_get_monitoring_types_empty(proton_dl2_train_small_h5):
    with pytest.warns(UserWarning, match="No monitoring types found in"):
        assert get_hdf5_monitoring_types(proton_dl2_train_small_h5) == ((), {})


@pytest.mark.parametrize(
    "fixture, has_camera, has_pointing",
    [
        ("dl1_mon_pointing_file", False, True),
        ("calibpipe_camcalib_obslike_different_chunks", True, False),
        ("dl1_merged_monitoring_file", True, True),
    ],
)
def test_get_monitoring_types(request, fixture, has_camera, has_pointing):
    """Return array availability and per-telescope (type, subtype) pairs."""
    path = request.getfixturevalue(fixture)
    available_data, available_telescope_data = get_hdf5_monitoring_types(path)
    assert available_data == ()
    assert isinstance(available_telescope_data, dict)
    assert set(available_telescope_data) == {1}

    expected = set()
    if has_camera:
        expected.update(
            {
                (TelescopeMonitoringType.CAMERA_COEFFICIENTS, None),
                (TelescopeMonitoringType.PIXEL_STATISTICS, "sky_pedestal_image"),
                (TelescopeMonitoringType.PIXEL_STATISTICS, "flatfield_image"),
                (TelescopeMonitoringType.PIXEL_STATISTICS, "flatfield_peak_time"),
            }
        )
    if has_pointing:
        expected.add((TelescopeMonitoringType.TELESCOPE_POINTINGS, None))

    available = available_telescope_data[1]
    assert isinstance(available, tuple)
    assert len(available) == len(expected)
    assert set(available) == expected

    with HDF5MonitoringSource(input_files=[path]) as source:
        assert available_data == source.available_data
        assert available_telescope_data == source.available_telescope_data


def test_camcalib_filling(prod6_gamma_simtel_path, dl1_merged_monitoring_file):
    """test the monitoring filling for the camera calibration coefficients"""

    tel_id = 1
    # Read the camera monitoring data with the coefficients
    camcalib_coefficients = read_table(
        dl1_merged_monitoring_file,
        f"{DL1_CAMERA_COEFFICIENTS_GROUP}/tel_{tel_id:03d}",
    )[0]
    allowed_tels = {tel_id}
    with EventSource(
        input_url=prod6_gamma_simtel_path, allowed_tels=allowed_tels, max_events=1
    ) as source:
        monitoring_source = HDF5MonitoringSource(
            subarray=source.subarray,
            input_files=[dl1_merged_monitoring_file],
        )
        assert monitoring_source.is_simulation
        assert monitoring_source.pixel_statistics
        assert monitoring_source.camera_coefficients
        assert monitoring_source.telescope_pointings
        # Check that the camcalib_coefficients match the event calibration data
        for e in source:
            # Fill the monitoring container for the event
            monitoring_source.fill_monitoring_container(e)
            # Check that the values match after filling the container

            tel_monitoring = e.tel[tel_id].monitoring
            for column in ["factor", "pedestal_offset", "time_shift", "outlier_mask"]:
                np.testing.assert_array_equal(
                    tel_monitoring.camera.coefficients[column],
                    camcalib_coefficients[column][
                        e.tel[tel_id].r1.selected_gain_channel,
                        np.arange(len(e.tel[tel_id].r1.selected_gain_channel)),
                    ][np.newaxis],
                    err_msg=(
                        f"'{column}' do not match after reading the monitoring file "
                        "through the HDF5MonitoringSource."
                    ),
                )


def test_get_camera_monitoring_container_sims(calibpipe_camcalib_sims_single_chunk):
    """test the get_camera_monitoring_container method with the monitoring source of simulation"""

    tel_id = 1
    # Read the camera monitoring data with the coefficients
    camcalib_coefficients = read_table(
        calibpipe_camcalib_sims_single_chunk,
        f"{DL1_CAMERA_COEFFICIENTS_GROUP}/tel_{tel_id:03d}",
    )
    sky_pedestal_image = read_table(
        calibpipe_camcalib_sims_single_chunk,
        f"{DL1_SKY_PEDESTAL_IMAGE_GROUP}/tel_{tel_id:03d}",
    )
    # Set outliers to NaNs
    for col in ["mean", "median", "std"]:
        sky_pedestal_image[col][sky_pedestal_image["outlier_mask"].data] = np.nan
    with HDF5MonitoringSource(
        input_files=[calibpipe_camcalib_sims_single_chunk]
    ) as monitoring_source:
        camera_mon_con = monitoring_source.get_camera_monitoring_container(
            tel_id,
        )
        # Validate the returned container
        camera_mon_con.validate()
        for column in [
            "mean",
            "median",
            "std",
        ]:
            np.testing.assert_array_equal(
                camera_mon_con.pixel_statistics.pedestal_image[column],
                sky_pedestal_image[column][0],
                err_msg=(
                    f"'{column}' do not match after reading the monitoring file "
                    "through the HDF5MonitoringSource for the pedestal image."
                ),
            )
        for column in [
            "factor",
            "pedestal_offset",
            "time_shift",
            "outlier_mask",
        ]:
            np.testing.assert_array_equal(
                camera_mon_con.coefficients[column],
                camcalib_coefficients[column][0],
                err_msg=(
                    f"'{column}' do not match after reading the monitoring file "
                    "through the HDF5MonitoringSource for the camera calibration."
                ),
            )
        # Check exceptions when requesting the camera monitoring container with unique
        # timestamps in the monitoring source of simulation
        t_start = monitoring_source.pixel_statistics[tel_id]["flatfield_image"][
            "time_start"
        ][0]
        unique_timestamps = Time(
            [t_start + 1.2 * u.s, t_start + 1.7 * u.s, t_start + 20 * u.day]
        )
        with pytest.warns(
            UserWarning,
            match="The function argument 'time' is provided, but the monitoring source is of simulated data.",
        ):
            monitoring_source.get_camera_monitoring_container(tel_id, unique_timestamps)


def test_get_camera_monitoring_container_obs(
    calibpipe_camcalib_obslike_same_chunks_fixed_meta,
):
    """test the get_camera_monitoring_container method with the monitoring source of observation"""

    tel_id = 1
    # Read the camera monitoring data with the coefficients
    camcalib_coefficients = read_table(
        calibpipe_camcalib_obslike_same_chunks_fixed_meta,
        f"{DL1_CAMERA_COEFFICIENTS_GROUP}/tel_{tel_id:03d}",
    )
    flatfield_peak_time = read_table(
        calibpipe_camcalib_obslike_same_chunks_fixed_meta,
        f"{DL1_FLATFIELD_PEAK_TIME_GROUP}/tel_{tel_id:03d}",
    )
    with HDF5MonitoringSource(
        subarray=None,
        input_files=[calibpipe_camcalib_obslike_same_chunks_fixed_meta],
        timestamp_tolerance=0.25 * u.s,
    ) as monitoring_source:
        with pytest.raises(
            ValueError,
            match="Function argument 'time' must be provided for monitoring data from real observations.",
        ):
            monitoring_source.get_camera_monitoring_container(
                tel_id,
            )
        ff_image_table = monitoring_source.pixel_statistics[tel_id]["flatfield_image"]
        # Read start and end times from the flatfield image container
        t_start = ff_image_table["time_start"][0]
        t_end = ff_image_table["time_end"][-1]
        timestamp = t_start - 0.2 * u.s

        # Get the camera monitoring container for the given timestamp
        camera_mon_con = monitoring_source.get_camera_monitoring_container(
            tel_id, timestamp
        )
        # Validate the returned container
        camera_mon_con.validate()
        for column in [
            "factor",
            "pedestal_offset",
            "time_shift",
            "outlier_mask",
        ]:
            np.testing.assert_array_equal(
                camera_mon_con.coefficients[column],
                camcalib_coefficients[column][0],
                err_msg=(
                    f"'{column}' do not match after reading the monitoring file "
                    "through the HDF5MonitoringSource for the camera calibration."
                ),
            )
        for column in [
            "mean",
            "median",
            "std",
        ]:
            np.testing.assert_array_equal(
                camera_mon_con.pixel_statistics.flatfield_peak_time[column],
                flatfield_peak_time[column][0],
                err_msg=(
                    f"'{column}' do not match after reading the monitoring file "
                    "through the HDF5MonitoringSource for the flatfield peak time."
                ),
            )
        # Set the unique timestamps within the validity range
        timestamps = Time([t_start + 0.2 * u.s, t_end + 0.2 * u.s])

        for expected_index, timestamp in zip([0, -1], timestamps):
            # Get the camera monitoring container for the given unique timestamps
            camera_mon_con = monitoring_source.get_camera_monitoring_container(
                tel_id, timestamp
            )
            # Validate the returned container
            camera_mon_con.validate()

            # Check that the first coefficients match the expected values (first entry)
            for column in [
                "factor",
                "pedestal_offset",
                "time_shift",
                "outlier_mask",
            ]:
                np.testing.assert_array_equal(
                    camera_mon_con.coefficients[column],
                    camcalib_coefficients[column][expected_index],
                    err_msg=(
                        f"'{column}' do not match after reading the monitoring file "
                        "through the HDF5MonitoringSource for the camera calibration."
                    ),
                )


def test_get_camera_monitoring_container_obs_invalid(
    calibpipe_camcalib_obslike_same_chunks_fixed_meta,
):
    """test the get_camera_monitoring_container method with the monitoring source of observation"""

    tel_id = 1
    with HDF5MonitoringSource(
        subarray=None,
        input_files=[calibpipe_camcalib_obslike_same_chunks_fixed_meta],
        timestamp_tolerance=0.1 * u.s,
    ) as monitoring_source:
        with pytest.raises(
            ValueError,
            match="Function argument 'time' must be provided for monitoring data from real observations.",
        ):
            monitoring_source.get_camera_monitoring_container(tel_id)

        # Read start and end times from the flatfield image container
        pixel_stats = monitoring_source.pixel_statistics[tel_id]
        t_start = pixel_stats["flatfield_image"]["time_start"][0]
        invalid_timestamp = t_start - 0.2 * u.s

        # Test exception of interpolating outside the valid range
        with pytest.raises(ValueError, match="Out of bounds: Requested timestamp"):
            monitoring_source.get_camera_monitoring_container(tel_id, invalid_timestamp)


def test_tel_pointing_filling(prod6_gamma_simtel_path, dl1_merged_monitoring_file_obs):
    """test the monitoring filling for the telescope pointings"""

    tel_id = 1
    # Read the camera monitoring data with the coefficients
    pointing_time = (
        read_table(
            dl1_merged_monitoring_file_obs,
            f"{DL0_TEL_POINTING_GROUP}/tel_{tel_id:03d}",
        )["time"][0]
        + 1 * u.s
    )
    allowed_tels = {tel_id}
    with EventSource(
        input_url=prod6_gamma_simtel_path, allowed_tels=allowed_tels, max_events=1
    ) as source:
        monitoring_source = HDF5MonitoringSource(
            subarray=source.subarray,
            input_files=[dl1_merged_monitoring_file_obs],
        )
        assert not monitoring_source.is_simulation
        assert monitoring_source.pixel_statistics
        assert monitoring_source.camera_coefficients
        assert monitoring_source.telescope_pointings
        for e in source:
            # Test exception of interpolating outside the valid range
            with pytest.raises(ValueError, match="Out of bounds: Requested timestamp"):
                monitoring_source.fill_monitoring_container(e)
            # Set the trigger time to the pointing time
            e.dl0.trigger.time = pointing_time
            e.tel[tel_id].dl0.trigger.time = pointing_time
            # Set pointing to different values to ensure they get overwritten
            old_az = 90.0 * u.deg
            old_alt = 45.0 * u.deg
            e.tel[tel_id].monitoring.pointing.azimuth = old_az
            e.tel[tel_id].monitoring.pointing.altitude = old_alt
            # Fill the monitoring container for the event and overwrite the pointing
            monitoring_source.fill_monitoring_container(e)
            # Check that the values changed
            assert not u.isclose(e.tel[tel_id].monitoring.pointing.azimuth, old_az)
            assert not u.isclose(e.tel[tel_id].monitoring.pointing.altitude, old_alt)


def test_camcalib_obs(
    prod6_gamma_simtel_path, calibpipe_camcalib_obslike_same_chunks_fixed_meta
):
    """test the HDF5MonitoringSource with camcalib monitoring files from 'observation'"""

    tel_id = 1
    # Read the camera monitoring data with the coefficients
    camcalib_coefficients = read_table(
        calibpipe_camcalib_obslike_same_chunks_fixed_meta,
        f"{DL1_CAMERA_COEFFICIENTS_GROUP}/tel_{tel_id:03d}",
    )
    # Define some usual trigger times
    # before, but within tolerance
    trigger_time_before = camcalib_coefficients["time"][0] - 0.5 * u.s
    # Inside of the validity range should work smoothly
    # and values should match to the fifth entry
    trigger_time_middle = camcalib_coefficients["time"][5] + 0.5 * u.s
    # After the last validity start of a chunk should also work
    # and match the last entry.
    trigger_time_after = camcalib_coefficients["time"][-1] + 0.5 * u.s
    allowed_tels = {tel_id}

    expected_bins = {
        trigger_time_before: 0,
        trigger_time_middle: 5,
        trigger_time_after: len(camcalib_coefficients) - 1,
    }

    with EventSource(
        input_url=prod6_gamma_simtel_path, allowed_tels=allowed_tels, max_events=1
    ) as source:
        event = next(iter(source))

    monitoring_source = HDF5MonitoringSource(
        subarray=source.subarray,
        input_files=[calibpipe_camcalib_obslike_same_chunks_fixed_meta],
    )
    assert not monitoring_source.is_simulation
    assert monitoring_source.pixel_statistics
    assert monitoring_source.camera_coefficients
    assert not monitoring_source.telescope_pointings

    # Check that the camcalib_coefficients match the event calibration data
    for trigger_time, expected_bin in expected_bins.items():
        # test with our three dummy times as event times
        event.dl0.trigger.time = trigger_time
        event.tel[tel_id].dl0.trigger.time = trigger_time
        monitoring_source.fill_monitoring_container(event)
        coefficients = event.tel[tel_id].monitoring.camera.coefficients

        # Check that the values match after filling the container
        columns_to_check = ["factor", "pedestal_offset", "time_shift", "outlier_mask"]
        for column in columns_to_check:
            np.testing.assert_array_equal(
                coefficients[column],
                camcalib_coefficients[column][expected_bin][
                    event.tel[tel_id].r1.selected_gain_channel,
                    np.arange(len(event.tel[tel_id].r1.selected_gain_channel)),
                ][np.newaxis],
                err_msg=(
                    f"'{column}' do not match after reading the monitoring file "
                    "through the HDF5MonitoringSource."
                ),
            )


def test_hdf5_monitoring_source_multi_files_loading(
    dl1_mon_pointing_file_obs, calibpipe_camcalib_obslike_same_chunks_fixed_meta
):
    """Test loading multiple HDF5 monitoring files in the HDF5MonitoringSource"""

    tel_id = 1
    # Read the camera monitoring data with the coefficients for the timestamp
    camcalib_coefficients = read_table(
        calibpipe_camcalib_obslike_same_chunks_fixed_meta,
        f"{DL1_CAMERA_COEFFICIENTS_GROUP}/tel_{tel_id:03d}",
    )
    monitoring_source = HDF5MonitoringSource(
        input_files=[
            calibpipe_camcalib_obslike_same_chunks_fixed_meta,
            dl1_mon_pointing_file_obs,
        ],
    )
    assert not monitoring_source.is_simulation
    assert monitoring_source.pixel_statistics
    assert monitoring_source.camera_coefficients
    assert monitoring_source.telescope_pointings
    # Check that we can retrieve the camera monitoring container
    camera_mon_con = monitoring_source.get_camera_monitoring_container(
        tel_id, camcalib_coefficients["time"][0] + 0.5 * u.s
    )
    # Validate the returned container
    camera_mon_con.validate()
    # Check that the first coefficients match the expected values (first entry)
    for column in [
        "factor",
        "pedestal_offset",
        "time_shift",
        "outlier_mask",
    ]:
        np.testing.assert_array_equal(
            camera_mon_con.coefficients[column],
            camcalib_coefficients[column][0],
            err_msg=(
                f"'{column}' do not match after reading the monitoring file "
                "through the HDF5MonitoringSource for the camera calibration."
            ),
        )
    # Check that we can retrieve the telescope pointing container
    tel_pointing_mon_con = monitoring_source.get_telescope_pointing_container(
        tel_id, camcalib_coefficients["time"][0] + 0.5 * u.s
    )
    assert tel_pointing_mon_con["altitude"] is not None
    assert tel_pointing_mon_con["azimuth"] is not None


def test_hdf5_monitoring_source_exceptions_and_warnings(
    prod6_gamma_simtel_path,
    calibpipe_camcalib_sims_single_chunk,
    calibpipe_camcalib_obslike_same_chunks_fixed_meta,
    dl1_mon_pointing_file,
):
    """test the common exceptions and warnings of the HDF5MonitoringSource"""
    # Pass a subarray with more telescopes than available in the monitoring file.
    # This should raise an IOError.
    with (
        EventSource(
            input_url=prod6_gamma_simtel_path, allowed_tels={2, 3, 4}
        ) as source,
        pytest.raises(
            IOError, match="Incompatible subarray descriptions found in input files."
        ),
    ):
        HDF5MonitoringSource(
            subarray=source.subarray,
            input_files=[calibpipe_camcalib_sims_single_chunk],
        )
    # Do not provide an input file. This should raise an InputMissing.
    with pytest.raises(
        InputMissing,
        match="No input files provided",
    ):
        HDF5MonitoringSource()
    # Do not provide an input files with inconsistent simulation flags. This should raise an IOError.
    with pytest.raises(
        IOError, match="HDF5MonitoringSource: Inconsistent simulation flags found in"
    ):
        HDF5MonitoringSource(
            input_files=[
                dl1_mon_pointing_file,
                calibpipe_camcalib_obslike_same_chunks_fixed_meta,
            ]
        )
    # Test that we can open a file with pointing data (even for simulation)
    monitoring_source = HDF5MonitoringSource(
        subarray=None,
        input_files=[dl1_mon_pointing_file],
    )
    assert monitoring_source.has_pointings
    # Warns if overlapping monitoring types are found in multiple input files.
    with pytest.warns(
        UserWarning,
        match="File ",
    ):
        HDF5MonitoringSource(
            subarray=None,
            input_files=[
                calibpipe_camcalib_obslike_same_chunks_fixed_meta,
                calibpipe_camcalib_obslike_same_chunks_fixed_meta,
            ],
        )


def test_get_telescope_table(calibpipe_camcalib_sims_single_chunk):
    """test the get_telescope_table method"""
    tel_id = 1

    with HDF5MonitoringSource(
        input_files=[calibpipe_camcalib_sims_single_chunk]
    ) as source:
        # Test getting camera coefficients table
        coeffs_table = source.get_telescope_table(
            tel_id, TelescopeMonitoringType.CAMERA_COEFFICIENTS
        )
        assert coeffs_table is not None
        assert "time" in coeffs_table.colnames
        assert "factor" in coeffs_table.colnames
        assert "pedestal_offset" in coeffs_table.colnames
        assert len(coeffs_table) > 0

        # Test getting pixel statistics with subtype
        flatfield_table = source.get_telescope_table(
            tel_id, TelescopeMonitoringType.PIXEL_STATISTICS, subtype="flatfield_image"
        )
        assert flatfield_table is not None
        assert "mean" in flatfield_table.colnames
        assert "median" in flatfield_table.colnames
        assert "std" in flatfield_table.colnames

        # Test error when monitoring type not available
        with pytest.raises(KeyError, match="not available"):
            source.get_telescope_table(
                tel_id, TelescopeMonitoringType.TELESCOPE_POINTINGS
            )

        # Test error when subtype missing for pixel statistics
        with pytest.raises(KeyError, match="subtype parameter is required"):
            source.get_telescope_table(tel_id, TelescopeMonitoringType.PIXEL_STATISTICS)

        # Test error for invalid subtype
        with pytest.raises(KeyError, match="Unknown subtype"):
            source.get_telescope_table(
                tel_id,
                TelescopeMonitoringType.PIXEL_STATISTICS,
                subtype="invalid_subtype",
            )


def test_get_telescope_table_pointing(dl1_merged_monitoring_file):
    """test get_telescope_table method for telescope pointing"""
    tel_id = 1

    with HDF5MonitoringSource(input_files=[dl1_merged_monitoring_file]) as source:
        # Test getting telescope pointing table
        pointing_table = source.get_telescope_table(
            tel_id, TelescopeMonitoringType.TELESCOPE_POINTINGS
        )
        assert pointing_table is not None
        assert "time" in pointing_table.colnames
        assert "azimuth" in pointing_table.colnames
        assert "altitude" in pointing_table.colnames


def test_get_telescope_values_camera_coefficients(calibpipe_camcalib_sims_single_chunk):
    """test the get_telescope_values method for camera coefficients"""
    tel_id = 1

    with HDF5MonitoringSource(
        input_files=[calibpipe_camcalib_sims_single_chunk]
    ) as source:
        # For simulation, time can be None (uses first entry)
        values = source.get_telescope_values(
            tel_id, None, TelescopeMonitoringType.CAMERA_COEFFICIENTS
        )
        assert isinstance(values, dict)
        assert "factor" in values
        assert "pedestal_offset" in values
        assert "time_shift" in values
        assert "outlier_mask" in values
        assert "is_valid" in values

        # Test with explicit time
        table = source.get_telescope_table(
            tel_id, TelescopeMonitoringType.CAMERA_COEFFICIENTS
        )
        time = Time(table["time"][0], format="mjd")
        values = source.get_telescope_values(
            tel_id, time, TelescopeMonitoringType.CAMERA_COEFFICIENTS
        )
        assert isinstance(values, dict)


def test_get_telescope_values_pixel_statistics(calibpipe_camcalib_sims_single_chunk):
    """test the get_telescope_values method for pixel statistics"""
    tel_id = 1

    with HDF5MonitoringSource(
        input_files=[calibpipe_camcalib_sims_single_chunk]
    ) as source:
        # Test with subtype
        values = source.get_telescope_values(
            tel_id,
            None,
            TelescopeMonitoringType.PIXEL_STATISTICS,
            subtype="flatfield_image",
        )
        assert isinstance(values, dict)
        assert "mean" in values
        assert "median" in values
        assert "std" in values

        # Test error when subtype missing
        with pytest.raises(KeyError, match="subtype parameter is required"):
            source.get_telescope_values(
                tel_id, None, TelescopeMonitoringType.PIXEL_STATISTICS
            )


def test_get_telescope_values_telescope_pointing(dl1_merged_monitoring_file):
    """test the get_telescope_values method for telescope pointing"""
    from astropy.coordinates import SkyCoord

    tel_id = 1

    with HDF5MonitoringSource(input_files=[dl1_merged_monitoring_file]) as source:
        # Get a time from the pointing table
        table = source.get_telescope_table(
            tel_id, TelescopeMonitoringType.TELESCOPE_POINTINGS
        )
        time = Time(table["time"][0], format="unix")

        # Get interpolated pointing
        pointing = source.get_telescope_values(
            tel_id, time, TelescopeMonitoringType.TELESCOPE_POINTINGS
        )
        assert isinstance(pointing, SkyCoord)
        assert pointing.alt.unit.is_equivalent(u.rad)
        assert pointing.az.unit.is_equivalent(u.rad)

        # Test with array of times
        times = Time(table["time"][:3], format="unix")
        pointings = source.get_telescope_values(
            tel_id, times, TelescopeMonitoringType.TELESCOPE_POINTINGS
        )
        assert isinstance(pointings, SkyCoord)
        assert len(pointings) == 3


def test_get_telescope_values_errors(calibpipe_camcalib_sims_single_chunk):
    """test error handling in get_telescope_values method"""
    tel_id = 1

    # Test error when monitoring type not available
    with (
        HDF5MonitoringSource(
            input_files=[calibpipe_camcalib_sims_single_chunk]
        ) as source,
        pytest.raises(KeyError, match="not available"),
    ):
        source.get_telescope_values(
            tel_id, None, TelescopeMonitoringType.TELESCOPE_POINTINGS
        )


@pytest.mark.parametrize(
    ("fixtures", "has_camera", "has_pointing"),
    [
        (("dl1_mon_pointing_file",), False, True),
        (("calibpipe_camcalib_sims_single_chunk",), True, False),
        (("dl1_merged_monitoring_file",), True, True),
        (
            ("calibpipe_camcalib_sims_single_chunk", "dl1_mon_pointing_file"),
            True,
            True,
        ),
    ],
)
def test_available_data(request, fixtures, has_camera, has_pointing):
    input_files = [request.getfixturevalue(name) for name in fixtures]
    expected = set()
    if has_camera:
        expected.update(
            {
                (TelescopeMonitoringType.CAMERA_COEFFICIENTS, None),
                (TelescopeMonitoringType.PIXEL_STATISTICS, "sky_pedestal_image"),
                (TelescopeMonitoringType.PIXEL_STATISTICS, "flatfield_image"),
                (TelescopeMonitoringType.PIXEL_STATISTICS, "flatfield_peak_time"),
            }
        )
    if has_pointing:
        expected.add((TelescopeMonitoringType.TELESCOPE_POINTINGS, None))

    with HDF5MonitoringSource(input_files=input_files) as source:
        assert source.available_data == ()
        assert isinstance(source.available_telescope_data, dict)
        assert set(source.available_telescope_data) == {1}
        available = source.available_telescope_data[1]
        assert isinstance(available, tuple)
        assert len(available) == len(expected)
        assert set(available) == expected
        for monitoring_type, subtype in available:
            table = source.get_telescope_table(1, monitoring_type, subtype)
            assert len(table) > 0


@pytest.mark.parametrize("subtype", [None, "unknown"])
def test_unavailable_subarray_data(calibpipe_camcalib_sims_single_chunk, subtype):
    with HDF5MonitoringSource(
        input_files=[calibpipe_camcalib_sims_single_chunk]
    ) as source:
        assert source.available_data == ()
        with pytest.raises(KeyError):
            source.get_table(MonitoringType.WEATHER, subtype)
        with pytest.raises(KeyError):
            source.get_values(Time("2020-01-01"), MonitoringType.WEATHER, subtype)


@pytest.mark.parametrize(
    "monitoring_type, subtype",
    [
        (TelescopeMonitoringType.CAMERA_COEFFICIENTS, "unknown"),
        (TelescopeMonitoringType.PIXEL_STATISTICS, "unknown"),
        (TelescopeMonitoringType.TELESCOPE_POINTINGS, "unknown"),
    ],
)
def test_unavailable_telescope_subtype(
    dl1_merged_monitoring_file, monitoring_type, subtype
):
    with HDF5MonitoringSource(input_files=[dl1_merged_monitoring_file]) as source:
        assert (monitoring_type, subtype) not in source.available_telescope_data[1]
        with pytest.raises(KeyError):
            source.get_telescope_table(1, monitoring_type, subtype)
        with pytest.raises(KeyError):
            source.get_telescope_values(1, Time("2020-01-01"), monitoring_type, subtype)


def test_unavailable_telescope(dl1_merged_monitoring_file):
    with HDF5MonitoringSource(input_files=[dl1_merged_monitoring_file]) as source:
        tel_id = max(source.subarray.tel_ids) + 1
        assert tel_id not in source.available_telescope_data
        with pytest.raises(KeyError):
            source.get_telescope_table(
                tel_id, TelescopeMonitoringType.CAMERA_COEFFICIENTS
            )
        with pytest.raises(KeyError):
            source.get_telescope_values(
                tel_id, None, TelescopeMonitoringType.CAMERA_COEFFICIENTS
            )


@pytest.mark.parametrize("level", ["r1", "dl0", "dl1"])
@pytest.mark.parametrize("gain_selected", [False, True])
@pytest.mark.parametrize("n_channels", [1, 2])
def test_fill_monitoring_gain_selection(
    level, gain_selected, n_channels, monkeypatch, calibpipe_camcalib_sims_single_chunk
):
    with HDF5MonitoringSource(
        input_files=[calibpipe_camcalib_sims_single_chunk]
    ) as source:
        tel_id = source.subarray.tel_ids[0]
        if n_channels == 1:
            monkeypatch.setattr(
                source.subarray.tel[tel_id].camera.readout, "n_channels", 1
            )
            get_values = source.get_telescope_values

            def single_channel_values(*args, **kwargs):
                return {
                    name: value[:1]
                    if isinstance(value, np.ndarray) and value.ndim == 2
                    else value
                    for name, value in get_values(*args, **kwargs).items()
                }

            monkeypatch.setattr(source, "get_telescope_values", single_channel_values)
        full = deepcopy(source.get_camera_monitoring_container(tel_id))
        assert full.coefficients.factor.shape[0] == n_channels
        n_pixels = full.coefficients.factor.shape[1]
        pixels = np.arange(n_pixels)
        event = SubarrayEventContainer()
        camera = {
            "r1": TelescopeR1Container,
            "dl0": DL0CameraContainer,
            "dl1": TelescopeDL1Container,
        }[level]()
        if level == "dl0":
            event.tel[tel_id].dl0 = TelescopeDL0Container(camera=camera)
        else:
            setattr(event.tel[tel_id], level, camera)
        if level == "dl1":
            camera.image = np.zeros(
                n_pixels if gain_selected else (n_channels, n_pixels)
            )
        else:
            camera.waveform = np.zeros(
                (1 if gain_selected else n_channels, n_pixels, 1)
            )

        # Reuse the event with different selections: cached monitoring must stay intact.
        for offset in (0, 1):
            selected = (pixels + offset) % n_channels
            if level == "dl1":
                camera.pixel_status = np.where(
                    selected == 0,
                    PixelStatus.HIGH_GAIN_STORED,
                    PixelStatus.LOW_GAIN_STORED,
                ).astype(np.uint8)
                if not gain_selected and n_channels == 2:
                    camera.pixel_status[:] = np.uint8(
                        PixelStatus.HIGH_GAIN_STORED | PixelStatus.LOW_GAIN_STORED
                    )
            else:
                camera.selected_gain_channel = selected if gain_selected else None
            source.fill_monitoring_container(event)
            actual = event.tel[tel_id].monitoring.camera
            actual.validate()
            for name in ("factor", "pedestal_offset", "time_shift", "outlier_mask"):
                expected = full.coefficients[name]
                if gain_selected:
                    expected = expected[selected, pixels][np.newaxis]
                np.testing.assert_array_equal(actual.coefficients[name], expected)
            for name in ("pedestal_image", "flatfield_image", "flatfield_peak_time"):
                for statistic in ("mean", "median", "std"):
                    expected = full.pixel_statistics[name][statistic]
                    if gain_selected:
                        expected = expected[selected, pixels]
                    np.testing.assert_array_equal(
                        actual.pixel_statistics[name][statistic], expected
                    )
            if gain_selected:
                cleaner = NSBImageCleaner(subarray=source.subarray)
                mask = cleaner(
                    tel_id,
                    image=np.zeros(n_pixels),
                    arrival_times=np.zeros(n_pixels),
                    monitoring=actual,
                )
                assert mask.shape == (n_pixels,)
                assert not mask.any()
                # Event-local changes must not affect cached monitoring or later events.
                actual.coefficients.factor[:] = -123.0
                actual.pixel_statistics.pedestal_image.std[:] = -123.0
            assert actual.coefficients.is_valid == full.coefficients.is_valid
            assert actual.coefficients.time == full.coefficients.time
            for other_level in {"r1", "dl0", "dl1"} - {level}:
                assert getattr(event.tel[tel_id], other_level) is None

        unselected = source.get_camera_monitoring_container(tel_id)
        np.testing.assert_array_equal(
            unselected.coefficients.factor, full.coefficients.factor
        )
        np.testing.assert_array_equal(
            unselected.pixel_statistics.pedestal_image.std,
            full.pixel_statistics.pedestal_image.std,
        )
