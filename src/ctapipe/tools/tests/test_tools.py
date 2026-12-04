"""
Test individual tool functionality
"""

import json
import subprocess
import sys

import ctao_datamodel as dm
import pytest
from ctao_datamodel.models import dataproducts as dp
from ctao_datamodel.models.common import SiteID

from ctapipe.core import run_tool
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.instrument import SubarrayDescription
from ctapipe.io import metadata
from ctapipe.utils import get_dataset_path

GAMMA_TEST_LARGE = get_dataset_path("gamma_test_large.simtel.gz")
PROD5B_PATH = get_dataset_path(
    "gamma_20deg_0deg_run2___cta-prod5-paranal_desert-2147m-Paranal-dark_cone10-100evts.simtel.zst"
)


def test_display_dl1(tmp_path, dl1_image_file, dl1_parameters_file):
    from ctapipe.tools.display_dl1 import DisplayDL1Calib

    mpl = pytest.importorskip("matplotlib")
    plt = pytest.importorskip("matplotlib.pyplot")

    # close all figures before switching mpl backends
    # fixes a deprecation warning / pending error in newer mpl versions
    plt.close("all")
    mpl.use("Agg")

    # test simtel
    run_tool(
        DisplayDL1Calib(),
        argv=[
            "--input=dataset://gamma_prod5.simtel.zst",
            "--max-events=1",
            "--telescope=14",
        ],
        cwd=tmp_path,
        raises=True,
    )
    # test DL1A
    run_tool(
        DisplayDL1Calib(),
        argv=[f"--input={dl1_image_file}", "--max-events=1", "--telescope=11"],
        raises=True,
    )

    # test DL1B, should error since nothing to plot
    with pytest.raises(ToolConfigurationError):
        run_tool(
            DisplayDL1Calib(),
            argv=[f"--input={dl1_parameters_file}", "--max-events=1", "--telescope=11"],
            raises=True,
        )

    run_tool(DisplayDL1Calib(), ["--help-all"], raises=True)


def test_info():
    from ctapipe.tools.info import info

    info(show_all=True)


def test_fileinfo(tmp_path, dl1_image_file):
    """Check hierarchical, flat, and table output of ctapipe-fileinfo."""
    import yaml
    from astropy.table import Table

    index_file = tmp_path / "index.fits"

    # Default: hierarchical output
    command = f"ctapipe-fileinfo {dl1_image_file} --output-table {index_file}"
    output = subprocess.run(
        command.split(),
        capture_output=True,
        encoding="utf-8",
    )

    assert output.returncode == 0, output.stderr

    header = yaml.safe_load(output.stdout)
    product = header[str(dl1_image_file)]

    assert "activity" in product
    assert "id" in product["activity"]
    assert "activity.id" not in product

    # Output table: flattened
    table = Table.read(index_file)

    assert "creation_time" in table.colnames
    assert "activity.id" in table.colnames
    assert "PATH" in table.colnames

    # Explicit flat output
    command = f"ctapipe-fileinfo {dl1_image_file} --flat"
    output = subprocess.run(
        command.split(),
        capture_output=True,
        encoding="utf-8",
    )

    assert output.returncode == 0, output.stderr

    header = yaml.safe_load(output.stdout)
    product = header[str(dl1_image_file)]

    assert "activity.id" in product
    assert "activity" not in product


def test_dump_instrument(tmp_path, monkeypatch):
    from ctapipe.tools.dump_instrument import DumpInstrumentTool

    subarray = SubarrayDescription.read(PROD5B_PATH)

    sys.argv = ["dump_instrument"]

    ret = run_tool(
        DumpInstrumentTool(),
        [f"--input={PROD5B_PATH}"],
        cwd=tmp_path,
        raises=True,
    )
    assert ret == 0
    assert (tmp_path / "FlashCam.camgeom.fits.gz").exists()

    ret = run_tool(
        DumpInstrumentTool(),
        [f"--input={PROD5B_PATH}", "--format=ecsv"],
        cwd=tmp_path,
        raises=True,
    )
    assert ret == 0
    assert (tmp_path / "MonteCarloArray.optics.ecsv").exists()

    ret = run_tool(
        DumpInstrumentTool(),
        [f"--input={PROD5B_PATH}", "--format=hdf5"],
        cwd=tmp_path,
        raises=True,
    )
    assert ret == 0
    assert (tmp_path / "subarray.h5").exists()

    # Test service data format
    tool = DumpInstrumentTool()
    ret = run_tool(
        tool,
        [
            f"--input={PROD5B_PATH}",
            "--format=service",
            "--Contact.name=Service Contact",
            "--Contact.organization=CTAO",
            "--Contact.email=service@example.org",
            "--Curation.release=test-service-data",
        ],
        cwd=tmp_path,
        raises=True,
    )
    assert ret == 0
    assert (tmp_path / "instrument/positions").exists()

    instrument_dir = tmp_path / "instrument"
    json_paths = [
        instrument_dir / "instrument.meta.json",
        instrument_dir / "array-element-ids.json",
        instrument_dir / "subarray-ids.json",
    ]
    products = []
    for path in json_paths:
        json_data = json.loads(path.read_text())
        product = metadata.read_ctao_metadata(path)
        assert json_data.get("metadata", json_data) == product.model_dump(
            mode="json", exclude_none=True
        )
        products.append(product)

    positions_path = next((instrument_dir / "positions").glob("*.ecsv"))
    products.append(metadata.read_ctao_metadata(positions_path))

    for product in products:
        assert product.data == dp.ProductType(
            level=dp.DataLevel.DL0,
            division=dp.DataDivision.SERVICE,
            association=dp.DataAssociation.SUBARRAY,
            type=dp.DataType.OBSERVATION_SIM,
        )
        assert product.instance.site_id is SiteID.CTAO_SOUTH
        assert product.instance.subarray_id == 1
        assert product.contact == dp.Contact(
            name="Service Contact",
            organization="CTAO",
            email="service@example.org",
        )
        assert product.curation.release == "test-service-data"

    # Check array-elements directory with ae_id subdirectories
    array_elements_dir = tmp_path / "instrument" / "array-elements"
    assert array_elements_dir.exists()

    # Check that at least one ae_id directory exists (e.g., 001)
    ae_dirs = sorted(array_elements_dir.glob("[0-9][0-9][0-9]"))
    assert len(ae_dirs) > 0, "No ae_id directories found in array-elements"

    # Check first ae_id directory contains required files
    from ctapipe.instrument.optics import OpticsDescription

    first_ae_dir = ae_dirs[0]
    ae_id = int(first_ae_dir.name)
    optics_file = first_ae_dir / f"{ae_id:03d}.tel_optics.ecsv"
    assert optics_file.exists()
    assert (first_ae_dir / f"{ae_id:03d}.camgeom.fits.gz").exists()
    assert (first_ae_dir / f"{ae_id:03d}.camreadout.fits.gz").exists()

    optics = OpticsDescription.from_table(optics_file)
    assert optics == subarray.tel[1].optics

    with monkeypatch.context() as m:
        m.setenv("CTAPIPE_SVC_PATH", str(instrument_dir))
        expected_subarray = SubarrayDescription.from_hdf(tmp_path / "subarray.h5")
        roundtrip_sub = SubarrayDescription.from_service_data(1)
        assert expected_subarray.subarray_id is None
        assert roundtrip_sub.subarray_id == 1
        expected_subarray.subarray_id = 1
        assert roundtrip_sub == expected_subarray

        # Older dumps used flattened product metadata in all three JSON files.
        for path in json_paths:
            json_data = json.loads(path.read_text())
            product = metadata.read_ctao_metadata(path)
            flattened = dm.flatten_model_instance(product)
            flattened[metadata.CTAO_METADATA_VERSION_KEY] = "2.1.0"
            if "metadata" in json_data:
                json_data["metadata"] = flattened
            else:
                json_data = flattened
            path.write_text(json.dumps(json_data))

        assert SubarrayDescription.from_service_data(1) == expected_subarray

    ret = run_tool(DumpInstrumentTool(), ["--help-all"], cwd=tmp_path, raises=True)
    assert ret == 0

    # test the tool uses options correctly
    out = tmp_path / "foo"
    out.mkdir()
    ret = run_tool(
        DumpInstrumentTool(),
        [
            f"--input={GAMMA_TEST_LARGE}",
            "-o",
            str(out),
            "--SimTelEventSource.focal_length_choice=EQUIVALENT",
        ],
        cwd=tmp_path,
        raises=True,
    )
    assert ret == 0
    assert (out / "FlashCam.camgeom.fits.gz").exists()
