"""
Test CTA Reference metadata functionality
"""

import json
import uuid
import warnings
import zipfile

import ctao_datamodel.models.dataproducts as dp
import pytest
import tables
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from ctao_datamodel.models.common import SiteID
from pydantic import ValidationError
from traitlets import TraitError

from ctapipe.compat import ECSV_FMT
from ctapipe.core.provenance import Provenance
from ctapipe.io import metadata as meta
from ctapipe.io.datalevels import DataLevel


@pytest.fixture()
def reference():
    prov = Provenance()
    prov.start_activity("test")
    prov.finish_activity()
    prov_activity = prov.finished_activities[0]

    reference = meta.Reference(
        contact=meta.Contact(
            name="Somebody",
            email="a@b.com",
            organization="CTA Consortium",
        ),
        product=meta.Product(
            description="An Amazing Product",
            creation_time="2020-10-11 15:23:31",
            data_category="Sim",
            data_levels=["DL1_IMAGES", "DL1_PARAMETERS"],
            data_association="Subarray",
            data_model_name="Unofficial DL1",
            data_model_version="1.0",
            data_model_url="https://example.org",
            format="hdf5",
        ),
        process=meta.Process(type_="Simulation", subtype="Prod3b", id_="423442"),
        activity=meta.Activity.from_provenance(prov_activity.provenance),
        instrument=meta.Instrument(
            site="CTA-North",
            class_="Array",
            type_="Layout H1B",
            version="1.0",
            id_="threshold",
        ),
    )
    return reference


@pytest.fixture()
def ctao_product():
    return dp.Product(
        description="ctapipe test product",
        creation_time=Time("2026-09-21T12:34:56"),
        data=dp.ProductType(
            level=dp.DataLevel.DL1,
            division=dp.DataDivision.EVENT,
            association=dp.DataAssociation.SUBARRAY,
            type=dp.DataType.OBSERVATION,
        ),
        instance=dp.InstanceIdentifier(
            id=uuid.UUID("f08d6e7c-166e-4da2-b850-85a7a454c1e6"),
            obs_id=42,
            category=dp.DataProcessingCategory.B,
        ),
        curation=dp.Curation(release="test"),
        model=dp.DataModel(
            name="ctapipe",
            version="v7.6.0",
            url="https://example.org/model",
        ),
        contact=dp.Contact(
            name="Test User",
            organization="CTAO",
            email="test@example.org",
        ),
        activity=dp.Activity(
            process=dp.ObservatoryProcess.DATA_PROCESSING,
            name="ctapipe-process",
            id=uuid.UUID("fb9d405f-9163-4296-ac2d-f708e6a6b113"),
            start=Time("2026-09-21T12:00:00"),
            configuration_id="test-config",
            software=dp.Software(
                name="ctapipe",
                version="0.32",
                url="https://ctapipe.readthedocs.io",
            ),
        ),
    )


@pytest.fixture()
def legacy_file(tmp_path, reference):
    path = tmp_path / "legacy.h5"
    with tables.open_file(path, mode="w") as h5file:
        meta.write_to_hdf5(reference.to_dict(), h5file)
    return path


def test_to_dict(reference):
    """Test for Reference.to_dict"""
    ref_dict = reference.to_dict()
    assert ref_dict["CTA PRODUCT FORMAT"] == "hdf5"
    assert ref_dict["CTA PRODUCT DATA LEVELS"] == "DL1_IMAGES,DL1_PARAMETERS"
    assert uuid.UUID(ref_dict["CTA PRODUCT ID"]).version == 7


def test_from_dict(reference):
    as_dict = reference.to_dict()
    back = meta.Reference.from_dict(as_dict)
    assert back.to_dict() == as_dict


@pytest.mark.parametrize("format", ("fits", "fits.gz"))
def test_reference_metadata_fits(tmp_path, format, reference):
    """Test for writing reference metadata"""
    path = tmp_path / f"test.{format}"

    hdul = fits.HDUList(fits.PrimaryHDU())
    hdul[0].header.update(reference.to_dict(fits=True))
    hdul.writeto(path)

    back = meta.read_reference_metadata(path)
    assert back.to_dict() == reference.to_dict()


def test_reference_metadata_h5(tmp_path, reference):
    path = tmp_path / "test.h5"

    with tables.open_file(path, "w") as f:
        meta.write_to_hdf5(reference.to_dict(), f)

    back = meta.read_reference_metadata(path)
    assert back.to_dict() == reference.to_dict()


@pytest.mark.parametrize("filename", ["test.ecsv", "test"])
def test_reference_metadata_ecsv(tmp_path, reference, filename):
    path = tmp_path / filename

    t = Table({"a": [1, 2, 3], "b": [4, 5, 6]})
    t.meta.update(reference.to_dict())
    t.write(path, format=ECSV_FMT)

    back = meta.read_reference_metadata(path)
    assert back.to_dict() == reference.to_dict()


def test_reference_metadata_json(tmp_path, reference):
    path = tmp_path / "test.json"
    path.write_text(json.dumps({"metadata": reference.to_dict()}))

    back = meta.read_reference_metadata(path)
    assert back.to_dict() == reference.to_dict()


def test_read_hdf5_attributes(tmp_path):
    # Testing one can read both a path as well as a PyTables file object
    filename = tmp_path / "test.h5"
    metadata_in = {"SOFTWARE": "ctapipe", "FOO": "BAR"}
    metadata_path = "/node/subnode"
    with tables.open_file(filename, mode="w") as h5file:
        h5file.create_group(where="/node", name="subnode", createparents=True)
        meta.write_to_hdf5(metadata_in, h5file, path=metadata_path)

    metadata_out = meta._read_hdf5_attributes(filename, path=metadata_path)
    assert metadata_out == metadata_in

    with tables.open_file(filename, "r") as file:
        metadata_out = meta._read_hdf5_attributes(file, path=metadata_path)

    assert metadata_out == metadata_in


def _write_current_metadata(path, product, file_format):
    import ctao_datamodel as dm

    if file_format == "hdf5":
        with tables.open_file(path, mode="w") as h5file:
            meta.write_product_metadata_hdf5(product, h5file)
    elif file_format.startswith("fits"):
        header = fits.Header()
        meta.write_product_metadata_fits_header(product, header)
        fits.PrimaryHDU(header=header).writeto(path)
    elif file_format == "ecsv":
        metadata = dm.flatten_model_instance(product)
        Table({"value": [1]}, meta=metadata).write(path)
    elif file_format == "json":
        metadata = dm.flatten_model_instance(product)
        path.write_text(json.dumps(metadata))
    elif file_format == "zip":
        metadata = dm.flatten_model_instance(product)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                "bagit.txt",
                "BagIt-Version: 1.0\nTag-File-Character-Encoding: UTF-8\n",
            )
            archive.writestr(
                "bag-info.txt",
                "".join(f"{key}: {value}\n" for key, value in metadata.items()),
            )


def _write_legacy_metadata(path, reference, file_format):
    metadata = reference.to_dict()

    if file_format == "hdf5":
        with tables.open_file(path, mode="w") as h5file:
            meta.write_to_hdf5(metadata, h5file)
    elif file_format.startswith("fits"):
        header = fits.Header()
        header.update(reference.to_dict(fits=True))
        fits.PrimaryHDU(header=header).writeto(path)
    elif file_format == "ecsv":
        Table({"value": [1]}, meta=metadata).write(path)
    elif file_format == "json":
        path.write_text(json.dumps({"metadata": metadata}))


@pytest.mark.parametrize(
    "file_format", ["hdf5", "fits", "fits.gz", "ecsv", "json", "zip"]
)
def test_read_current_metadata_supported_formats(tmp_path, ctao_product, file_format):
    path = tmp_path / f"product.{file_format}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)
        _write_current_metadata(path, ctao_product, file_format)

    assert meta.read_ctao_metadata(path) == ctao_product


@pytest.mark.parametrize("filename", ["product.json", "product.ecsv", "product"])
def test_read_nested_metadata(tmp_path, ctao_product, filename):
    path = tmp_path / filename
    ctao_product.activity.inputs = []
    nested_metadata = ctao_product.model_dump(mode="json", exclude_none=True)
    nested_metadata["unrelated.key"] = "ignored"

    if path.suffix == ".json":
        path.write_text(json.dumps(nested_metadata))
    else:
        Table({"value": [1]}, meta=nested_metadata).write(path, format=ECSV_FMT)

    assert meta.read_ctao_metadata(path) == ctao_product


@pytest.mark.parametrize("file_format", ["hdf5", "fits", "fits.gz", "ecsv", "json"])
def test_read_legacy_metadata_supported_formats(tmp_path, reference, file_format):
    path = tmp_path / f"legacy.{file_format}"
    _write_legacy_metadata(path, reference, file_format)

    with pytest.warns(meta.LegacyMetadataWarning):
        product = meta.read_ctao_metadata(path)

    assert isinstance(product, dp.Product)
    assert product.description == reference.product.description
    assert product.model.name == reference.product.data_model_name
    assert product.contact.email == reference.contact.email


@pytest.mark.parametrize("file_format", ["hdf5", "fits", "ecsv", "json", "zip"])
def test_read_current_metadata_rejects_unsupported_version(
    tmp_path, ctao_product, file_format
):
    product = ctao_product.model_copy(
        update={meta.CTAO_METADATA_VERSION_KEY: "999.0.0"}
    )
    path = tmp_path / f"product.{file_format}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)
        _write_current_metadata(path, product, file_format)

    with pytest.raises(ValueError, match="Unsupported CTAO metadata version: 999.0.0"):
        meta.read_ctao_metadata(path)


def test_read_bagit_metadata_without_extension_and_from_open_zip(
    tmp_path, ctao_product
):
    path = tmp_path / "product"
    _write_current_metadata(path, ctao_product, "zip")

    assert meta.read_ctao_metadata(path) == ctao_product
    with zipfile.ZipFile(path) as archive:
        assert meta.read_ctao_metadata(archive) == ctao_product
        assert archive.fp is not None


@pytest.mark.parametrize("missing", ["bagit.txt", "bag-info.txt"])
def test_read_bagit_metadata_missing_tag_file(tmp_path, ctao_product, missing):
    path = tmp_path / "product.zip"
    _write_current_metadata(path, ctao_product, "zip")
    incomplete_path = tmp_path / "incomplete.zip"
    with (
        zipfile.ZipFile(path) as original,
        zipfile.ZipFile(incomplete_path, "w") as incomplete,
    ):
        for name in original.namelist():
            if name != missing:
                incomplete.writestr(name, original.read(name))

    with pytest.raises(ValueError, match="Missing required BagIt metadata"):
        meta.read_ctao_metadata(incomplete_path)


def test_read_current_metadata_from_open_hdf5(tmp_path, ctao_product):
    path = tmp_path / "product.h5"
    _write_current_metadata(path, ctao_product, "hdf5")

    with tables.open_file(path) as h5file:
        assert meta.read_ctao_metadata(h5file) == ctao_product
        assert h5file.isopen


def test_read_fits_metadata_with_missing_optional_urls(tmp_path, ctao_product):
    product = ctao_product.model_copy(deep=True)
    product.model.url = None
    product.activity.software.url = None
    path = tmp_path / "product.fits"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)
        _write_current_metadata(path, product, "fits")

    assert meta.read_ctao_metadata(path) == product


def test_read_metadata_ignores_unrelated_attributes(tmp_path, ctao_product):
    path = tmp_path / "product.h5"
    with tables.open_file(path, mode="w") as h5file:
        meta.write_product_metadata_hdf5(ctao_product, h5file)
        h5file.root._v_attrs["unrelated"] = "metadata"

    assert meta.read_ctao_metadata(path) == ctao_product


def test_read_legacy_metadata_derives_product_type(legacy_file):
    with pytest.warns(meta.LegacyMetadataWarning, match="Legacy"):
        product = meta.read_ctao_metadata(legacy_file)

    assert product.description == "An Amazing Product"
    assert product.data == dp.ProductType(
        level=dp.DataLevel.DL1,
        division=dp.DataDivision.EVENT,
        association=dp.DataAssociation.SUBARRAY,
        type=dp.DataType.OBSERVATION_SIM,
    )
    assert product.contact.email == "a@b.com"


def test_legacy_metadata_preserves_valid_ids(reference):
    reference.product.id_ = "f08d6e7c-166e-4da2-b850-85a7a454c1e6"
    reference.activity.id_ = "fb9d405f-9163-4296-ac2d-f708e6a6b113"

    product = meta._legacy_to_product(reference.to_dict())

    assert product.instance.id == uuid.UUID(reference.product.id_)
    assert product.activity.id == uuid.UUID(reference.activity.id_)


def test_legacy_metadata_generates_missing_product_id(reference):
    legacy_metadata = reference.to_dict()
    del legacy_metadata["CTA PRODUCT ID"]

    with pytest.warns(meta.LegacyMetadataWarning, match="Legacy ctapipe metadata"):
        product = meta._legacy_to_product(legacy_metadata)

    assert product.instance.id.version == 7
    assert product.activity.id == uuid.UUID(reference.activity.id_)


@pytest.mark.parametrize(("field", "value"), [("product", "invalid"), ("activity", "")])
def test_legacy_metadata_replaces_invalid_ids(reference, field, value):
    if field == "product":
        reference.product.id_ = value
    else:
        reference.activity.id_ = value

    with pytest.warns(meta.LegacyMetadataWarning, match=f"invalid {field} id"):
        product = meta._legacy_to_product(reference.to_dict())

    if field == "product":
        assert product.instance.id.version == 7
        assert product.activity.id == uuid.UUID(reference.activity.id_)
    else:
        assert product.instance.id == uuid.UUID(reference.product.id_)
        assert product.activity.id.version == 7


def test_read_legacy_metadata_from_open_hdf5(legacy_file):
    with tables.open_file(legacy_file) as h5file:
        with pytest.warns(meta.LegacyMetadataWarning):
            product = meta.read_ctao_metadata(h5file)
        assert product.data.type is dp.DataType.OBSERVATION_SIM
        assert h5file.isopen


@pytest.mark.parametrize(
    ("levels", "expected_level", "expected_sublevel"),
    [
        ([DataLevel.R0], dp.DataLevel.R0, None),
        ([DataLevel.DL1_IMAGES], dp.DataLevel.DL1, dp.ProcessingSublevel.IMAGES),
        (
            [DataLevel.DL1_PARAMETERS],
            dp.DataLevel.DL1,
            dp.ProcessingSublevel.PARAMETERS,
        ),
        (
            [DataLevel.DL1_IMAGES, DataLevel.DL1_PARAMETERS],
            dp.DataLevel.DL1,
            dp.ProcessingSublevel.IMAGES | dp.ProcessingSublevel.PARAMETERS,
        ),
        ([DataLevel.R1, DataLevel.DL2], dp.DataLevel.DL2, None),
    ],
)
def test_legacy_data_level_and_sublevel_mapping(
    reference, levels, expected_level, expected_sublevel
):
    reference.product.data_levels = levels
    product = meta._legacy_to_product(reference.to_dict())
    assert product.data.level is expected_level
    assert product.instance.sublevel_id is expected_sublevel


def test_to_ctao_data_level():
    assert meta.to_ctao_data_level([]) is None
    assert meta.to_ctao_data_level([DataLevel.DL1_MUON]) is dp.DataLevel.DL1
    assert (
        meta.to_ctao_data_level([DataLevel.R1, DataLevel.DL1_IMAGES, DataLevel.DL2])
        is dp.DataLevel.DL2
    )


def test_legacy_product_type_missing_level_and_unknown_association(reference):
    reference.product.data_levels = []
    with pytest.warns(meta.LegacyMetadataWarning):
        product_type = meta._to_ctao_product_type(reference)

    assert product_type.level is dp.DataLevel.SIM

    reference.product.data_levels = [DataLevel.DL1_IMAGES]
    reference.product.data_association = "Other"
    with pytest.warns(meta.LegacyMetadataWarning, match="data association"):
        product_type = meta._to_ctao_product_type(reference)

    assert product_type.association is dp.DataAssociation.SUBARRAY


@pytest.mark.parametrize(
    ("instrument_class", "instrument_id", "expected"),
    [
        ("Telescope", "23", {"ae_class": dp.ArrayElementClass.TEL, "ae_id": 23}),
        ("Subarray", "17", {"subarray_id": 17}),
        ("Array", "not-an-integer", {}),
    ],
)
def test_legacy_instrument_mapping(
    reference, instrument_class, instrument_id, expected
):
    reference.instrument.site = "South"
    reference.instrument.class_ = instrument_class
    reference.instrument.id_ = instrument_id
    product = meta._legacy_to_product(reference.to_dict())

    assert product.instance.site_id is SiteID.CTAO_SOUTH
    for name, value in expected.items():
        assert getattr(product.instance, name) == value


@pytest.mark.parametrize("site", [None, "", "Unknown site"])
def test_legacy_site_mapping_uses_instance_default(site):
    expected = dp.InstanceIdentifier.model_fields["site_id"].default
    assert meta._legacy_site_id(site) is expected


def test_legacy_missing_optional_values_and_contact_defaults(reference):
    reference.product.data_model_url = " unspecified "

    # Intentionally set invalid values to test legacy metadata handling.
    # Suppress traitlets cross-validation to allow these values.
    with reference.contact.cross_validation_lock:
        reference.contact.name = "unknown"
        reference.contact.organization = ""
        reference.contact.email = "not-an-email"

    with pytest.warns(meta.LegacyMetadataWarning, match="invalid contact"):
        product = meta._legacy_to_product(reference.to_dict())

    assert product.contact == dp.Contact(
        name="unknown",
        organization="unknown",
        email="unknown@example.org",
    )
    assert product.model.url is None


def test_read_legacy_metadata_with_invalid_contact(tmp_path, reference):
    with reference.contact.cross_validation_lock:
        reference.contact.name = ""
        reference.contact.email = ""

    path = tmp_path / "legacy-invalid-contact.h5"
    with tables.open_file(path, mode="w") as h5file:
        meta.write_to_hdf5(reference.to_dict(), h5file)

    with pytest.warns(meta.LegacyMetadataWarning, match="Legacy"):
        product = meta.read_ctao_metadata(path)

    assert product.contact == dp.Contact(
        name="unknown",
        organization="CTA Consortium",
        email="unknown@example.org",
    )


@pytest.mark.parametrize(
    ("process_type", "expected"),
    [
        ("Simulation", dp.DataType.OBSERVATION_SIM),
        ("Observation", dp.DataType.OBSERVATION),
        ("Other", dp.DataType.OBSERVATION_SIM),
    ],
)
def test_legacy_data_type(reference, process_type, expected):
    reference.process.type_ = process_type
    product_type = meta._to_ctao_product_type(reference)

    assert product_type.type is expected


def test_invalid_and_missing_metadata(tmp_path, ctao_product):
    unsupported = tmp_path / "unsupported.h5"
    with tables.open_file(unsupported, mode="w"):
        pass

    with pytest.raises(ValueError, match="Unsupported metadata format"):
        meta.read_ctao_metadata(unsupported)

    with pytest.raises(ValueError, match="No legacy CTA reference metadata found"):
        meta.read_reference_metadata(unsupported)

    invalid = tmp_path / "invalid.h5"
    with tables.open_file(invalid, mode="w") as h5file:
        meta.write_product_metadata_hdf5(ctao_product, h5file)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", tables.NaturalNameWarning)
            h5file.root._v_attrs["contact.email"] = "invalid"

    with pytest.raises(ValidationError):
        meta.read_ctao_metadata(invalid)


def test_write_product_metadata_removes_only_legacy(tmp_path, ctao_product, reference):
    path = tmp_path / "product.h5"
    with tables.open_file(path, mode="w") as h5file:
        meta.write_to_hdf5(reference.to_dict(), h5file)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", tables.NaturalNameWarning)
            h5file.root._v_attrs["CONTEXT custom"] = "keep"
        meta.write_product_metadata_hdf5(ctao_product, h5file, remove_legacy=True)
        attributes = meta._read_hdf5_attributes(h5file)

    assert not any(name.startswith("CTA ") for name in attributes)
    assert attributes["CONTEXT custom"] == "keep"
    assert attributes["data.level"] == "DL1"


def test_write_product_metadata_replaces_current_attributes(tmp_path, ctao_product):
    path = tmp_path / "product.h5"
    without_activity = ctao_product.model_copy(update={"activity": None})

    with tables.open_file(path, mode="w") as h5file:
        meta.write_product_metadata_hdf5(ctao_product, h5file)
        assert "activity.name" in h5file.root._v_attrs

        meta.write_product_metadata_hdf5(without_activity, h5file)
        attributes = meta._read_hdf5_attributes(h5file)

    assert not any(name.startswith("activity.") for name in attributes)
    assert meta.read_ctao_metadata(path) == without_activity


def test_reprs(reference):
    assert isinstance(repr(reference), str)
    assert isinstance(repr(reference.activity), str)
    assert isinstance(repr(reference.product), str)
    assert isinstance(repr(reference.contact), str)
    assert isinstance(repr(reference.instrument), str)
    assert isinstance(repr(reference.process), str)


def test_get_compatible_metadata_versions(monkeypatch):
    monkeypatch.setattr(
        dp.Product,
        "migration_history",
        lambda: [
            {"from": "1.0.0", "to": "1.1.0", "operations": []},
            {"from": "1.1.0", "to": "2.0.0", "operations": []},
            {"from": "0.5.0", "to": "0.6.0", "operations": []},
        ],
    )

    expected = {
        "1.0.0",
        "1.1.0",
        "2.0.0",
    }
    assert meta.get_compatible_metadata_versions("2.0.0") == expected


def test_configurable_contact_validation():
    default_contact = meta.Contact()
    assert not default_contact.modified
    assert default_contact.to_model() == dp.Contact(
        name="unknown",
        organization="unknown",
        email="unknown@example.org",
    )

    contact = meta.Contact(
        name="Test User",
        organization="CTAO",
        email="test@example.org",
    )
    assert contact.modified
    assert contact.to_model() == dp.Contact(
        name="Test User",
        organization="CTAO",
        email="test@example.org",
    )
    assert contact.to_dict() == contact.to_model().model_dump(mode="json")

    with pytest.raises(TraitError, match="valid email address"):
        contact.email = "invalid"


def test_configurable_curation_validation():
    default_curation = meta.Curation()
    assert not default_curation.modified
    assert default_curation.to_model() == dp.Curation()

    curation = meta.Curation(release="test")
    assert curation.modified
    assert curation.to_model() == dp.Curation(release="test")
    assert curation.to_dict() == curation.to_model().model_dump(mode="json")


def test_configurable_product_metadata_validation(ctao_product):
    default_product_info = meta.ProductMetadata()
    assert not default_product_info.modified

    product_info = meta.ProductMetadata(
        description="Test product",
        disclaimer="Test disclaimer",
        instance={"category": "A", "site_id": "CTAO-North"},
        activity={"configuration_id": "configured"},
        observation={
            "location": {
                "longitude": -17.892005 * u.deg,
                "latitude": 28.762164 * u.deg,
                "height": 2200 * u.m,
            }
        },
        simulation={
            "production_name": "PROD_TEST",
            "node": {
                "nsb_factor": 1,
            },
        },
    )
    assert product_info.modified
    values = ctao_product.model_dump()
    values.pop("description")
    values.pop("disclaimer")
    values["instance"] = ctao_product.instance.model_copy(
        update={"site_id": SiteID.CTAO_SOUTH}
    )
    values["activity"] = ctao_product.activity
    values["simulation"] = dp.Simulation(
        production_name="PROD_ORIGINAL",
        node=dp.SimulationGridNode(
            zenith=20 * u.deg,
            azimuth=180 * u.deg,
            nsb_factor=0.5,
        ),
    )

    product = product_info.to_model(**values)
    assert product.description == "Test product"
    assert product.disclaimer == "Test disclaimer"
    assert product.instance.obs_id == ctao_product.instance.obs_id
    assert product.instance.category is dp.DataProcessingCategory.A
    assert product.instance.site_id is SiteID.CTAO_NORTH
    assert product.activity.configuration_id == "configured"
    assert product.observation.location.longitude == -17.892005 * u.deg
    assert product.observation.location.latitude == 28.762164 * u.deg
    assert product.observation.location.height == 2200 * u.m
    assert product.simulation.production_name == "PROD_TEST"
    assert product.simulation.node.zenith == 20 * u.deg
    assert product.simulation.node.azimuth == 180 * u.deg
    assert product.simulation.node.nsb_factor == 1
    assert product_info.to_dict() == {
        "description": "Test product",
        "disclaimer": "Test disclaimer",
        "instance": {
            "category": dp.DataProcessingCategory.A,
            "site_id": SiteID.CTAO_NORTH,
        },
        "activity": {"configuration_id": "configured"},
        "observation": {
            "location": dp.GeodeticEarthLocation(
                longitude=-17.892005 * u.deg,
                latitude=28.762164 * u.deg,
                height=2200 * u.m,
            )
        },
        "simulation": {
            "production_name": "PROD_TEST",
            "node": {
                "nsb_factor": 1,
            },
        },
    }

    with pytest.raises(TraitError, match="cannot be configured"):
        meta.ProductMetadata(instance={"target_id": "Crab"})

    with pytest.raises(TraitError, match="cannot be configured"):
        meta.ProductMetadata(activity={"name": "custom"})

    with pytest.raises(TraitError, match="cannot be configured"):
        meta.ProductMetadata(observation={"coverage": {}})

    with pytest.raises(TraitError, match="Unknown simulation fields"):
        meta.ProductMetadata(simulation={"product_name": "invalid"})

    with pytest.raises(TraitError, match="simulation.node must be a dictionary"):
        meta.ProductMetadata(simulation={"node": "invalid"})

    with pytest.raises(TraitError, match="cannot be configured"):
        meta.ProductMetadata(simulation={"node": {"zenith": 10 * u.deg}})

    values["simulation"] = dp.Simulation(production_name="PROD_ORIGINAL")
    with pytest.raises(TraitError, match="node is None"):
        product_info.to_model(**values)

    with pytest.raises(TraitError):
        meta.ProductMetadata().to_model()
