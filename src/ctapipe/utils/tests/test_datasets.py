import gzip
import json
import os
from pathlib import Path

import pytest
import yaml

from ctapipe.utils import datasets


def test_find_datasets():
    # find all datasets matching pattern
    r = datasets.find_all_matching_datasets(r"(.*)\.camgeom\.fits\.gz")
    assert len(r) > 3

    # get the full filename for a resources
    assert datasets.get_dataset_path(r[0].name).exists()

    # try using a pattern
    r = datasets.find_all_matching_datasets(r"(.*)\.camgeom\.fits\.gz", regexp_group=1)
    assert not str(r[0]).endswith("gz")


def test_datasets_in_custom_path(tmpdir_factory, monkeypatch, server):
    """
    check that a dataset in a user-defined CTAPIPE_SVC_PATH is located
    """

    tmpdir1 = tmpdir_factory.mktemp("datasets1")
    tmpdir2 = tmpdir_factory.mktemp("datasets2")
    monkeypatch.setenv("CTAPIPE_SVC_PATH", ":".join([str(tmpdir1), str(tmpdir2)]))

    # create a dummy dataset to search for:

    dataset_name = "test_dataset_1.txt"
    dataset_path = str(tmpdir1.join(dataset_name))

    with open(dataset_path, "w") as fp:
        fp.write("test test test")

    # try to find dummy dataset
    path = datasets.get_dataset_path(dataset_name)
    assert path == Path(dataset_path)

    with pytest.raises(FileNotFoundError):
        datasets.get_dataset_path("does_not_exist", url=server.url)

    # try using find_all_matching_datasets:

    ds = datasets.find_all_matching_datasets(
        "test.*", searchpath=os.environ["CTAPIPE_SVC_PATH"]
    )
    assert dataset_name in {d.name for d in ds}


def test_structured_datasets(tmpdir, monkeypatch):
    import warnings

    from ctapipe.core.provenance import MissingReferenceMetadata

    test_data = {"x": [1, 2, 3, 4, 5], "y": "test_json"}

    monkeypatch.setenv("CTAPIPE_SVC_PATH", ":".join([str(tmpdir)]))

    with tmpdir.join("data_test.json").open(mode="w") as fp:
        json.dump(test_data, fp)
    with tmpdir.join("data_test.json").open(mode="w") as fp:
        json.dump(test_data, fp)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MissingReferenceMetadata)
        data1 = datasets.get_structured_dataset("data_test")
    assert data1["x"] == [1, 2, 3, 4, 5]
    assert data1["y"] == "test_json"
    tmpdir.join("data_test.json").remove()

    test_data["y"] = "test_yaml"
    with tmpdir.join("data_test.yaml").open(mode="w") as fp:
        yaml.dump(test_data, fp)
    test_data["y"] = "test_yaml"
    with tmpdir.join("data_test.yaml").open(mode="w") as fp:
        yaml.dump(test_data, fp)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MissingReferenceMetadata)
        data1 = datasets.get_structured_dataset("data_test")
    assert data1["x"] == [1, 2, 3, 4, 5]
    assert data1["y"] == "test_yaml"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"\x89HDF\r\n\x1a\n", "hdf5"),
        (b"SIMPLE  =", "fits"),
        (b"# %ECSV 1.0\n", "ecsv"),
        (b'{"key": "value"}', "json"),
        (b'  {"key": "value"}', "json"),
        (b"PK\x03\x04", "zip"),
        (b"PK\x05\x06", "zip"),
        (b"PK\x07\x08", "zip"),
        (b"unknown format", None),
    ],
)
def test_get_file_type(tmp_path, content, expected):
    path = tmp_path / "test.dat"
    path.write_bytes(content)

    assert datasets.get_file_type(path) == expected


def test_get_file_type_gzip(tmp_path):
    path = tmp_path / "test.fits.gz"
    path.write_bytes(gzip.compress(b"SIMPLE  ="))

    assert datasets.get_file_type(path) == "fits"
