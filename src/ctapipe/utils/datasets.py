# Licensed under a 3-clause BSD style license - see LICENSE.rst

"""Locate and load datasets used by ctapipe.

Look for named datasets in configured directories or the download cache,
and fetch them from the configured server when needed. The module also
loads table and structured datasets and locates bundled resources.
"""

import gzip
import json
import logging
import os
import re
from functools import partial
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any, Literal

import yaml
from astropy.table import Table
from requests.exceptions import HTTPError

from ..compat import ECSV_FMT
from ..core import Provenance
from .download import download_file_cached, get_cache_path

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_URL",
    "find_all_matching_datasets",
    "find_in_path",
    "get_dataset_path",
    "get_default_url",
    "get_file_type",
    "get_searchpath_dirs",
    "get_structured_dataset",
    "get_table_dataset",
    "resource_file",
    "try_filetypes",
]


#: default base URL for downloading datasets
DEFAULT_URL = "https://minio-cta.zeuthen.desy.de/dpps-testdata-public/data/ctapipe-test-data/v1.1.0/"


def get_default_url() -> str:
    """Get the default download url for datasets

    First tries to look-up CTAPIPE_DATASET_URL and then falls
    back to ``DEFAULT_URL``
    """
    return os.getenv("CTAPIPE_DATASET_URL", DEFAULT_URL)


def get_searchpath_dirs(
    searchpath: str | None = None, url: str | None = None
) -> list[Path]:
    """Returns a list of dirs in specified searchpath

    Parameters
    ----------
    searchpath
        Colon-separated directory list, with environment-variable expansion. None uses
        ``CTAPIPE_SVC_PATH``.
    url
        Dataset server base URL identifying the cache directory to append. None uses the
        configured default URL.
    """
    if url is None:
        url = get_default_url()

    if searchpath is None:
        searchpath = os.getenv("CTAPIPE_SVC_PATH")

    if searchpath == "" or searchpath is None:
        searchpaths = []
    else:
        searchpaths = [Path(p) for p in os.path.expandvars(searchpath).split(":")]
    searchpaths.append(get_cache_path(url))
    return searchpaths


def find_all_matching_datasets(
    pattern: str,
    searchpath: str | None = None,
    regexp_group: int | None = None,
    url: str | None = None,
) -> list[Path] | list[str]:
    """
    Find matching dataset names in the configured search locations.

    Search the supplied directories and the download cache for the selected URL.
    The directory list defaults to ``CTAPIPE_SVC_PATH``. This searches local files
    only. It does not query the remote server.

    Parameters
    ----------
    pattern
        Regular expression matched against each entry name from the start.
    searchpath
        Colon-separated directories to search before the cache.
    regexp_group
        Capture group to return instead of each matching path.
    url
        Dataset server URL used to locate the cache. Defaults to the configured URL.

    Returns
    -------
    list of pathlib.Path or list of str
        Distinct matches in no guaranteed order. With ``regexp_group`` the
        result contains the captured strings instead of paths.
    """
    if url is None:
        url = get_default_url()

    results = set()

    if searchpath is None:
        searchpath = os.getenv("CTAPIPE_SVC_PATH")
    search_path_dirs = get_searchpath_dirs(searchpath, url=url)

    # first check search path
    for path in search_path_dirs:
        if path.is_dir():
            for entry in path.iterdir():
                match = re.match(pattern, entry.name)
                if match:
                    if regexp_group is not None:
                        results.add(match.group(regexp_group))
                    else:
                        results.add(entry)

    return list(results)


def find_in_path(
    filename: str | os.PathLike[str], searchpath: str | None, url: str | None = None
) -> Path | None:
    """
    Search in searchpath for filename, returning full path.

    Parameters
    ----------
    filename
        filename to find
    searchpath
        Colon-separated directories to search. None uses ``CTAPIPE_SVC_PATH``.
    url
        Dataset server base URL used to locate the local download cache.
        None uses the configured default URL.

    Returns
    -------
    pathlib.Path or None
        Path to the first match, or None if the file was not found.

    """
    if url is None:
        url = get_default_url()

    for directory in get_searchpath_dirs(searchpath, url=url):
        path = directory / filename
        if path.exists():
            return path

    return None


def get_dataset_path(filename: str, url: str | None = None) -> Path:
    """
    Find the full path to a named ctapipe dataset.

    Supply the filename without its directory.

    This will first search for the file in directories listed in
    the environment variable CTAPIPE_SVC_PATH (if set), and if not found,
    will check the test data server.

    Parameters
    ----------
    filename
        name of dataset to fetch
    url
        Base URL used for downloading the dataset and locating its local cache.
        None uses the configured default URL.

    Returns
    -------
    pathlib.Path
        Path to the local dataset file.
    """
    searchpath = os.getenv("CTAPIPE_SVC_PATH")
    if url is None:
        url = get_default_url()

    if searchpath:
        filepath = find_in_path(filename=filename, searchpath=searchpath, url=url)

        if filepath:
            return filepath

    # last, try downloading the data
    try:
        return download_file_cached(filename, default_url=url, progress=True)
    except HTTPError as e:
        # let 404 raise the FileNotFoundError instead of HTTPError
        if e.response.status_code != 404:
            raise

    raise FileNotFoundError(
        f"Couldn't find resource: '{filename}' locally, in CTAPIPE_SVC_PATH "
        "or on the test data server."
    )


def try_filetypes(
    basename: str, role: str, file_types: dict, url: str | None = None, **kwargs: Any
) -> Table:
    """
    Load a dataset as an Astropy table using the available file type.

    Parameters
    ----------
    basename
        base-name (without extension) of the dataset
    role
        Provenance role. It should be set to the CTA data hierarchy name when
        possible (e.g. dl1.sub.svc.arraylayout). This will be recorded in the
        provenance system.
    file_types
        Mapping of file extensions to readers.
    url
        URL where the dataset is stored.
    **kwargs
        extra arguments to pass to Table.read()

    Returns
    -------
    table : astropy.table.Table
        Table containing the data in a dataser from an available file
        type entry.

    """
    if url is None:
        url = get_default_url()
    path = None

    # look first in search paths (includes cache)
    # so we respect user provided paths and don't have to try non-existing downloads
    search_paths = get_searchpath_dirs(url=url)
    for search_path in search_paths:
        for ext, reader in file_types.items():
            filename = basename + ext

            if (search_path / filename).exists():
                path = search_path / filename
                break

        if path is not None:
            break

    # no cache hit
    if path is None:
        for ext, reader in file_types.items():
            filename = basename + ext
            try:
                path = get_dataset_path(filename, url=url)
                break
            except (FileNotFoundError, HTTPError):
                pass

    if path is not None:
        table = reader(path, **kwargs)
        Provenance().add_input_file(path, role)
        return table

    raise FileNotFoundError(
        "Couldn't find any file: {}[{}]".format(basename, ", ".join(file_types))
    )


def get_table_dataset(table_name: str, role: str = "resource", **kwargs: Any) -> Table:
    """
    Get a tabular dataset as an `astropy.table.Table` object

    Parameters
    ----------
    table_name
        base name of table, without file extension
    role
        should be set to the CTA data hierarchy name when possible (e.g.
        dl1.sub.svc.arraylayout). This will be recorded in the provenance
        system.
    **kwargs
        extra arguments to pass to Table.read()

    Returns
    -------
    Table
    """
    # a mapping of types (keys) to any extra keyword args needed for
    # table.read()
    table_types = {
        ".fits.gz": Table.read,
        ".fits": Table.read,
        ".ecsv": partial(Table.read, format=ECSV_FMT),
        ".ecsv.txt": partial(Table.read, format=ECSV_FMT),
    }

    return try_filetypes(table_name, role, table_types, **kwargs)


def get_structured_dataset(
    basename: str, role: str = "resource", **kwargs: Any
) -> dict:
    """
    Find and return a YAML or JSON dataset as a dictionary

    Parameters
    ----------
    basename
        base-name (without extension) of the dataset
    role
        provenence role
    **kwargs
        Keyword arguments forwarded to the loader for the selected file format.

    Returns
    -------
    dict:
       dictionary of data in the file
    """

    def load_yaml(path, **kwargs):
        with open(path, "rb") as f:
            return yaml.safe_load(f, **kwargs)

    def load_json(path, **kwargs):
        with open(path, "rb") as f:
            return json.load(f, **kwargs)

    # a mapping of types (keys) to any extra keyword args needed for
    # table.read()
    structured_types = {".yaml": load_yaml, ".yml": load_yaml, ".json": load_json}
    return try_filetypes(basename, role, structured_types, **kwargs)


def resource_file(filename: str | os.PathLike[str]) -> Traversable:
    """Get the absolute path of ctapipe resource files.

    Parameters
    ----------
    filename
        Name or relative path of a file in the package's resource directory.
    """
    return files("ctapipe").joinpath("resources", filename)


def get_file_type(
    path: str | Path,
) -> Literal["hdf5", "fits", "ecsv", "json", "zip"] | None:
    """Determine the file type from its contents.

    Supports HDF5, FITS, ECSV, JSON, and ZIP, including gzip-compressed files.
    Returns None if the file type is not recognized.

    Parameters
    ----------
    path
        File whose leading bytes are inspected to determine the format.
    """
    path = Path(path)
    header_bytes = 8

    with path.open("rb") as f:
        first_bytes = f.read(header_bytes)

    if first_bytes.startswith(b"\x1f\x8b"):
        with gzip.open(path, "rb") as f:
            first_bytes = f.read(header_bytes)

    if first_bytes.startswith(b"\x89HDF\r\n\x1a\n"):
        return "hdf5"

    if first_bytes.startswith(b"SIMPLE"):
        return "fits"

    if first_bytes.startswith(b"# %ECSV"):
        return "ecsv"

    if first_bytes.lstrip().startswith(b"{"):
        return "json"

    if first_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        return "zip"

    return None
