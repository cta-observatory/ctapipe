import astropy.units as u
import numpy as np


def _default_column_for_length(default, n_rows):
    """Return the default to broadcast, or an empty column with matching units."""
    if n_rows == 0:
        if isinstance(default, u.Quantity):
            return u.Quantity([], unit=default.unit)
        return np.full(0, default)

    return default


def add_defaults_and_meta(table, container, prefix=None, add_tel_prefix=False):
    """
    Add default columns and container field metadata to a table in place.

    Parameters
    ----------
    table : astropy.table.Table
        Table to update. Missing fields with a default also get columns in an
        empty table, with units preserved for quantity defaults.
    container : type[ctapipe.core.Container]
        Container class providing the fields, descriptions and defaults.
    prefix : str, optional
        Prefix for column names. Defaults to the container's default prefix.
    add_tel_prefix : bool, optional
        If true, insert ``tel_`` after the prefix and skip the ``telescopes``
        field.
    """
    if prefix is None:
        prefix = container.default_prefix

    n_rows = len(table)
    col_prefix = f"{prefix}_tel_" if add_tel_prefix else f"{prefix}_"

    for name, field in container.fields.items():
        if add_tel_prefix and name == "telescopes":
            continue

        colname = f"{col_prefix}{name}"

        if colname not in table.colnames and field.default is not None:
            table[colname] = _default_column_for_length(field.default, n_rows)

        if colname in table.colnames:
            table[colname].description = field.description

        # add column name without prefix to column meta, needed for container reading
        table[colname].meta["NAME"] = name
