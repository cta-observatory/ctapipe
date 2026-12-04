"""
Data Quality selection
"""

__all__ = ["QualityQuery", "QualityCriteriaError"]

from typing import TYPE_CHECKING, Any

import numpy as np  # for use in selection functions
from astropy.table import Table
from numpy.typing import NDArray
from traitlets.config import Config

from .component import Component
from .expression_engine import ExpressionEngine
from .feature_generator import shallow_copy_table
from .traits import List, Tuple, Unicode

if TYPE_CHECKING:
    from ctapipe.core.tool import Tool


class QualityCriteriaError(TypeError):
    """Signal a problem with a user-defined selection criteria function"""


class QualityQuery(Component):
    """
    Apply configurable selection criteria to the same input.

    Configure the criteria at runtime or in a configuration file. Each call returns a
    boolean array and tracks how often each criterion passes, both individually and
    after applying preceding criteria.

    Parameters
    ----------
    config
        Configuration to use when no parent is provided.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    **kwargs
        Trait values that override the configuration. Set ``quality_criteria`` to pairs
        of labels and selection expressions.
    """

    quality_criteria = List(
        Tuple(Unicode(), Unicode()),
        help=(
            "list of tuples of ('<description', 'expression string') to accept "
            "(select) a given data value.  E.g. ``[('mycut', 'x > 3'),]``. "
            "You may use ``numpy`` as ``np`` and ``astropy.units`` as ``u``,"
            " but no other modules."
        ),
    ).tag(config=True)

    passed_all_column_name = Unicode(
        default_value="PASSED_ALL",
        help=(
            "Name of the column that `add_table_mask_columns` adds with the combination"
            " of all criteria. Change it if several queries mark the same table."
        ),
    ).tag(config=True)

    def __init__(
        self,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config=config, parent=parent, **kwargs)

        # add a selection to count all entries and make it the first one
        self.criteria_names = [n for (n, _) in self.quality_criteria]
        self.expressions = [e for (_, e) in self.quality_criteria]

        self.engine = ExpressionEngine(self.quality_criteria)
        for _, expr in self.quality_criteria:
            if "lambda" in expr:
                raise ValueError(
                    "As of ctapipe 0.16, do not give lambda expressions"
                    " to QualityQuery. Directly give the expression."
                    " E.g. instead of `lambda p: p.hillas.width.value > 0`"
                    " use `parameters.hillas.width.value > 0`"
                )

        # arrays for recording overall statistics, add one for total count
        n = len(self.quality_criteria) + 1
        self._counts = np.zeros(n, dtype=np.int64)
        self._cumulative_counts = np.zeros(n, dtype=np.int64)

    def to_table(self, functions: bool = False) -> Table:
        """
        Return a tabular view of the latest quality summary

        The columns are
        - *criteria*: name of each criterion
        - *counts*: counts of each criterion independently
        - *cum_counts*: counts of cumulative application of each criterion in order

        Parameters
        ----------
        functions
            include the function string as a column

        Returns
        -------
        astropy.table.Table
        """
        from astropy.table import Table

        cols = {
            "criteria": ["TOTAL"] + self.criteria_names,
            "counts": self._counts,
            "cumulative_counts": self._cumulative_counts,
        }
        if functions:
            cols["func"] = ["True"] + self.expressions
        return Table(cols)

    def __str__(self):
        """Print a formatted string representation of the entire table."""
        return str(self.to_table())

    def __call__(self, **kwargs: Any) -> np.ndarray:
        """
        Test that value passes all cuts

        Parameters
        ----------
        **kwargs
            Are passed as locals to evaluate the given expression

        Returns
        -------
        np.ndarray:
            array of booleans with results of each selection criterion in order
        """
        # add 1 for total
        result = np.ones(len(self.quality_criteria) + 1, dtype=bool)

        for i, res in enumerate(self.engine(kwargs), start=1):
            result[i] = res

        self._counts += result.astype(int)
        self._cumulative_counts += result.cumprod()
        return result[1:]  # strip off TOTAL criterion, since redundant

    def get_table_mask(self, table: Table) -> NDArray[np.bool_]:
        """
        Get a boolean mask for the entries that pass the quality checks.

        Parameters
        ----------
        table
            Table with columns matching the expressions used in the
            `QualityQuery.quality_criteria`.

        Returns
        -------
        mask : np.ndarray[bool]
            Boolean mask of valid entries.
        """
        n_criteria = len(self.quality_criteria) + 1
        result = np.ones((n_criteria, len(table)), dtype=bool)

        for i, res in enumerate(self.engine(table), start=1):
            result[i] = res

        self._counts += np.count_nonzero(result, axis=1)
        self._cumulative_counts += np.count_nonzero(np.cumprod(result, axis=0), axis=1)
        return np.all(result, axis=0)

    def add_table_mask_columns(self, table: Table) -> Table:
        """
        Return a shallow copy of the table with boolean columns for each criterion.

        A final column, named by `QualityQuery.passed_all_column_name`, is true for the
        entries that pass all criteria. The input table does not gain any columns,
        but the returned table shares the data of its existing columns.

        Parameters
        ----------
        table
            Table with columns matching the expressions used in the
            `QualityQuery.quality_criteria`.

        Returns
        -------
        Table :
            Shallow copy of the table plus new columns per criterion and the
            combination of all criteria.

        Raises
        ------
        QualityCriteriaError
            If the name of a criterion or of the combined column is already a column
            of the table or is used more than once.
        """
        names = [*self.criteria_names, self.passed_all_column_name]
        collisions = [
            name
            for i, name in enumerate(names)
            if name in table.colnames or name in names[:i]
        ]
        if collisions:
            raise QualityCriteriaError(
                f"Cannot add mask columns, criteria names are not unique: {collisions}."
                " Rename them so they differ from each other and from the columns of"
                " the table."
            )

        table = shallow_copy_table(table)
        n_criteria = len(self.quality_criteria) + 1
        result = np.ones((n_criteria, len(table)), dtype=bool)

        for i, res in enumerate(self.engine(table), start=1):
            result[i] = res

        for name, mask in zip(self.criteria_names, result[1:]):
            table[name] = mask

        table[self.passed_all_column_name] = np.all(result, axis=0)

        self._counts += np.count_nonzero(result, axis=1)
        self._cumulative_counts += np.count_nonzero(np.cumprod(result, axis=0), axis=1)

        return table
