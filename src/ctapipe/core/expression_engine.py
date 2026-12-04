"""
Expression Engine
"""

import collections.abc as _abc

import astropy.units as u  # for use in selection functions
import numpy as np  # for use in selection functions

# the following are what are allowed to be used
# in selection functions (passed to eval())
ALLOWED_GLOBALS = {"u": u, "np": np}  # astropy units  # numpy

for func in ("sin", "cos", "tan", "arctan2", "log", "log10", "exp", "sqrt"):
    ALLOWED_GLOBALS[func] = getattr(np, func)


class ExpressionError(TypeError):
    """Signal a problem with a user-defined selection criteria function"""


class ExpressionEngine:
    """
    Compile expressions on init, evaluate on call.

    The expressions are evaluated as python code in the context that is passed.
    Additionally, astropy.units is exposed as ``u`` and numpy as ``np``.

    Basic mathematical functions are also exposed without the np prefix.

    Parameters
    ----------
    expressions
        Pairs of result names and Python expressions. Expressions are compiled in the
        given order and evaluated against the provided locals.
    """

    def __init__(self, expressions: _abc.Sequence[tuple[str, str]]) -> None:
        self.expressions = expressions
        self._compile()

    def _compile(self):
        self.compiled = []
        for name, expression in self.expressions:
            try:
                self.compiled.append(compile(expression, __name__, mode="eval"))
            except Exception as err:
                raise ExpressionError(
                    f"Error compiling expression '{expression}' for {name}\n"
                    f"{type(err).__name__}: {err}"
                ) from err

    def __call__(self, locals: _abc.Mapping[str, object]) -> _abc.Iterator[object]:
        """
        Evaluate the configured expressions in order.

        Parameters
        ----------
        locals
            Local names and values available to the expressions.

        Yields
        ------
        object
            Result of each expression in configuration order.

        Raises
        ------
        ExpressionError
            If an expression cannot be evaluated.
        """
        for compiled, expression in zip(self.compiled, self.expressions):
            try:
                yield eval(compiled, ALLOWED_GLOBALS, locals)
            except NameError as err:
                raise ExpressionError(
                    f"Error evaluating expression '{expression}': {err}"
                ) from None
            except Exception as err:
                raise ExpressionError(
                    f"Error evaluating expression '{expression}': {err}"
                ) from err

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["compiled"]
        return state

    def __setstate__(self, state):
        self.__dict__ = state
        self._compile()
