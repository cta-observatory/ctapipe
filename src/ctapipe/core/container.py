"""Define structured containers and their fields for passing data between components.

Fields describe defaults, units, and validation constraints. Containers
can be nested or grouped in maps keyed by identifiers such as telescope ID.
"""

import logging
import warnings
from collections import defaultdict
from collections.abc import Iterator, KeysView
from enum import Enum, auto
from functools import partial
from inspect import isclass
from pprint import pformat
from textwrap import dedent, wrap
from typing import Any, Callable, Self, Type, overload

import numpy as np
from astropy.units import Quantity, Unit, UnitBase, UnitConversionError
from numpy.typing import DTypeLike, NDArray

log = logging.getLogger(__name__)

__all__ = ["Container", "Field", "FieldValidationError", "Map", "TimeResolution"]


def _fqdn(obj):
    return f"{obj.__module__}.{obj.__qualname__}"


class FieldValidationError(ValueError):
    """Raised when a value does not satisfy a container field's constraints."""

    pass


class TimeResolution(Enum):
    """Determines which format is used for storing astropy Time objects."""

    #: Low resolution timestamp
    #:
    #: Stored as float64 time elapsed since epoch,
    #: achieving ~ms time resolution depending on epoch
    LOW = auto()
    #: High resolution timestamp
    #:
    #: Stored as two 32-bit unsigned integers
    #: unix TAI seconds and quarter nanoseconds
    HIGH = auto()


class Field[T]:
    """
    Class for storing data in a `Container`.

    Parameters
    ----------
    default :
        Default value of the item. This will be set when the `Container`
        is constructed, as well as when  ``Container.reset`` is called.
        The value passed to ``default`` should be immutable, as it is
        assigned as is to each new container instance.
        For mutable default values, use ``default_factory`` instead.
    description
        Help text associated with the item
    default_factory
        A callable providing a fresh instance as default value.
    unit
        unit to convert to when writing output, or None for no conversion
    ucd
        universal content descriptor (see Virtual Observatory standards)
    dtype
        expected data type of the value, None to ignore in validation.
        Means value is expected to be a numpy array or astropy quantity
    type
        expected type of value
    ndim
        expected dimensionality of the data, for arrays, None to ignore
    allow_none
        if the value of None is given to this Field, skip validation
    max_length
        For string fields, the maximum number of bytes in the UTF-8 encoding.
    time_resolution
        For time fields, whether to serialize as high or low resolution
        timestamp.
    """

    # only default provided
    @overload
    def __init__(
        self,
        default: T,
        description: str = "",
        *,
        unit: None = None,
        ucd: Any = None,
        dtype: None = None,
        type: None = None,
        ndim: None = None,
        allow_none: bool = False,
        max_length: None = None,
        default_factory: None = None,
        time_resolution: None | TimeResolution = None,
    ): ...

    # only default_factory provided
    @overload
    def __init__(
        self,
        default: None = None,
        description: str = "",
        *,
        default_factory: Type[T] | Callable[[], T],
        unit: None = None,
        ucd: Any = None,
        dtype: None = None,
        type: Type[T] | None = None,
        ndim: None = None,
        allow_none: bool = False,
        max_length: None = None,
        time_resolution: None = None,
    ): ...

    # default and type given
    @overload
    def __init__[T1, T2](
        self: "Field[T1 | T2]",
        default: T1,
        description: str = "",
        *,
        type: Type[T2],
        unit: None = None,
        ucd: Any = None,
        dtype: None = None,
        ndim: None = None,
        allow_none: bool = False,
        max_length: None = None,
        default_factory: None = None,
        time_resolution: None | TimeResolution = None,
    ): ...

    # None default but unit provided -> Quantity | None
    @overload
    def __init__(
        self: "Field[Quantity | None]",
        default: None,
        description: str = "",
        *,
        unit: UnitBase,
        type: None = None,
        ucd: Any = None,
        dtype: None = None,
        ndim: None = None,
        allow_none: bool = False,
        max_length: None = None,
        default_factory: None = None,
        time_resolution: None = None,
    ): ...

    # array case
    @overload
    def __init__(
        self: "Field[NDArray | None]",
        default: None,
        description: str = "",
        *,
        unit: None = None,
        type: None = None,
        ucd: Any = None,
        dtype: None | DTypeLike = None,
        ndim: None | int = None,
        allow_none: bool = False,
        max_length: None = None,
        default_factory: None = None,
        time_resolution: None = None,
    ): ...

    def __init__(
        self,
        default: Any = None,
        description: str | None = "",
        *,
        default_factory: Type[T] | Callable[[], T] | None = None,
        unit: str | UnitBase | None = None,
        ucd: str | None = None,
        dtype: DTypeLike | None = None,
        type: type | None = None,
        ndim: int | None = None,
        allow_none: bool = True,
        max_length: int | None = None,
        time_resolution: None | TimeResolution = None,
    ) -> None:
        self.default = default
        self.default_factory = default_factory
        self.description = description
        self.unit = Unit(unit) if unit is not None else None
        self.ucd = ucd
        self.dtype = np.dtype(dtype) if dtype is not None else None
        self.type = type
        self.ndim = ndim
        self.allow_none = allow_none
        self.max_length = max_length
        self.time_resolution = time_resolution

        if default_factory is not None and default is not None:
            raise ValueError("Must only provide one of default or default_factory")

    # we only specify the Descriptor protocol __get__ & __set__ here has it helps type checkers
    # and IDEs to provide insights on types of container fields. It is not actually used at runtime
    # since the ContainerMeta turns Fields into __slots__ based access to member variables.
    # 1. When accessed via the class (e.g., MyContainer.foo), only owner present
    @overload
    def __get__(self, instance: None, owner: Any) -> Self: ...

    # 2. access via instance, both arguments present
    @overload
    def __get__(self, instance: "Container", owner: "Type[Container]") -> T: ...

    def __get__(
        self, instance: "Container | None", owner: "Type[Container]"
    ) -> T | Self:
        raise NotImplementedError(
            f"Fields should only be used with Containers ({instance, owner})"
        )

    def __set__(self, instance: "Container | None", value: T) -> None:
        raise NotImplementedError(
            f"Fields should only be used with Containers ({instance, value})"
        )

    def __repr__(self):
        if self.default_factory is not None:
            if isclass(self.default_factory):
                default = _fqdn(self.default_factory)
            elif isinstance(self.default_factory, partial):
                # case for `partial(Map, Container)`
                cls = _fqdn(self.default_factory.args[0])
                if self.default_factory.func is Map:
                    func = "Map"
                else:
                    func = repr(self.default_factory.func)
                default = f"{func}({cls})"
            else:
                # make sure numpy arrays are not dominating everything
                with np.printoptions(threshold=4, precision=3, edgeitems=2):
                    default = str(self.default_factory())
        else:
            default = str(self.default)
        cmps = [f"Field(default={default}"]
        if self.unit is not None:
            cmps.append(f", unit={self.unit}")
        if self.dtype is not None:
            cmps.append(f", dtype={self.dtype}")
        if self.ndim is not None:
            cmps.append(f", ndim={self.ndim}")
        if self.type is not None:
            cmps.append(f", type={self.type.__name__}")
        if self.allow_none is False:
            cmps.append(", allow_none=False")
        if self.max_length is not None:
            cmps.append(f", max_length={self.max_length}")
        cmps.append(")")
        return "".join(cmps)

    def __str__(self):
        desc = f"{self.description} with default {self.default}"
        if self.unit is not None:
            desc += f" [{self.unit}]"
        if self.ndim is not None:
            desc += f" as a {self.ndim}-D array"
        if self.dtype is not None:
            desc += f" with dtype {self.dtype}"
        if self.type is not None:
            desc += f" with type {self.type}"

        return desc

    def validate(self, value: Any) -> None:
        """
        Check that a given value is appropriate for this Field

        Parameters
        ----------
        value
           the value to test

        Raises
        ------
        FieldValidationError:
            if the value is not valid
        """
        if self.allow_none and value is None:
            return

        errorstr = f"the value '{value}' ({type(value)}) is invalid: "

        if self.type is not None and not isinstance(value, self.type):
            raise FieldValidationError(
                f"{errorstr} Should be an instance of {self.type}"
            )

        if isinstance(value, Container):
            # recursively check sub-containers
            value.validate()
            return

        if isinstance(value, Map):
            for key, map_value in value.items():
                if isinstance(map_value, Container):
                    try:
                        map_value.validate()
                    except FieldValidationError as err:
                        raise FieldValidationError(f"[{key}]: {err} ")
            return

        if self.unit is not None:
            if not isinstance(value, Quantity):
                raise FieldValidationError(
                    f"{errorstr} Should have units of {self.unit}"
                ) from None
            try:
                value.to(self.unit)
            except UnitConversionError as err:
                raise FieldValidationError(f"{errorstr}: {err}")

            # strip off the units now, so we can test the rest without units
            value = value.value

        if self.ndim is not None:
            # should be a numpy array
            if not isinstance(value, np.ndarray):
                raise FieldValidationError(f"{errorstr} Should be an ndarray")
            if value.ndim != self.ndim:
                raise FieldValidationError(
                    f"{errorstr} Should have dimensionality {self.ndim}"
                )
            if self.dtype is not None and value.dtype != self.dtype:
                raise FieldValidationError(
                    f"{errorstr} Has dtype "
                    f"{value.dtype}, should have dtype"
                    f" {self.dtype}"
                )
        else:
            # not a numpy array
            if self.dtype is not None:
                if not isinstance(value, self.dtype.type):
                    raise FieldValidationError(
                        f"{errorstr} Should have numpy dtype {self.dtype}"
                    )


class DeprecatedField(Field):
    """used to mark which fields may be removed in next version

    Parameters
    ----------
    default
        Default value assigned to the deprecated field.
    description
        Description of the field.
    unit
        Unit used when writing the field.
    ucd
        Virtual Observatory unified content descriptor.
    reason
        Explanation or replacement to include in the deprecation warning.
    """

    def __init__(
        self,
        default: object,
        description: str = "",
        unit: str | UnitBase | None = None,
        ucd: str | None = None,
        reason: str = "",
    ) -> None:
        super().__init__(default=default, description=description, unit=unit, ucd=ucd)
        warnings.warn(f"Field {self} is deprecated. {reason}", DeprecationWarning)
        self.reason = reason


_doc_template = """{doc}

Attributes
----------
{fields}
meta : dict
    dict of attached metadata
prefix : str
    Prefix attached to column names when saved to a table or file
"""


def _build_docstring(doc, fields):
    fields = [f"{k} : {f!r}\n    {f.description}" for k, f in fields.items()]
    return _doc_template.format(doc=dedent(doc), fields="\n".join(fields))


class ContainerMeta(type):
    """
    The MetaClass for `Container`

    It reserves __slots__ for every class variable,
    that is of instance `Field` and sets all other class variables
    as read-only for the instances.

    This makes sure, that the metadata is immutable,
    and no new fields can be added to a container by accident.
    """

    def __new__(cls, name, bases, dct):
        field_names = [k for k, v in dct.items() if isinstance(v, Field)]
        dct["__slots__"] = tuple(field_names + ["meta", "prefix"])
        dct["fields"] = {}

        # inherit fields from baseclasses
        for b in bases:
            if issubclass(b, Container):
                for k, v in b.fields.items():
                    dct["fields"][k] = v

        for k in field_names:
            dct["fields"][k] = dct.pop(k)

        for field_name, field in dct["fields"].items():
            field.name = field_name

        dct["__doc__"] = _build_docstring(dct.get("__doc__", ""), dct["fields"])

        new_cls = type.__new__(cls, name, bases, dct)

        # if prefix was not set as a class variable, build a default one
        if "default_prefix" not in dct:
            new_cls.default_prefix = name.lower().replace("container", "")

        return new_cls


class Container(metaclass=ContainerMeta):
    """Generic class that can hold and accumulate data to be passed between Components.

    The purpose of this class is to provide a flexible data structure
    that works a bit like a dict or blank Python class, but prevents
    the user from accessing members that have not been defined a
    priori (more like a C struct), and also keeps metadata information
    such as a description, defaults, and units for each item in the
    container.

    Containers can transform the data into a `dict` using the
    ``as_dict`` method.  This allows them to be written to an
    output table for example, where each Field defines a column. The
    `dict` conversion can be made recursively and even flattened so
    that a nested set of `Containers <Container>`_ can be translated into a set of
    columns in a flat table without naming conflicts (the name of the
    parent Field is prepended).

    Only members of instance `Field` will be used as output.
    For hierarchical data structures, Field can use `Container`
    subclasses or a `Map` as the default value.

    >>> import astropy.units as u
    >>> class MyContainer(Container):
    ...     x = Field(100, "The X value")
    ...     energy = Field(-1, "Energy measurement", unit=u.TeV)
    ...
    >>> cont = MyContainer()
    >>> print(cont.x)
    100
    >>> # metadata will become header keywords in an output file:
    >>> cont.meta["KEY"] = "value"

    `Fields <Field>`_ inside `Containers <Container>`_ can contain instances of other
    containers, to allow for a hierarchy of containers, and can also
    contain a `Map` for the case where one wants e.g. a set of
    sub-classes indexed by a value like the ``telescope_id``. Examples
    of this can be found in `ctapipe.containers`

    `Container` works by shadowing all class variables (which must be
    instances of `Field`) with instance variables of the same name that
    hold the actual data. If ``reset`` is called, all
    instance variables are reset to their default values as defined in
    the class.

    Finally, a Container can have associated metadata via its
    `meta` attribute, which is a `dict` of keywords to values.

    Parameters
    ----------
    prefix
        Prefix for flattened field names. With None, use the container's default prefix.
    **fields
        Initial values keyed by field name. Omitted fields are initialized from their
        defaults.
    """

    def __init__(self, prefix: str | None = None, **fields: Any) -> None:
        self.meta = {}
        # __slots__ cannot be provided with defaults
        # via class variables, so we use a `default_prefix` class variable
        # and an instance variable `prefix` in `__slots__`
        self.prefix = prefix if prefix is not None else self.default_prefix

        for k in set(self.fields).difference(fields):
            # deepcopy of None is surprisingly slow
            field = self.fields[k]
            if field.default_factory is not None:
                default = field.default_factory()
            else:
                default = field.default
            setattr(self, k, default)

        for k, v in fields.items():
            setattr(self, k, v)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def items(self, add_prefix: bool = False) -> Iterator[tuple[str, Any]]:
        """Generator over (key, value) pairs for the items

        Parameters
        ----------
        add_prefix
            Include the container's prefix in each emitted field name.
        """
        if not add_prefix or self.prefix == "":
            return ((k, getattr(self, k)) for k in self.fields.keys())

        return ((self.prefix + "_" + k, getattr(self, k)) for k in self.fields.keys())

    def keys(self) -> KeysView[str]:
        """Get the keys of the container"""
        return self.fields.keys()

    def values(self) -> Iterator[Any]:
        """Get the values of the container"""
        return (getattr(self, k) for k in self.fields.keys())

    def as_dict(
        self,
        recursive: bool = False,
        flatten: bool = False,
        add_prefix: bool = False,
        add_key: bool = False,
    ) -> dict[str, Any]:
        """
        Convert the `Container` into a dictionary

        Parameters
        ----------
        recursive
            sub-Containers should also be converted to dicts
        flatten
            return a flat dictionary, with any sub-field keys generated
            by appending the sub-Container name.
        add_prefix
            include the container's prefix in the name of each item
        add_key
            include map key
        """
        if not recursive:
            return dict(self.items(add_prefix=add_prefix))

        kwargs = dict(
            recursive=recursive,
            add_prefix=add_prefix,
            flatten=flatten,
            add_key=add_key,
        )

        d = dict()
        for key, val in self.items(add_prefix=add_prefix):
            if isinstance(val, Container | Map):
                if flatten:
                    d.update(val.as_dict(**kwargs))
                else:
                    d[key] = val.as_dict(**kwargs)
            else:
                d[key] = val
        return d

    def reset(self) -> None:
        """
        Reset all fields to their defaults, creating fresh values from factories.
        """
        for name, field in self.fields.items():
            if field.default_factory is not None:
                setattr(self, name, field.default_factory())
            else:
                setattr(self, name, field.default)

    def update(self, **values: Any) -> None:
        """
        Update several container fields at once.

        Pass fields as keyword arguments, for example ``update(x=3, y=4)`` or
        ``update(**dict_of_values)``.

        Parameters
        ----------
        **values
            New values keyed by field name.
        """
        for key in values:
            self[key] = values[key]

    def __str__(self):
        return pformat(self.as_dict(recursive=True))

    def __repr__(self):
        text = ["{}.{}:".format(type(self).__module__, type(self).__name__)]
        for name, item in self.fields.items():
            extra = ""
            if isinstance(getattr(self, name), Container):
                extra = ".*"
            if isinstance(getattr(self, name), Map):
                extra = "[*]"
            desc = "{:>30s}: {}".format(name + extra, str(item))
            lines = wrap(desc, 80, subsequent_indent=" " * 32)
            text.extend(lines)
        return "\n".join(text)

    def validate(self) -> None:
        """
        Validate the container fields against their metadata.

        Validation can be slow. Typically, validate the first event rather than every
        event.

        Raises
        ------
        FieldValidationError
            If a field value does not satisfy its metadata constraints.
        """
        for name, field in self.fields.items():
            try:
                field.validate(self[name])
            except FieldValidationError as err:
                raise FieldValidationError(
                    f"{self.__class__.__name__} Field '{name}': {err}"
                )


class Map[K, V](defaultdict[K, V]):
    """Store related subcontainers in a dictionary.

    A container can use this mapping to group identical subcontainers by telescope ID or
    algorithm name.
    """

    def as_dict(
        self,
        recursive: bool = False,
        flatten: bool = False,
        add_prefix: bool = False,
        add_key: bool = False,
    ) -> dict[Any, Any]:
        """
        Convert the map and optionally its nested values to a dict.

        Parameters
        ----------
        recursive
            Convert nested containers and maps to dictionaries.
        flatten
            With recursive conversion, merge the entries from nested values into
            the output dictionary. Later entries overwrite duplicate keys.
        add_prefix
            Include container prefixes when converting nested containers.
        add_key
            When flattening, prefix each promoted key with its outer map key.

        Returns
        -------
        dict
            Dictionary of the map's entries.
        """
        if not recursive:
            return dict(self.items())
        else:
            d = dict()
            for key, val in self.items():
                if isinstance(val, Container) or isinstance(val, Map):
                    if flatten:
                        d.update(
                            {
                                f"{key}_{k}" if add_key else k: v
                                for k, v in val.as_dict(
                                    recursive, add_prefix=add_prefix
                                ).items()
                            }
                        )
                    else:
                        d[key] = val.as_dict(
                            recursive=recursive, flatten=flatten, add_prefix=add_prefix
                        )
                    continue
                d[key] = val
            return d

    def reset(self, recursive: bool = True) -> None:
        """Forward a reset request to each container value.

        Parameters
        ----------
        recursive
            Value forwarded as ``recursive`` to each contained container's reset method.

        Raises
        ------
        TypeError
            If a member's reset method does not accept ``recursive``, as with
            the default `Container.reset` implementation.
        """
        for val in self.values():
            if isinstance(val, Container):
                val.reset(recursive=recursive)

    def __repr__(self):
        if isclass(self.default_factory):
            default = _fqdn(self.default_factory)
        else:
            default = repr(self.default_factory)

        key_type = "Any"
        if self.keys():
            key_type = type(next(iter(self.keys())))
            key_type = key_type.__name__ if isclass(key_type) else repr(key_type)

        return f"{self.__class__.__name__}[{key_type}, {default}](keys={list(self.keys())})"
