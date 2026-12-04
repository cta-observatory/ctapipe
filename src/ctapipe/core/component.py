"""Class to handle configuration for algorithms"""

import html
import warnings
import weakref
from abc import ABCMeta
from inspect import cleandoc, isabstract
from logging import getLogger
from typing import TYPE_CHECKING, Any, Self

from docutils.core import publish_parts
from docutils.writers.html5_polyglot import Writer as HTML5Writer
from traitlets import TraitError
from traitlets.config import Config, Configurable

from .plugins import detect_and_import_plugins

if TYPE_CHECKING:
    from ctapipe.core.tool import Tool

__all__ = ["non_abstract_children", "Component"]


def find_config_in_hierarchy(parent, class_name, trait_name):
    """
    Look up a configuration value in the component hierarchy.

    The search walks up to the parent and back down to the child. The parent's
    configuration covers the full hierarchy.

    Parameters
    ----------
    parent : ctapipe.core.Component or ctapipe.core.Tool
        Parent at which to start following the component chain for the configuration
        lookup.
    class_name : str
        Name of the child component class whose section contains the setting.
    trait_name : str
        Trait name to look up in that section.
    """
    config = parent.config

    # find the path from the config root to the desired object
    hierarchy = [class_name]
    while parent is not None:
        hierarchy.append(parent.__class__.__name__)
        parent = parent.parent

    hierarchy = list(reversed(hierarchy))

    # go down to the config value searched

    # root key is optional
    root = hierarchy.pop(0)
    if root in config:
        subconfig = config[root]
    else:
        subconfig = config

    for name in hierarchy:
        subconfig = subconfig[name]

    return subconfig[trait_name]


def non_abstract_children(base: type) -> list[type]:
    """
    Return all non-abstract subclasses of a base class recursively.

    Parameters
    ----------
    base
        High level class object that is inherited by the
        desired subclasses

    Returns
    -------
    non_abstract : dict
        dict of all non-abstract subclasses
    """
    non_abstract = []

    for subcls in base.__subclasses__():
        if not isabstract(subcls):
            non_abstract.append(subcls)

        # recurse
        non_abstract.extend(non_abstract_children(subcls))

    return non_abstract


class AbstractConfigurableMeta(type(Configurable), ABCMeta):
    """
    Allow configurable components to be abstract.

    See https://stackoverflow.com/a/7314847/3838691 for the metaclass approach.
    """

    pass


class Component(Configurable, metaclass=AbstractConfigurableMeta):
    """Base class of all Components.

    Components are classes that are configurable via traitlets
    and setup a logger in the ctapipe logging hierarchy.

    ``traitlets`` can validate values and provide defaults and
    descriptions. These will be automatically translated into
    configuration parameters (command-line, config file, etc). Note
    that any parameter that should be externally configurable must
    have its ``config`` attribute set to ``True``, e.g. defined like
    ``myparam = Int(0, help='the parameter').tag(config=True)``.

    All components also contain a ``Logger`` instance in their ``log``
    attribute, that you must use to output info, debugging data,
    warnings, etc (do not use ``print()`` statements, instead use
    ``self.log.info()``, ``self.log.warning()``, ``self.log.debug()``, etc).

    Components are generally used within `ctapipe.core.Tool`
    subclasses, which provide configuration handling and command-line
    tool generation.

    For example:

    .. code:: python

        from ctapipe.core import Component
        from traitlets import (Int, Float)

        class MyComponent(Component):
            \"\"\" Does something \"\"\"
            some_option = Int(default_value=6,
                                  help='a value to set').tag(config=True)


        comp = MyComponent()
        comp.some_option = 6      # ok
        comp.some_option = 'test' # will fail validation

    Parameters
    ----------
    config
        Configuration from a file, command-line arguments, or another caller.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    **kwargs
        Trait values that override the configuration.
    """

    def __init__(
        self,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize component configuration and logging.

        Parameters
        ----------
        config
            Configuration from a file, command-line arguments, or other caller.
        parent
            When a component or tool creates a child component, pass
            ``parent=self`` so the child inherits its configuration and uses
            a child of its logger. Leave ``config`` unset in this case.
        **kwargs
            Trait values that override the configuration.

        Raises
        ------
        ValueError
            If both ``config`` and ``parent`` are provided.
        TraitError
            If a supplied trait value is invalid or an unknown trait is supplied.
        """
        if parent is not None and config is not None:
            raise ValueError(
                "Only one of `config` or `parent` allowed"
                " If you create a Component as part of another, give `parent=self`"
                " and not `config`"
            )

        # set up logging (for some reason the logger registered by LoggingConfig
        # doesn't use a child logger of the parent by default)
        if parent is not None:
            self.log = parent.log.getChild(self.__class__.__name__)
        else:
            self.log = getLogger(
                self.__class__.__module__ + "." + self.__class__.__name__
            )

        # Transform warning about wrong traitlets in the config to an error
        # Only works for Components, unfortunately not for Tools, since
        # Tools use `log.warning` instead of `warnings.warn`
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*Config option.*not recognized")
            try:
                if parent is not None:
                    parent = weakref.proxy(parent)
                super().__init__(parent=parent, config=config, **kwargs)
            except UserWarning as e:
                raise TraitError(e) from None

        for key in kwargs:
            if not self.has_trait(key):
                raise TraitError(f"Traitlet does not exist: {key}")

    @classmethod
    def from_name(
        cls,
        name: str,
        config: Config | None = None,
        parent: "Component | Tool | None" = None,
        **kwargs: Any,
    ) -> Self:
        """
        Obtain an instance of a subclass via its name

        Parameters
        ----------
        name
            Name of the subclass to obtain
        config
            Configuration specified by config file or cmdline arguments.
            Used to set traitlet values.
            This argument is typically only specified when using this method
            from within a Tool.
        parent
            Tool executable that is calling this component.
            Passes the correct logger and configuration to the component.
            This argument is typically only specified when using this method
            from within a Tool (config need not be passed if parent is used).
        **kwargs
            Additional keyword arguments forwarded to the subclass constructor.

        Returns
        -------
        instance
            Instance of subclass to this class
        """
        requested_subclass = cls.non_abstract_subclasses()[name]
        return requested_subclass(config=config, parent=parent, **kwargs)

    @classmethod
    def non_abstract_subclasses(cls) -> dict[str, type]:
        """
        Get a dict of all non-abstract subclasses of this class.

        This method is using the entry-point plugin system
        to also check for registered plugin implementations.

        Returns
        -------
        subclasses : dict[str, type]
            A dict mapping the name to the class of all found,
            non-abstract  subclasses of this class.
        """
        if hasattr(cls, "plugin_entry_point"):
            detect_and_import_plugins(cls.plugin_entry_point)

        subclasses = {base.__name__: base for base in non_abstract_children(cls)}
        return subclasses

    def get_current_config(self) -> dict[str, Any]:
        """Return the current configurable trait values as a nested dictionary.

        The result includes default values and the configuration of nested tools and
        components.
        """
        from .tool import Tool  # to avoid circular import

        name = self.__class__.__name__
        config = {name: {k: v.get(self) for k, v in self.traits(config=True).items()}}

        for val in self.__dict__.values():
            if isinstance(val, (Component, Tool)):
                config[name].update(val.get_current_config())
            if (
                isinstance(val, (list, tuple))
                and val
                and isinstance(val[0], (Component, Tool))
            ):
                for element in val:
                    if isinstance(element, (Component, Tool)):
                        config[name].update(element.get_current_config())

        return config

    def _repr_html_(self):
        """Nice HTML rep, with blue for non-default values"""
        traits = self.traits()
        name = self.__class__.__name__

        if not self.__class__.__doc__:
            docstring = "Undocumented"
        else:
            clean_doc = cleandoc(self.__class__.__doc__)
            writer = HTML5Writer()
            docstring = publish_parts(clean_doc, writer=writer)["html_body"]
        lines = [
            '<div style="border:1px solid black; max-width: 700px; padding:2em; word-wrap:break-word;">',
            f"<h3>{name}</h3>",
            docstring,
            "<table>",
            "    <colgroup>",
            "        <col span='1' style=' '>",
            "        <col span='1' style='width: 20em;'>",
            "        <col span='1' >",
            "    </colgroup>",
            "    <tbody>",
        ]
        for key, val in self.get_current_config()[name].items():
            htmlval = (
                html.escape(str(val)).replace("/", "/<wbr>").replace("_", "_<wbr>")
            )  # allow breaking at boundary

            # traits of the current component
            if key in traits:
                thehelp = html.escape(
                    f"{traits[key].help} (default: {traits[key].default_value})"
                )
                lines.append(f"<tr><th>{key}</th>")
                if val != traits[key].default_value:
                    lines.append(
                        f'<td style="text-align: left;"><span style="color:blue; max-width:30em;">{htmlval}</span></td>'
                    )
                else:
                    lines.append(f'<td style="text-align: left;">{htmlval}</td>')
                lines.append(
                    f'<td style="text-align: left;"><i>{thehelp}</i></td></tr>'
                )
        lines.append("    </tbody>")
        lines.append("</table>")

        for name, val in self.__dict__.items():
            if isinstance(val, Component):
                lines.append(f"<h4>{name}:</h4>")
                lines.append(val._repr_html_())

        lines.append("</div>")
        return "\n".join(lines)

    def __getstate__(self):
        """Make Components pickle-able by removing non-pickleable members"""
        state = self.__dict__.copy()
        state["_trait_values"]["parent"] = None
        state["_trait_notifiers"] = {}
        return state
