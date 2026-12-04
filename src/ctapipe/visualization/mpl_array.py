"""Plot telescope positions and event information on a Matplotlib array display.

Color telescopes by measured or reconstructed values and overlay vectors
or lines derived from Hillas parameters to inspect shower geometry.
"""

from collections.abc import Mapping, Sequence
from itertools import cycle
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle, BaseCoordinateFrame, SkyCoord
from numpy.typing import ArrayLike

from ctapipe.containers import HillasParametersContainer

from ..coordinates import GroundFrame
from ..exceptions import OptionalDependencyMissing
from .mpl_camera import polar_to_cart

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.typing import ColorType

    from ctapipe.instrument.subarray import SubarrayDescription


class ArrayDisplay:
    """
    Display a top-down view of a telescope array.

    This can be used in two ways: by default, you get a display of all
    telescopes in the subarray, colored by telescope type, however you can
    also color the telescopes by a value (like trigger pattern, or some other
    scalar per-telescope parameter). To set the color value, simply set the
    ``values`` attribute, and the fill color will be updated with the value. You
    might want to set the border color to zero to avoid confusion between the
    telescope type color and the value color (
    ``array_disp.telescopes.set_linewidth(0)``)

    To display a vector field over the telescope positions, e.g. for
    reconstruction, call `set_vector_uv()` to set cartesian vectors,
    or `set_vector_rho_phi()` to set polar coordinate vectors.
    These both take an array of length N_tels, or a single value.


    Parameters
    ----------
    subarray
        the array layout to display
    axes
        matplotlib axes to plot on, or None to use current one
    autoupdate
        redraw when the input changes
    tel_scale
        scaling between telescope mirror radius in m to displayed size
    alpha
        Opacity of telescope markers and their legend entries, between 0 and 1.
    title
        title of array plot
    radius
        set telescope radius to value, list/array of values. If None, radius
        is taken from the telescope's mirror size.
    frame
        Ground coordinate frame to transform telescope positions into before
        plotting their Cartesian x and y coordinates. Defaults to
        `~ctapipe.coordinates.GroundFrame`.
    """

    def __init__(
        self,
        subarray: "SubarrayDescription",
        axes: "Axes | None" = None,
        autoupdate: bool = True,
        tel_scale: float = 2.0,
        alpha: float = 0.7,
        title: str | None = None,
        radius: float | list[float] | None = None,
        frame: BaseCoordinateFrame = GroundFrame(),
    ) -> None:
        try:
            import matplotlib.pyplot as plt
            from matplotlib.collections import PatchCollection
            from matplotlib.lines import Line2D
            from matplotlib.patches import Circle
        except ModuleNotFoundError:
            raise OptionalDependencyMissing("matplotlib") from None

        self.frame = frame
        self.subarray = subarray
        self.axes = axes or plt.gca()

        # get the telescope positions. If a new frame is set, this will
        # transform to the new frame.
        self.tel_coords = subarray.tel_coords.transform_to(frame).cartesian
        self.unit = self.tel_coords.x.unit
        self.frame = frame

        # set up colors per telescope type
        tel_types = [str(tel) for tel in subarray.tels.values()]
        if radius is None:
            # set radius to the mirror radius (so big tels appear big)
            radius = [
                np.sqrt(tel.optics.mirror_area.to("m2").value) * tel_scale
                for tel in subarray.tel.values()
            ]

            self.radii = radius
        else:
            self.radii = np.ones(len(tel_types)) * radius

        if title is None:
            title = subarray.name

        # get default matplotlib color cycle (depends on the current style)
        color_cycle = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])

        # map a color to each telescope type:
        tel_type_to_color = {}
        for tel_type in list(set(tel_types)):
            tel_type_to_color[tel_type] = next(color_cycle)

        tel_color = [tel_type_to_color[ttype] for ttype in tel_types]

        patches = []
        for x, y, r, c in zip(
            list(self.tel_coords.x.to_value("m")),
            list(self.tel_coords.y.to_value("m")),
            list(radius),
            tel_color,
        ):
            patches.append(Circle(xy=(x, y), radius=r, fill=True, color=c, alpha=alpha))

        # build the legend:
        legend_elements = []
        for ttype in list(set(tel_types)):
            color = tel_type_to_color[ttype]
            legend_elements.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color=color,
                    label=ttype,
                    markersize=10,
                    alpha=alpha,
                    linewidth=0,
                )
            )
        self.axes.legend(handles=legend_elements)

        self.add_radial_grid()

        # create the plot
        self.tel_colors = tel_color
        self.autoupdate = autoupdate
        self.telescopes = PatchCollection(patches, match_original=True)
        self.telescopes.set_linewidth(2.0)

        self.axes.add_collection(self.telescopes)
        self.axes.set_aspect(1.0)
        self.axes.set_title(title)
        xunit = self.tel_coords.x.unit.to_string("latex")
        yunit = self.tel_coords.y.unit.to_string("latex")
        xname, yname, _ = frame.get_representation_component_names().keys()
        self.axes.set_xlabel(f"{xname} [{xunit}] $\\rightarrow$")
        self.axes.set_ylabel(f"{yname} [{yunit}] $\\rightarrow$")
        self._labels = []
        self._quiver = None
        self.axes.autoscale_view()

    @property
    def values(self) -> np.ndarray:
        """An array containing a value per telescope"""
        return self.telescopes.get_array()

    @values.setter
    def values(self, values: ArrayLike) -> None:
        """Set the telescope colors to display

        Parameters
        ----------
        values
            Values in the telescope order of the displayed subarray.
        """
        self.telescopes.set_array(np.ma.masked_invalid(values))
        self._update()

    def add_radial_grid(self, spacing: u.Quantity = 100 * u.m) -> None:
        """Add dotted radial distance markers to the array display.

        The number of rings is estimated from the specified spacing and the array
        footprint.

        Parameters
        ----------
        spacing
            spacing between rings

        """
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Circle

        n_circles = np.round(
            (np.sqrt(self.subarray.footprint / np.pi) / spacing).to_value(""),
            0,
        )
        circle_radii = np.arange(1, n_circles + 2, 1) * spacing.to_value(self.unit)
        circle_patches = PatchCollection(
            [
                Circle(
                    xy=(0, 0),
                    radius=r,
                    fill=False,
                    fc="none",
                    linestyle="dotted",
                    color="gray",
                    alpha=0.1,
                    lw=1,
                )
                for r in circle_radii
            ],
            color="#eeeeee",
            ls="dotted",
            fc="none",
            lw=3,
        )

        self.axes.add_collection(circle_patches)

    def set_vector_uv(
        self,
        uu: np.ndarray,
        vv: np.ndarray,
        c: "ColorType | Sequence[ColorType] | None" = None,
        **kwargs: Any,
    ) -> None:
        """Sets the vector field U,V and color for all telescopes

        Parameters
        ----------
        uu
            x-component of direction vector
            Provide one value per telescope.
        vv
            y-component of direction vector
            Provide one value per telescope.
        c
            vector color for each telescope (or one for all)
        **kwargs
            extra args passed to plt.quiver(), ignored on subsequent updates
        """
        coords = self.tel_coords
        uu = u.Quantity(uu).to_value("m")
        vv = u.Quantity(vv).to_value("m")
        N = len(coords.x)

        # matplotlib since 3.2 does not allow scalars anymore
        # if quiver was already created with a certain number of arrows
        if np.isscalar(uu):
            uu = np.full(N, uu)
        if np.isscalar(vv):
            vv = np.full(N, vv)

        # passing in None for C does not work, we need to provide
        # a variadic number of arguments
        args = [coords.x.to_value("m"), coords.y.to_value("m"), uu, vv]

        if c is None:
            # use colors by telescope type if the user did not provide any
            kwargs["color"] = kwargs.get("color", self.tel_colors)
        else:
            # same as above, enable use of scalar to set all values at once
            if np.isscalar(c):
                c = np.full(N, c)
            args.append(c)

        if self._quiver is None:
            self._quiver = self.axes.quiver(
                *args, scale_units="xy", angles="xy", scale=1, **kwargs
            )
        else:
            self._quiver.set_UVC(uu, vv, c)

    def set_vector_rho_phi(
        self,
        rho: float | ArrayLike,
        phi: Angle | ArrayLike,
        c: "ColorType | Sequence[ColorType] | None" = None,
        **kwargs: Any,
    ) -> None:
        """Sets the vector field using R, Phi for each telescope

        Parameters
        ----------
        rho
            vector magnitude for each telescope
        phi
            vector angle for each telescope
        c
            vector color for each telescope (or one for all)
        **kwargs
            Options forwarded to `matplotlib.axes.Axes.quiver` when creating the
            vector field. Subsequent calls update the existing vectors and colors.
        """
        phi = Angle(phi).rad
        uu, vv = polar_to_cart(rho, phi)
        self.set_vector_uv(uu, vv, c=c, **kwargs)

    def set_vector_hillas(
        self,
        hillas_dict: dict[int, HillasParametersContainer],
        core_dict: Mapping[int, u.Quantity],
        length: float,
        time_gradient: dict[int, float],
        angle_offset: u.Quantity,
    ) -> None:
        """
        Function to set the vector angle and length from a set of Hillas parameters.

        In order to proper use the arrow on the ground, also a dictionary with the time
        gradients for the different telescopes is needed. If the gradient is 0 the arrow
        is not plotted on the ground, whereas if the value of the gradient is negative,
        the arrow is rotated by 180 degrees (Angle(angle_offset) not added).

        This plotting behaviour has been tested with the timing_parameters function
        in ctapipe/image.

        Parameters
        ----------
        hillas_dict
            mapping of tel_id to Hillas parameters
        core_dict
            Mapping from telescope ID to the angle on the ground.
        length
            length of the arrow (in meters)
        time_gradient
            dictionary for value of the time gradient for each telescope
        angle_offset
            This should be the ``event.monitoring.pointing.azimuth`` parameter
        """
        # rot_angle_ellipse is psi parameter in HillasParametersContainer
        rho = np.zeros(self.subarray.n_tels) * u.m
        rot_angle_ellipse = np.zeros(self.subarray.n_tels) * u.deg

        for tel_id, params in hillas_dict.items():
            idx = self.subarray.tel_indices[tel_id]
            rho[idx] = u.Quantity(length, u.m)

            psi = core_dict[tel_id]

            if time_gradient[tel_id] > 0.01:
                angle_offset = Angle(angle_offset)
                rot_angle_ellipse[idx] = psi + angle_offset + 180 * u.deg
            elif time_gradient[tel_id] < -0.01:
                rot_angle_ellipse[idx] = psi + angle_offset
            else:
                rho[idx] = 0 * u.m

        self.set_vector_rho_phi(rho=rho, phi=rot_angle_ellipse)

    def set_line_hillas(
        self,
        hillas_dict: dict[int, HillasParametersContainer],
        core_dict: dict[int, u.Quantity],
        range: float,
        **kwargs: Any,
    ) -> None:
        """
        Plot the telescope-wise direction of the shower as a segment.

        Each segment will be centered with a point on the telescope position
        and will be 2*range long.

        Parameters
        ----------
        hillas_dict
            mapping of tel_id to Hillas parameters
        core_dict
            Ground-plane direction angle for each telescope ID.
        range
            half of the length of the segments to be plotted (in meters)
        **kwargs
            Line style options forwarded to `matplotlib.axes.Axes.plot`.
            The display supplies the line color according to telescope type.
        """
        # transform to GroundFrame
        positions_in_frame = SkyCoord(self.tel_coords, frame=self.frame)
        coords = positions_in_frame.transform_to(GroundFrame())
        c = self.tel_colors

        r = np.array([-range, range])

        for tel_id, params in hillas_dict.items():
            idx = self.subarray.tel_indices[tel_id]
            x_0 = coords[idx].x.to_value(u.m)
            y_0 = coords[idx].y.to_value(u.m)

            psi = core_dict[tel_id]

            x = x_0 + np.cos(psi).value * r
            y = y_0 + np.sin(psi).value * r

            # transform back to desired frame
            line = (
                SkyCoord(x, y, z=0, unit="m", frame=GroundFrame())
                .transform_to(self.frame)
                .cartesian
            )

            self.axes.plot(line.x, line.y, color=c[idx], **kwargs)
            self.axes.scatter(
                positions_in_frame[idx].cartesian.x.to_value(u.m),
                positions_in_frame[idx].cartesian.y.to_value(u.m),
                color=c[idx],
            )

    def add_labels(self) -> None:
        """Label each plotted telescope with its ID."""
        px = self.tel_coords.x.to_value("m")
        py = self.tel_coords.y.to_value("m")
        for tel, x, y, r in zip(self.subarray.tels, px, py, self.radii):
            name = str(tel)
            lab = self.axes.text(
                x,
                y - r * 1.8,
                name,
                fontsize=8,
                clip_on=True,
                horizontalalignment="center",
                verticalalignment="top",
            )
            self._labels.append(lab)

    def remove_labels(self) -> None:
        """Remove the telescope labels from the array display."""
        for lab in self._labels:
            lab.remove()
        self._labels = []

    def _update(self):
        """Signal a redraw if necessary"""
        import matplotlib.pyplot as plt

        if self.autoupdate:
            plt.draw()

    def background_contour(
        self, x: np.ndarray, y: np.ndarray, background: np.ndarray, **kwargs: Any
    ) -> None:
        """
        Draw image contours in background of the display, useful when likelihood fitting

        Parameters
        ----------
        x
            array of image X coordinates
        y
            array of image Y coordinates
        background
            Array of image to use in background
        **kwargs
            Keyword arguments forwarded to `matplotlib.axes.Axes.contour`.
        """
        # use zorder to ensure the contours appear under the telescopes.
        self.axes.contour(x, y, background, zorder=0, **kwargs)
