# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Utilities for reading or working with Camera geometry files
"""

import logging
import warnings
from collections.abc import Callable
from copy import deepcopy
from enum import Enum, unique
from os import PathLike
from typing import Any, Self

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle, BaseCoordinateFrame, SkyCoord
from astropy.table import Table
from astropy.utils import lazyproperty
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_array, lil_array
from scipy.spatial import KDTree

from ctapipe.coordinates import CameraFrame, get_representation_component_names
from ctapipe.utils import get_table_dataset
from ctapipe.utils.linalg import rotation_matrix_2d

from ..warnings import warn_from_name
from .image_conversion import (
    get_orthogonal_grid_edges,
    get_orthogonal_grid_indices,
    unskew_hex_pixel_grid,
)

__all__ = ["CameraGeometry", "UnknownPixelShapeWarning", "PixelShape"]

logger = logging.getLogger(__name__)


def _distance(x1, y1, x2, y2):
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


@unique
class PixelGridType(Enum):
    """Grid type for pixel coordinate grids."""

    #: Regular square grid with minimal gaps
    REGULAR_SQUARE = "square"
    #: Regular hexagonal grid
    REGULAR_HEX = "hex"
    #: Everything else
    IRREGULAR = "irregular"


@unique
class PixelShape(Enum):
    """Supported Pixel Shapes Enum"""

    CIRCLE = "circle"
    SQUARE = "square"
    HEXAGON = "hexagon"

    @classmethod
    def from_string(cls, name: str) -> Self:
        """
        Convert a string representation to the enum value

        This function supports abbreviations and for backwards compatibility
        "rect" as alias for "square".

        Parameters
        ----------
        name
            Pixel shape name, case-insensitive. Hexagonal and circular prefixes and the
            legacy rectangular alias are accepted.
        """
        name = name.lower()

        if name.startswith("hex"):
            return cls.HEXAGON

        if name.startswith("rect") or name == "square":
            return cls.SQUARE

        if name.startswith("circ"):
            return cls.CIRCLE

        raise TypeError(f"Unknown pixel shape {name}")


#: mapper from simtel pixel shape integers to our shape and rotation angle
SIMTEL_PIXEL_SHAPES = {
    0: (PixelShape.CIRCLE, Angle(0, u.deg)),
    1: (PixelShape.HEXAGON, Angle(0, u.deg)),
    2: (PixelShape.SQUARE, Angle(0, u.deg)),
    3: (PixelShape.HEXAGON, Angle(30, u.deg)),
}


class CameraGeometry:
    """Store the camera geometry used by imaging algorithms.

    The geometry includes pixel positions, areas, shapes, and adjacency information. Use
    `neighbor_matrix` for efficient access to pixel neighbors, as in
    `ctapipe.image.tailcuts_clean`.

    The class is intended to be generic, and work with any Cherenkov
    Camera geometry, including those that have square vs hexagonal
    pixels, gaps between pixels, etc.

    Parameters
    ----------
    name
         Camera name (e.g. "NectarCam", "LSTCam", ...)
    pix_id
        pixels id numbers
    pix_coord
        Position of each pixel, in the frame the geometry is defined in (after
        applying cam_rotation), e.g. `~ctapipe.coordinates.CameraFrame`. Besides
        the attributes of its own frame, the SkyCoord also keeps any other frame
        attributes (e.g. ``focal_length`` for a geometry in
        `~ctapipe.coordinates.TelescopeFrame`), which are needed to transform to
        other frames.
    pix_area
        surface area of each pixel
    pix_type
        Pixel shape enum or name, such as ``"hexagon"``, ``"square"``, or
        ``"circle"``. The string ``"rectangular"`` is accepted as an alias for
        square.
    grid_type
        The grid type of the pixel grid. By default, square pixels
        are assumed to be on a regular square grid and circular and hexagonal
        pixels are assumed to be on a regular hex grid.
    pix_rotation
        rotation of the pixels, global value for all pixels
        Use units of angle.
    cam_rotation
        rotation of the camera. All coordinates will be interpreted
        to be rotated by this angle with respect to the definition of the
        frame the pixel coordinates are defined in.
    neighbors
        adjacency list for each pixel
        If not given, will be build from the pixel width and distances
        between pixels.
    apply_derotation
        If true, rotate the pixel coordinates, so that cam_rotation is 0.
    _validate
        Check the shapes of the pixel arrays and normalize the pixel shape,
        grid type, and rotation angles. Internal callers can set this to
        False when passing already validated geometry values.
    """

    CURRENT_TAB_VERSION = "2.1"
    SUPPORTED_TAB_VERSIONS = {"1.0", "1", "1.1", "2.0", "2.1"}

    def __init__(
        self,
        *,
        name: str,
        pix_id: NDArray[np.integer],
        pix_coord: SkyCoord,
        pix_area: u.Quantity,
        pix_type: PixelShape | str,
        grid_type: None | PixelGridType | str = None,
        pix_rotation: u.Quantity = 0 * u.deg,
        cam_rotation: u.Quantity = 0 * u.deg,
        neighbors: list[list[int]] | csr_array | None = None,
        apply_derotation: bool = True,
        _validate: bool = True,
    ) -> None:
        if not isinstance(pix_coord, SkyCoord):
            raise TypeError(f"pix_coord must be a SkyCoord, got {type(pix_coord)}")

        self.name = name
        self.n_pixels = len(pix_id)
        self.pix_id = np.array(pix_id)
        self.pix_coord = pix_coord
        self.pix_area = pix_area
        self.pix_type = pix_type
        self.grid_type = grid_type
        self.pix_rotation = pix_rotation
        self.cam_rotation = cam_rotation
        self._neighbors = neighbors
        # (parent geometry, slice) if created by slicing, see __getitem__
        self._sliced_from = None

        if _validate:
            self._validate()

        if neighbors is not None:
            if isinstance(neighbors, list):
                lil = lil_array((self.n_pixels, self.n_pixels), dtype=bool)
                for pix_id, neighbors in enumerate(neighbors):
                    lil[pix_id, neighbors] = True
                self._neighbors = lil.tocsr()
            else:
                self._neighbors = csr_array(neighbors)

        if apply_derotation:
            self.rotate(self.cam_rotation)

            # cache border pixel mask per instance
        self._border_cache = {}

    @property
    def pix_coord(self) -> SkyCoord:
        """
        Pixel positions as a `~astropy.coordinates.SkyCoord`.

        Besides the attributes of ``frame``, this also keeps any other frame
        attributes (e.g. ``focal_length`` for a geometry in
        `~ctapipe.coordinates.TelescopeFrame`), which are used when
        transforming to other frames.
        """
        return self._pix_coord

    @pix_coord.setter
    def pix_coord(self, pix_coord: SkyCoord) -> None:
        self._pix_coord = pix_coord
        # reset the cached components and frame, which are derived from pix_coord
        for name in ("pix_x", "pix_y", "frame"):
            self.__dict__.pop(name, None)

    # pix_x and pix_y are cached, as they are accessed for every event and
    # accessing SkyCoord components is slow (~10 µs)
    @lazyproperty
    def pix_x(self) -> u.Quantity:
        """First component of the pixel positions in ``frame``, e.g. ``x`` or ``fov_lon``"""
        x_name, _ = get_representation_component_names(self.pix_coord)
        return getattr(self.pix_coord, x_name)

    @lazyproperty
    def pix_y(self) -> u.Quantity:
        """Second component of the pixel positions in ``frame``, e.g. ``y`` or ``fov_lat``"""
        _, y_name = get_representation_component_names(self.pix_coord)
        return getattr(self.pix_coord, y_name)

    @property
    def unit(self) -> u.Unit:
        """Unit of the pixel coordinates"""
        return self.pix_x.unit

    @lazyproperty
    def frame(self) -> BaseCoordinateFrame:
        """Frame of the pixel coordinates (without data)"""
        return self.pix_coord.frame.replicate_without_data()

    @frame.setter
    def frame(self, frame: BaseCoordinateFrame) -> None:
        """Assign a new frame to the existing pixel coordinates.

        The coordinate values are reused without transformation. Frame attributes
        from the previous ``pix_coord`` are discarded.

        Parameters
        ----------
        frame
            Frame instance, frame class, or registered frame name to assign.
        """
        self.pix_coord = SkyCoord(self.pix_x, self.pix_y, frame=frame)
        # returning the newly cached frame stops lazyproperty from caching the
        # input instead, which could e.g. be a frame class
        return self.frame

    def _validate(self):
        self.pix_id = np.array(self.pix_id)
        # done here, as accessing the unit is slow for a new pix_coord
        self.pix_area = self.pix_area.to(self.unit**2)

        if self.pix_id.ndim != 1:
            raise ValueError(
                f"Pixel coordinates must be 1 dimensional, got {self.pix_id.ndim}"
            )

        shape = (self.n_pixels,)

        if self.pix_coord.shape != shape:
            raise ValueError(
                f"pix_coord has wrong shape: {self.pix_coord.shape}, expected {shape}"
            )
        if self.pix_area.shape != shape:
            raise ValueError(
                f"pix_area has wrong shape: {self.pix_area.shape}, expected {shape}"
            )

        if isinstance(self.pix_type, str):
            self.pix_type = PixelShape.from_string(self.pix_type)
        elif not isinstance(self.pix_type, PixelShape):
            raise TypeError(
                f"pix_type must be a PixelShape or the name of a PixelShape, got {self.pix_type}"
            )

        # if grid_type is not given, deduce grid type from pix type assuming regular grids
        self.grid_type = self._get_grid_type(self.grid_type, self.pix_type)

        if not isinstance(self.pix_rotation, Angle):
            self.pix_rotation = Angle(self.pix_rotation)

        if not isinstance(self.cam_rotation, Angle):
            self.cam_rotation = Angle(self.cam_rotation)

    @staticmethod
    def _get_grid_type(grid_type: PixelGridType | str | None, pixel_shape: PixelShape):
        if isinstance(grid_type, PixelGridType):
            return grid_type

        if grid_type is None:
            # backwards compatibility: assume square grid for square pixels, hexgrid for anything else
            if pixel_shape is PixelShape.SQUARE:
                return PixelGridType.REGULAR_SQUARE

            return PixelGridType.REGULAR_HEX

        return PixelGridType(grid_type)

    def __eq__(self, other):
        if not isinstance(other, CameraGeometry):
            return NotImplemented

        if self.name != other.name:
            return False

        if self.n_pixels != other.n_pixels:
            return False

        if self.pix_type != other.pix_type:
            return False

        if not u.isclose(self.pix_rotation, other.pix_rotation):
            return False

        return all(
            [u.allclose(self.pix_x, other.pix_x), u.allclose(self.pix_y, other.pix_y)]
        )

    def guess_radius(self) -> u.Quantity:
        """
        Estimate the camera radius from its border pixels.

        Return the mean distance from the mean pixel position to the border pixels.
        """
        border = self.get_border_pixel_mask()
        cx = self.pix_x.mean()
        cy = self.pix_y.mean()

        return np.sqrt(
            (self.pix_x[border] - cx) ** 2 + (self.pix_y[border] - cy) ** 2
        ).mean()

    def transform_to(self, frame: BaseCoordinateFrame) -> "CameraGeometry":
        """Transform the geometry to another camera frame.

        The method returns a new geometry with transformed positions and rotations. If
        no source frame is set, it initializes the source geometry with
        `~ctapipe.coordinates.CameraFrame`.

        Note that ``geom.frame`` must contain all the necessary attributes needed
        to transform into the requested frame, i.e. if going from
        `~ctapipe.coordinates.CameraFrame` to `~ctapipe.coordinates.TelescopeFrame`,
        it should contain the correct data in the ``focal_length`` attribute.

        Parameters
        ----------
        frame
            The coordinate frame to transform to.

        Returns
        -------
        CameraGeometry:
            new instance in the requested Frame
        """
        # we have to derotate, transformations only provide sensible
        # results after derotation from the camera coordinate system with
        # custom angle into a not-rotate frame
        if self.cam_rotation.value != 0:
            cam = deepcopy(self)
            cam.rotate(self.cam_rotation)
        else:
            cam = self

        # transforming the SkyCoord (rather than its frame) carries over all
        # frame attributes, also those not used by the target frame
        trans = cam.pix_coord.transform_to(frame)

        # also transform the origin and unit vectors,
        # needed to account for translation, rotation / mirroring, scale
        width = cam.pixel_width[0].to_value(cam.pix_x.unit)
        points = SkyCoord(
            [0, width, 0], [0, 0, width], unit=cam.pix_x.unit, frame=cam.pix_coord
        )
        points_trans = points.transform_to(frame)

        x_name, y_name = get_representation_component_names(points)
        points_x = getattr(points, x_name)
        points_y = getattr(points, y_name)

        trans_x_name, trans_y_name = get_representation_component_names(trans)
        points_trans_x = getattr(points_trans, trans_x_name)
        points_trans_y = getattr(points_trans, trans_y_name)

        matrix = np.vstack([points_trans_x[1:].value, points_trans_y[1:].value])
        is_mirrored = np.linalg.det(matrix) < 0

        rot = np.arctan2(
            points_trans_y[1] - points_trans_y[0], points_trans_y[2] - points_trans_y[0]
        )

        if is_mirrored:
            cam_rotation = -cam.cam_rotation
            pix_rotation = rot - cam.pix_rotation
        else:
            cam_rotation = cam.cam_rotation
            pix_rotation = cam.pix_rotation - rot

        distance_before = _distance(
            points_x[1],
            points_y[1],
            points_x[2],
            points_y[2],
        )
        distance_after = _distance(
            points_trans_x[1],
            points_trans_y[1],
            points_trans_x[2],
            points_trans_y[2],
        )
        scale = distance_after / distance_before

        trans_unit = getattr(trans, trans_x_name).unit
        pix_area = (cam.pix_area * scale**2).to(trans_unit**2)

        # a sliced geometry cannot recompute its neighbors, see __getitem__
        neighbors = cam._neighbors
        if neighbors is None and cam._sliced_from is not None:
            neighbors = cam.neighbor_matrix_sparse

        return CameraGeometry(
            name=cam.name,
            pix_id=cam.pix_id,
            pix_coord=trans,
            pix_area=pix_area,
            pix_type=cam.pix_type,
            grid_type=cam.grid_type,
            pix_rotation=pix_rotation,
            cam_rotation=cam_rotation,
            neighbors=neighbors,
            apply_derotation=False,
        )

    def __hash__(self):
        return hash(
            (
                self.name,
                round(self.pix_x[0].value, 3),
                round(self.pix_y[0].value, 3),
                self.pix_type,
                round(self.pix_rotation.deg, 3),
            )
        )

    def __len__(self):
        return self.n_pixels

    def __getitem__(self, slice_):
        geom = CameraGeometry(
            name=" ".join([self.name, " sliced"]),
            pix_id=self.pix_id[slice_],
            pix_coord=self.pix_coord[slice_],
            pix_area=self.pix_area[slice_],
            pix_type=self.pix_type,
            grid_type=self.grid_type,
            pix_rotation=self.pix_rotation,
            cam_rotation=self.cam_rotation,
            neighbors=None,
            apply_derotation=False,
            _validate=False,
        )
        # slicing happens for every event, so fill the cached components from
        # this geometry, computing them from the sliced SkyCoord is slow (~100 µs)
        geom.pix_x = self.pix_x[slice_]
        geom.pix_y = self.pix_y[slice_]
        # neighbors must come from this geometry, recomputing them from the
        # remaining pixel positions is wrong. Sliced lazily, as this is slow
        # (~100 µs) Note the actual slicing here happens in
        # neighbor_matrix_sparse, so is only costly if accessed..
        geom._sliced_from = (self, slice_)
        return geom

    @lazyproperty
    def pixel_width(self) -> u.Quantity:
        """
        Return the pixel width for the camera's pixel shape.

        in-circle diameter for hexagons, edge width for square pixels,
        diameter for circles.

        This is calculated from the pixel area.
        """
        if self.pix_type == PixelShape.HEXAGON:
            width = 2 * np.sqrt(self.pix_area / (2 * np.sqrt(3)))
        elif self.pix_type == PixelShape.SQUARE:
            width = np.sqrt(self.pix_area)
        elif self.pix_type == PixelShape.CIRCLE:
            width = 2 * np.sqrt(self.pix_area / np.pi)
        else:
            raise NotImplementedError(
                f"Cannot calculate pixel width for type {self.pix_type!r}"
            )

        return width

    @staticmethod
    def guess_pixel_width(pix_x: u.Quantity, pix_y: u.Quantity) -> u.Quantity:
        """
        Calculate pixel diameter by looking at the minimum distance between pixels

        Note this will not work on cameras with varying pixel sizes or gaps

        Parameters
        ----------
        pix_x
            Pixel-center x positions. Supply at least two positions.
        pix_y
            Corresponding y positions, in compatible length or angle units.

        Returns
        -------
            in-circle diameter for hexagons, edge width for square pixels
        """
        return np.min(
            np.sqrt((pix_x[1:] - pix_x[0]) ** 2 + (pix_y[1:] - pix_y[0]) ** 2)
        )

    @lazyproperty
    def _pixel_circumradius(self):
        """Pixel circumference radius/radii based on pixel area and layout"""
        if self.pix_type == PixelShape.HEXAGON:
            circum_rad = self.pixel_width / np.sqrt(3)
        elif self.pix_type == PixelShape.SQUARE:
            circum_rad = np.sqrt(self.pix_area / 2.0)
        elif self.pix_type == PixelShape.CIRCLE:
            circum_rad = self.pixel_width / 2
        else:
            raise NotImplementedError(
                "Cannot calculate pixel circumradius for type {self.pix_type!r}"
            )

        return circum_rad

    @lazyproperty
    def _kdtree(self):
        """
        Pre-calculated kdtree of all pixel centers inside camera

        Returns
        -------
        kdtree

        """
        pixel_centers = np.column_stack([self.pix_x.value, self.pix_y.value])
        return KDTree(pixel_centers)

    @lazyproperty
    def _all_pixel_areas_equal(self):
        """
        Pre-calculated kdtree of all pixel centers inside camera

        Returns
        -------
        True if all pixels are of equal size, False otherwise

        """
        return ~np.any(~np.isclose(self.pix_area.value, self.pix_area[0].value), axis=0)

    def image_index_to_cartesian_index(
        self, pixel_index: int | NDArray[np.integer]
    ) -> tuple[np.integer | NDArray[np.integer], np.integer | NDArray[np.integer]]:
        """
        Convert pixel index in the 1d image representation to row and col

        Parameters
        ----------
        pixel_index
            Zero-based index or indices in the camera image's pixel order.
        """
        rows, cols = self._pixel_positions_2d
        return rows[pixel_index], cols[pixel_index]

    def cartesian_index_to_image_index(
        self, row: int | NDArray[np.integer], col: int | NDArray[np.integer]
    ) -> np.integer | NDArray[np.integer]:
        """
        Convert cartesian index (row, col) to pixel index in 1d representation.

        Parameters
        ----------
        row
            Row index or indices in the Cartesian image grid.
        col
            Corresponding column index or indices in the grid.
        """
        return self._pixel_indices_cartesian[row, col]

    @lazyproperty
    def _pixel_indices_cartesian(self):
        img = np.arange(self.n_pixels)
        img2d = self.image_to_cartesian_representation(img)
        invalid = np.iinfo(np.int32).min
        img2d = np.nan_to_num(img2d, nan=invalid).astype(np.int32)
        return img2d

    @lazyproperty
    def _pixel_positions_2d(self):
        """
        Pixel positions on the orthogonal grid of the 2d image.

        In order for hexagonal pixels to behave as if they were
        square, the grid has to be distorted.
        Namely, slanting and stretching of the 1d pixel positions
        to align them nicely.
        Beware, that this means the pixel geometries on this
        grid to not match the one in the geometry.

        Returns
        -------
        (rows, columns) of each pixel if transformed onto an orthogonal grid
        """
        if self.pix_type in {PixelShape.HEXAGON, PixelShape.CIRCLE}:
            # cam rotation should be 0 unless the derotation is turned off in the init
            rot_x, rot_y = unskew_hex_pixel_grid(
                self.pix_x,
                self.pix_y,
                cam_angle=30 * u.deg - self.pix_rotation - self.cam_rotation,
            )

            rot_x = rot_x.to_value(u.m)
            rot_y = rot_y.to_value(u.m)

            x_edges, y_edges, x_scale = get_orthogonal_grid_edges(
                rot_x,
                rot_y,
                scale_aspect=True,
            )
            rot_x *= x_scale

            pixel_row = np.digitize(rot_x, x_edges) - 1
            pixel_column = np.digitize(rot_y, y_edges) - 1

            # flip image so that imshow looks like original camera display
            pixel_row = pixel_row.max() - pixel_row
            pixel_column = pixel_column.max() - pixel_column

        elif self.pix_type is PixelShape.SQUARE:
            pixel_row = get_orthogonal_grid_indices(self.pix_y, np.sqrt(self.pix_area))
            pixel_column = get_orthogonal_grid_indices(
                self.pix_x, np.sqrt(self.pix_area)
            )

            # flip image so that imshow looks like original camera display
            pixel_row = pixel_row.max() - pixel_row
        else:
            raise ValueError(f"Unsupported pixel shape {self.pix_type}")

        return pixel_row, pixel_column

    def image_to_cartesian_representation(self, image: np.ndarray) -> np.ndarray:
        """
        Create a 2D-image from a given flat image or multiple flat images.

        In the case of hexagonal pixels, the resulting
        image is skewed to match a rectangular grid.

        Parameters
        ----------
        image
            One or multiple images of shape
            (n_images, n_pixels) or (n_pixels) for a single image.

        Returns
        -------
        image_2s: np.ndarray
            The transformed image of shape (n_images, n_rows, n_cols).
            For a single image the leading dimension is omitted.
        """
        rows, cols = self._pixel_positions_2d
        image = np.atleast_2d(image)  # this allows for multiple images at once

        image_2d = np.full((image.shape[0], rows.max() + 1, cols.max() + 1), np.nan)
        image_2d[:, rows, cols] = image

        return np.squeeze(image_2d)  # removes the extra dimension for single images

    def image_from_cartesian_representation(self, image_2d: np.ndarray) -> np.ndarray:
        """
        Create a 1D-array from a given 2D image.

        Parameters
        ----------
        image_2d
            2D image created by the `image_to_cartesian_representation` function
            of the same geometry.
            shape is expected to be:
            (n_images, n_rows, n_cols) or (n_rows, n_cols) for a single image.

        Returns
        -------
        1d array
            The image in the 1D format, which has shape (n_images, n_pixels).
            For single images the leading dimension is omitted.
        """
        rows, cols = self._pixel_positions_2d
        # np.atleast3d would introduce the extra dimension at the end, which leads
        # to a different shape compared to a multi image array
        if image_2d.ndim == 2:
            image_2d = image_2d[np.newaxis, :]

        image_flat = np.zeros((image_2d.shape[0], rows.shape[0]), dtype=image_2d.dtype)
        image_flat[:] = image_2d[:, rows, cols]
        image_1d = image_flat
        return np.squeeze(image_1d)

    @classmethod
    def from_name(cls, name: str = "NectarCam", version: int | None = None) -> Self:
        """Construct a CameraGeometry using the name of the camera and array.

        This expects that there is a resource accessible via
        `~ctapipe.utils.get_table_dataset` called ``"[array]-[camera].camgeom.fits.gz"``
        or ``"[array]-[camera]-[version].camgeom.fits.gz"``

        Notes
        -----
        Warning: This method loads a pre-generated ``CameraGeometry`` and is
        thus not guaranteed to be the same pixel ordering or even positions that
        correspond with event data! Therefore if you are analysing data, you
        should not rely on this method, but rather open the data with an
        ``EventSource`` and use the ``CameraGeometry`` that is provided by
        ``source.subarray.tel[i].camera.geometry`` or by
        ``source.subarray.camera_types[type_name].geometry``. This will
        guarantee that the pixels in the event data correspond with the
        ``CameraGeometry``

        Parameters
        ----------
        name
            Camera name (e.g. NectarCam, LSTCam, ...)
        version :
            camera version id

        Returns
        -------
        new CameraGeometry

        """
        warn_from_name()

        if version is None:
            verstr = ""
        else:
            verstr = f"-{version:03d}"

        tabname = "{name}{verstr}.camgeom".format(name=name, verstr=verstr)
        table = get_table_dataset(tabname, role="dl0.tel.svc.camera")
        return CameraGeometry.from_table(table)

    def to_table(self) -> Table:
        """
        Convert this to an `astropy.table.Table`.

        The table format always stores the pixel positions in
        `~ctapipe.coordinates.CameraFrame`, so a geometry in another frame is
        transformed first. For angular frames, this requires the ``focal_length``
        to be known by ``pix_coord``.
        """
        # not isinstance, as e.g. EngineeringCameraFrame is a CameraFrame subclass
        geom = (
            self if type(self.frame) is CameraFrame else self.transform_to(CameraFrame)
        )

        # currently the neighbor list is not supported, since
        # var-length arrays are not supported by astropy.table.Table
        t = Table(
            [geom.pix_id, geom.pix_x, geom.pix_y, geom.pix_area],
            names=["pix_id", "pix_x", "pix_y", "pix_area"],
            meta=dict(
                PIX_TYPE=geom.pix_type.value,
                GRID=geom.grid_type.value,
                TAB_TYPE="ctapipe.instrument.CameraGeometry",
                TAB_VER=geom.CURRENT_TAB_VERSION,
                CAM_ID=geom.name,
                PIX_ROT=geom.pix_rotation.deg,
                CAM_ROT=geom.cam_rotation.deg,
            ),
        )

        # clear `info` member from quantities set by table creation
        # which impacts indexing performance because it is deepcopied
        # in Quantity.__getitem__, see https://github.com/astropy/astropy/issues/11066
        for q in (geom.pix_id, geom.pix_x, geom.pix_y, geom.pix_area):
            if hasattr(q, "__dict__"):
                if "info" in q.__dict__:
                    del q.__dict__["info"]

        return t

    @classmethod
    def from_table(
        cls, url_or_table: str | PathLike[str] | Table, **kwargs: Any
    ) -> Self:
        """
        Load camera geometry from a table or a file.

        The input can be an `astropy.table.Table` or any file supported by its
        :attr:`~astropy.table.Table.read` method.

        Parameters
        ----------
        url_or_table
            either input filename/url or a Table instance
        **kwargs
            Extra keyword arguments passed to `astropy.table.Table.read` when
            reading a file, such as ``format``, ``hdu``, or ``path``.
        """
        tab = url_or_table
        if not isinstance(url_or_table, Table):
            tab = Table.read(url_or_table, **kwargs)

        version = tab.meta.get("TAB_VER")
        if version not in cls.SUPPORTED_TAB_VERSIONS:
            raise OSError(f"Unsupported camera geometry table version: {version}")

        # the table format stores pixel positions in the CameraFrame, see to_table
        pix_coord = SkyCoord(
            tab["pix_x"].quantity, tab["pix_y"].quantity, frame=CameraFrame
        )

        return cls(
            name=tab.meta.get("CAM_ID", "Unknown"),
            pix_id=tab["pix_id"],
            pix_coord=pix_coord,
            pix_area=tab["pix_area"].quantity,
            pix_type=tab.meta["PIX_TYPE"],
            grid_type=tab.meta.get("GRID"),
            pix_rotation=Angle(tab.meta["PIX_ROT"], u.deg),
            cam_rotation=Angle(tab.meta["CAM_ROT"], u.deg),
        )

    def __repr__(self):
        return (
            "CameraGeometry(name='{name}', pix_type={pix_type}, "
            "npix={npix}, cam_rot={camrot:.3f}, pix_rot={pixrot:.3f}, frame={frame})"
        ).format(
            name=self.name,
            pix_type=self.pix_type,
            npix=len(self.pix_id),
            pixrot=self.pix_rotation,
            camrot=self.cam_rotation,
            frame=self.frame,
        )

    def __str__(self):
        return self.name

    @lazyproperty
    def neighbors(self) -> list[list[int]]:
        """A list of the neighbors pixel_ids for each pixel"""
        return [np.nonzero(r)[0].tolist() for r in self.neighbor_matrix]

    @lazyproperty
    def neighbor_matrix(self) -> NDArray[np.bool_]:
        """Return the dense boolean pixel adjacency matrix in camera pixel order."""
        return self.neighbor_matrix_sparse.toarray()

    @lazyproperty
    def max_neighbors(self) -> np.integer:
        """Return the maximum number of neighbors of any pixel in the camera."""
        return self.neighbor_matrix_sparse.sum(axis=1).max()

    @lazyproperty
    def neighbor_matrix_sparse(self) -> csr_array:
        """
        Return the sparse pixel adjacency matrix in camera pixel order.

        Use the supplied adjacency matrix if available. Otherwise, infer
        adjacency from the pixel positions, excluding diagonal neighbors
        for square pixels.
        """
        if self._neighbors is not None:
            return self._neighbors

        # The slicing of the neighbor matrix happens here, since then it is only on access.
        if self._sliced_from is not None:
            parent, slice_ = self._sliced_from
            return parent.neighbor_matrix_sparse[slice_][:, slice_]

        return self.calc_pixel_neighbors(diagonal=False)

    def calc_pixel_neighbors(self, diagonal: bool = False) -> csr_array:
        """
        Calculate the neighbors of pixels using a kdtree for nearest neighbor lookup.

        Parameters
        ----------
        diagonal
            If rectangular geometry, also add diagonal neighbors
        """
        if self.n_pixels <= 1:
            return csr_array(np.ones((self.n_pixels, self.n_pixels), dtype=bool))

        if self.grid_type is PixelGridType.REGULAR_HEX:
            max_neighbors = 6
            # on a hexgrid, the closest pixel in the second circle is
            # the diameter of the hexagon plus the inradius away
            # in units of the diameter, this is 1 + np.sqrt(3) / 4 = 1.433
            radius = 1.4
            norm = 2  # use L2 norm for hex
            # for square pixels on a hexgrid, the grid is stretched
            if self.pix_type is PixelShape.SQUARE:
                radius *= np.sqrt(5) / 2
        elif self.grid_type is PixelGridType.REGULAR_SQUARE:
            # if diagonal should count as neighbor, we
            # need to find at most 8 neighbors with a max L2 distance
            # < than 2 * the pixel size, else 4 neighbors with max L1 distance
            # < 2 pixel size. We take a conservative 1.5 here,
            # because that worked on the PROD4 CHEC camera that has
            # irregular pixel positions.
            if diagonal:
                max_neighbors = 8
                norm = 2
                radius = 1.95
            else:
                max_neighbors = 4
                radius = 1.5
                norm = 1
        else:
            raise ValueError(
                "Automatic computation of pixel neighbors only implemented for regular square and hex grids"
            )

        distances, neighbor_candidates = self._kdtree.query(
            self._kdtree.data, k=max_neighbors + 1, p=norm
        )

        # remove self reference
        distances = distances[:, 1:]
        neighbor_candidates = neighbor_candidates[:, 1:]

        min_distance = np.min(distances, axis=1)[:, np.newaxis]
        inside_max_distance = distances < (radius * min_distance)
        pixels, neigbor_index = np.nonzero(inside_max_distance)
        neighbors = neighbor_candidates[pixels, neigbor_index]
        data = np.ones(len(pixels), dtype=bool)

        neighbor_matrix = csr_array((data, (pixels, neighbors)))

        # filter annoying deprecation warning from within scipy
        # scipy still uses np.matrix in scipy.sparse, but we do not
        # explicitly use any feature of np.matrix, so we can ignore this here
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=PendingDeprecationWarning)
            if (neighbor_matrix.T != neighbor_matrix).sum() > 0:
                warnings.warn(
                    "Neighbor matrix is not symmetric. Is camera geometry irregular?"
                )

        return neighbor_matrix

    @lazyproperty
    def pixel_moment_matrix(self) -> np.ndarray:
        """
        Return the matrix used to calculate higher-order pixel moments.

        The rows contain powers and products of the pixel coordinates up to total degree
        four.

        Note this is *not* recalculated if the CameraGeometry is modified.

        this matrix M can be multiplied by an image and normalized by the sum to
        get the moments:

        .. code-block:: python3

            M = geom.pixel_moment_matrix()
            moms = (M @ image)/image.sum()


        Returns
        -------
        array:
            x, y, x**2, x*y, y^2, x^3, x^2*y,x*y^2, y^3, x^4, x^3*y, x^2*y2,
            x*y^3, y^4

        """
        x = self.pix_x.value
        y = self.pix_y.value

        return np.vstack(
            [
                x,
                y,
                x**2,
                x * y,
                y**2,
                x**3,
                x**2 * y,
                x * y**2,
                y**3,
                x**4,
                x**3 * y,
                x**2 * y**2,
                x * y**3,
                y**4,
            ]
        )

    def rotate(self, angle: Angle | u.Quantity | str | ArrayLike) -> None:
        """Rotate the pixel coordinates in place about the camera origin.

        The rotation updates ``pix_x`` and ``pix_y``, subtracts the angle from
        ``pix_rotation``, and resets ``cam_rotation`` to zero.

        Notes
        -----
        This is intended only to correct simulated data that are
        rotated by a fixed angle.  For the more general case of
        correction for camera pointing errors (rotations,
        translations, skews, etc), you should use a true coordinate
        transformation defined in `ctapipe.coordinates`.

        Parameters
        ----------
        angle
            rotation angle with unit (e.g. 12 * u.deg), or "12d"

        """
        angle = Angle(angle)
        rotmat = rotation_matrix_2d(angle)
        rotated = np.dot(rotmat.T, [self.pix_x.value, self.pix_y.value])
        unit = self.unit
        # passing the SkyCoord as frame keeps all its frame attributes
        self.pix_coord = SkyCoord(
            rotated[0] * unit, rotated[1] * unit, frame=self.pix_coord
        )

        # do not use -=, copy is intentional here
        self.pix_rotation = self.pix_rotation - angle
        self.cam_rotation = Angle(0, unit=u.deg)

    def info(self, printer: Callable[[str], object] = print) -> None:
        """Print detailed info about this camera

        Parameters
        ----------
        printer
            Callable that receives each formatted line. Defaults to `print`.
        """
        printer(f'CameraGeometry: "{self}"')
        printer("   - num-pixels: {}".format(len(self.pix_id)))
        printer(f"   - pixel-type: {self.pix_type}")
        printer("   - sensitive-area: {}".format(self.pix_area.sum()))
        printer(f"   - pix-rotation: {self.pix_rotation}")
        printer(f"   - cam-rotation: {self.cam_rotation}")

    @classmethod
    def make_rectangular(
        cls,
        npix_x: int = 40,
        npix_y: int = 40,
        range_x: tuple[float, float] = (-0.5, 0.5),
        range_y: tuple[float, float] = (-0.5, 0.5),
    ) -> Self:
        """Generate a simple camera with 2D rectangular geometry.

        Used for testing.

        Parameters
        ----------
        npix_x
            number of pixels in X-dimension
        npix_y
            number of pixels in Y-dimension
        range_x
            min and max of x pixel coordinates in meters
        range_y
            min and max of y pixel coordinates in meters

        Returns
        -------
        CameraGeometry object

        """
        bx = np.linspace(range_x[0], range_x[1], npix_x)
        by = np.linspace(range_y[0], range_y[1], npix_y)
        xx, yy = np.meshgrid(bx, by)
        xx = xx.ravel() * u.m
        yy = yy.ravel() * u.m

        ids = np.arange(npix_x * npix_y)
        rr = np.ones_like(xx).value * (xx[1] - xx[0]) / 2.0

        return cls(
            name="RectangularCamera",
            pix_id=ids,
            pix_coord=SkyCoord(xx, yy, frame=CameraFrame),
            pix_area=(2 * rr) ** 2,
            neighbors=None,
            pix_type=PixelShape.SQUARE,
        )

    def get_border_pixel_mask(self, width: int = 1) -> np.ndarray:
        """
        Get a mask for pixels at the border of the camera of arbitrary width

        Parameters
        ----------
        width
            The width of the border in pixels

        Returns
        -------
        mask: array
            A boolean mask, True if pixel is in the border of the specified width
        """
        if width in self._border_cache:
            return self._border_cache[width]

        # filter annoying deprecation warning from within scipy
        # scipy still uses np.matrix in scipy.sparse, but we do not
        # explicitly use any feature of np.matrix, so we can ignore this here
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

            if width == 1:
                n_neighbors = self.neighbor_matrix_sparse.sum(axis=0)
                max_neighbors = n_neighbors.max()
                mask = n_neighbors < max_neighbors
            else:
                n = self.neighbor_matrix
                mask = (n & self.get_border_pixel_mask(width - 1)).any(axis=1)

        self._border_cache[width] = mask
        return mask

    def position_to_pix_index(
        self, x: u.Quantity, y: u.Quantity
    ) -> np.integer | NDArray[np.integer]:
        """
        Convert a position  to the corresponding pixel index.

        Returns the index of a camera pixel which contains a given position (x, y)
        in the geometry's frame. The (x, y) coordinates can be arrays (of equal length),
        for which the methods returns an array of pixel ids.

        The method returns ``INT64_MIN=-9223372036854775808`` for coordinates not covered
        by any pixel.

        Parameters
        ----------
        x
           x coordinates of the position(s), must be in frame of the geometry
        y
           y coordinates of the position(s), must be in frame of the geometry

        Returns
        -------
        pix_indices: Pixel index or array of pixel indices. Returns INT64_MIN=-9223372036854775808
            if position is not inside a pixel.
        """
        if not self._all_pixel_areas_equal:
            logger.warning(
                "Method not implemented for cameras with varying pixel sizes"
            )
        unit = x.unit
        scalar = x.ndim == 0

        points_searched = np.dstack([x.to_value(unit), y.to_value(unit)])
        circum_rad = self._pixel_circumradius[0].to_value(unit)
        kdtree = self._kdtree
        dist, pix_indices = kdtree.query(
            points_searched, distance_upper_bound=circum_rad
        )
        del dist
        pix_indices = pix_indices.flatten()

        invalid = np.iinfo(np.int64).min
        # 1. Mark all points outside pixel circumeference as lying outside camera
        pix_indices[pix_indices == self.n_pixels] = invalid

        # 2. Accurate check for the remaining cases (within circumference, but still outside
        # camera). It is first checked if any border pixel numbers are returned.
        # If not, everything is fine. If yes, the distance of the given position to the
        # the given position to the closest pixel center is translated to the distance to
        # the center of a non-border pixel', pos -> pos', and it is checked whether pos'
        # still lies within pixel'. If not, pos lies outside the camera. This approach
        # does not need to know the particular pixel shape, but as the kdtree itself,
        # presumes all camera pixels being of equal size.
        border_mask = self.get_border_pixel_mask()
        # get all pixels at camera border:
        borderpix_indices = np.nonzero(border_mask)[0]
        borderpix_indices_in_list = np.intersect1d(borderpix_indices, pix_indices)
        if borderpix_indices_in_list.any():
            # Get some pixel not at the border:
            insidepix_index = np.nonzero(~border_mask)[0][0]
            # Check in detail whether location is in border pixel or outside camera:
            for borderpix_index in borderpix_indices_in_list:
                index = np.nonzero(pix_indices == borderpix_index)[0][0]
                # compare with inside pixel:
                xprime = (
                    points_searched[0][index, 0]
                    - self.pix_x[borderpix_index].to_value(unit)
                    + self.pix_x[insidepix_index].to_value(unit)
                )
                yprime = (
                    points_searched[0][index, 1]
                    - self.pix_y[borderpix_index].to_value(unit)
                    + self.pix_y[insidepix_index].to_value(unit)
                )
                dist_check, index_check = kdtree.query(
                    [xprime, yprime], distance_upper_bound=circum_rad
                )
                del dist_check
                if index_check != insidepix_index:
                    pix_indices[index] = invalid

        return np.squeeze(pix_indices) if scalar else pix_indices

    @staticmethod
    def simtel_shape_to_type(pixel_shape: int) -> tuple[PixelShape, Angle]:
        """
        Translate a sim_telarray pixel shape code to a shape and rotation.

        Parameters
        ----------
        pixel_shape
            Pixel shape code from sim_telarray.

        Returns
        -------
        PixelShape
            Camera pixel shape.
        astropy.coordinates.Angle
            A copy of the pixel rotation associated with the code.

        Raises
        ------
        ValueError
            If the shape code is unknown.
        """
        try:
            shape, rotation = SIMTEL_PIXEL_SHAPES[pixel_shape]
            # make sure we don't introduce a mutable global state
            return shape, rotation.copy()
        except KeyError:
            raise ValueError(f"Unknown pixel_shape {pixel_shape}") from None


class UnknownPixelShapeWarning(UserWarning):
    """Warn when a SimTel camera has an unrecognized pixel shape.

    The reader falls back to unrotated hexagonal pixels.
    """

    pass
