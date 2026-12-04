"""
Reconstruct shower direction and core position by intersecting lines.
"""

import warnings
from itertools import combinations
from typing import Any

import numpy as np
from astropy import units as u
from astropy.coordinates import (
    AltAz,
    BaseCoordinateFrame,
    Longitude,
    SkyCoord,
    cartesian_to_spherical,
)
from numpy.typing import NDArray

from ctapipe.atmosphere import AtmosphereDensityProfile
from ctapipe.containers import HillasParametersContainer, SubarrayEventContainer
from ctapipe.coordinates.ground_frames import GroundFrame

from ..containers import ReconstructedGeometryContainer
from ..coordinates import (
    CameraFrame,
    MissingFrameAttributeWarning,
    TelescopeFrame,
    TiltedGroundFrame,
    altaz_to_righthanded_cartesian,
    project_to_ground,
)
from ..instrument import SubarrayDescription
from .reconstructor import (
    HillasGeometryReconstructor,
    InvalidWidthException,
    TooFewTelescopesException,
)

__all__ = ["HillasReconstructor"]


INVALID = ReconstructedGeometryContainer(
    telescopes=[],
    prefix="HillasReconstructor",
)


def angle(v1, v2):
    """Computes the angle between two vectors assuming cartesian coordinates

    Parameters
    ----------
    v1 : ndarray
        First Cartesian vector, or array of vectors along the last axis.
    v2 : ndarray
        Second Cartesian vector, or array of vectors along the last axis.

    Returns
    -------
    float or ndarray
        Angle in radians for each pair of vectors.
    """
    norm = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    return np.arccos(np.clip(np.sum(v1 * v2, axis=-1) / norm, -1.0, 1.0))


def normalise(vec):
    """Sets the length of the vector to 1 without changing its direction

    Parameters
    ----------
    vec : ndarray
        Cartesian vector or array of vectors along the last axis.

    Returns
    -------
    numpy array with the same direction but length of 1
    """
    norm = np.linalg.norm(vec, axis=-1)
    if vec.ndim == 1:
        try:
            return vec / norm
        except ZeroDivisionError:
            return vec

    result = np.zeros(vec.shape)
    mask = norm > 0
    result[mask] = vec[mask] / norm[mask, np.newaxis]
    return result


def line_line_intersection_3d(uvw_vectors, origins):
    """
    Intersection of many lines in 3d.

    See https://en.wikipedia.org/wiki/Line%E2%80%93line_intersection

    Parameters
    ----------
    uvw_vectors : ndarray
        Unit vectors along each line, with the three Cartesian components in the last
        axis.
    origins : ndarray
        Position of a point on each line, in the same row order as the direction vectors
        and in a common length unit.
    """
    C = []
    S = []
    for n, pos in zip(uvw_vectors, origins):
        n = n.reshape((3, 1))
        norm_matrix = (n @ n.T) - np.eye(3)
        C.append(norm_matrix @ pos)
        S.append(norm_matrix)

    S = np.array(S).sum(axis=0)
    C = np.array(C).sum(axis=0)
    return np.linalg.inv(S) @ C


class HillasReconstructor(HillasGeometryReconstructor):
    """
    Reconstruct atmospheric showers using Hillas image parameters.

    Estimate the arrival direction from intersections of the shower planes, the core
    position on the ground, and the height of shower maximum.

    so far, it does neither provide an energy estimator nor an
    uncertainty on the reconstructed parameters

    Parameters
    ----------
    subarray
        Subarray supplying telescope positions and camera geometry, including the
        angular camera radii used in the shower-axis fit.
    atmosphere_profile
        Atmospheric profile stored by the base reconstructor. This reconstruction
        estimates shower maximum geometrically.
    **kwargs
        Component configuration and trait values forwarded to the base reconstructor.
    """

    needs_atmosphere_profile = False

    def __init__(
        self,
        subarray: SubarrayDescription,
        atmosphere_profile: AtmosphereDensityProfile | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            subarray=subarray, atmosphere_profile=atmosphere_profile, **kwargs
        )
        _cam_radius_deg = {
            cam: cam.geometry.transform_to(TelescopeFrame)
            .guess_radius()
            .to_value(u.deg)
            for cam in subarray.camera_types
        }

        # store for each tel_id to avoid costly hash of camera
        self._cam_radius_deg = {
            tel_id: _cam_radius_deg[t.camera] for tel_id, t in subarray.tel.items()
        }

    def __call__(self, event: SubarrayEventContainer) -> None:
        """
        Perform the full shower geometry reconstruction.

        Parameters
        ----------
        event
            The event, needs to have dl1 parameters.
            Will be filled with the corresponding dl2 containers,
            reconstructed stereo geometry and telescope-wise impact position.
        """
        warnings.filterwarnings(action="ignore", category=MissingFrameAttributeWarning)

        self._prepare_event(event)
        try:
            hillas_dict = self._create_hillas_dict(event)
        except (TooFewTelescopesException, InvalidWidthException):
            event.dl2.geometry[self.__class__.__name__] = INVALID
            self._store_impact_parameter(event)
            return

        # Here we perform some basic quality checks BEFORE applying reconstruction
        # This should be substituted by a DL1 QualityQuery specific to this
        # reconstructor
        (
            tel_ids,
            cog_cartesian,
            p2_cartesian,
            corrected_psi,
            weights,
            telescope_positions,
            array_pointing,
        ) = self.initialize_arrays(event, hillas_dict)

        norm = np.cross(cog_cartesian, p2_cartesian)

        # store core corrected psi values
        for tel_id, psi in zip(tel_ids, corrected_psi):
            event.tel[tel_id].dl1.parameters.core.psi = u.Quantity(
                np.rad2deg(psi), u.deg
            )

        # algebraic direction estimate
        direction, err_est_dir = self.estimate_direction(norm, weights)

        # array pointing is needed to define the tilted frame
        core_pos_ground, core_pos_tilted = self.estimate_core_position(
            array_pointing, corrected_psi, telescope_positions
        )

        # container class for reconstructed showers
        _, lat, lon = cartesian_to_spherical(*direction)

        # estimate max height of shower
        h_max = (
            self.estimate_relative_h_max(cog_cartesian, telescope_positions)
            + self.subarray.reference_location.geodetic.height
        )

        # az is clockwise, lon counter-clockwise, make sure it stays in [0, 2pi)
        az = Longitude(-lon)

        event.dl2.geometry[self.__class__.__name__] = ReconstructedGeometryContainer(
            alt=lat,
            az=az,
            core_x=core_pos_ground.x,
            core_y=core_pos_ground.y,
            core_tilted_x=core_pos_tilted.x,
            core_tilted_y=core_pos_tilted.y,
            telescopes=tel_ids.tolist(),
            average_intensity=np.mean([h.intensity for h in hillas_dict.values()]),
            is_valid=True,
            alt_uncert=err_est_dir,
            az_uncert=err_est_dir,
            h_max=h_max,
            prefix=self.__class__.__name__,
        )

        self._store_impact_parameter(event)

    def initialize_arrays(
        self,
        event: SubarrayEventContainer,
        hillas_dict: dict[int, HillasParametersContainer],
    ) -> tuple[
        NDArray[np.integer],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        SkyCoord,
        SkyCoord,
    ]:
        """
        Creates flat arrays of needed quantities from the event structure.

        Parameters
        ----------
        event
            Event supplying the array pointing and the pointing of each telescope.
        hillas_dict
            Hillas image parameters keyed by telescope ID.

        Notes
        -----
        The telescope positions and camera geometry come from the configured subarray.

        The part of the algorithm taking into account divergent pointing mode and
        the correction to the psi angle is explained in :cite:p:`phd-gasparetto`,
        section 7.1.4.
        """
        # get one telescope id to check what frame to use
        altaz = AltAz()

        array_pointing = SkyCoord(
            az=event.monitoring.pointing.azimuth,
            alt=event.monitoring.pointing.altitude,
            frame=altaz,
        )

        # create arrays / quantities of all needed things for all telescopes
        # so we can do transformations vectorized
        cog1 = np.empty(len(hillas_dict))
        cog2 = np.empty(len(hillas_dict))
        cam_radius = np.empty(len(hillas_dict))
        psi = np.empty(len(hillas_dict))
        weights = np.empty(len(hillas_dict))
        focal_length = np.empty(len(hillas_dict))
        alt = np.empty(len(hillas_dict))
        az = np.empty(len(hillas_dict))
        tel_ids = np.empty(len(hillas_dict), dtype=int)

        for i, (tel_id, hillas) in enumerate(hillas_dict.items()):
            tel_ids[i] = tel_id

            pointing = event.tel[tel_id].monitoring.pointing
            alt[i] = pointing.altitude.to_value(u.rad)
            az[i] = pointing.azimuth.to_value(u.rad)

            cog1[i] = hillas.fov_lon.to_value(u.deg)
            cog2[i] = hillas.fov_lat.to_value(u.deg)
            cam_radius[i] = self._cam_radius_deg[tel_id]

            psi[i] = hillas.psi.to_value(u.rad)
            weights[i] = hillas.intensity * hillas.length.value / hillas.width.value

            camera = self.subarray.tel[tel_id].camera
            focal_length[i] = camera.geometry.frame.focal_length.to_value(u.m)

        indices = self.subarray.tel_index_array[tel_ids]
        telescope_positions = self.subarray.tel_coords[indices]

        telescope_pointings = SkyCoord(alt=alt, az=az, unit=u.rad, frame=altaz)

        focal_length = u.Quantity(focal_length, u.m, copy=False)

        telescope_frame = TelescopeFrame(telescope_pointing=telescope_pointings)

        p2_1 = cog1 + 0.1 * cam_radius * np.cos(psi)
        p2_2 = cog2 + 0.1 * cam_radius * np.sin(psi)

        p2_coord = SkyCoord(
            fov_lon=p2_1, fov_lat=p2_2, unit=u.deg, frame=telescope_frame
        )
        cog_coord = SkyCoord(
            fov_lon=cog1, fov_lat=cog2, unit=u.deg, frame=telescope_frame
        )

        cog_coord = cog_coord.transform_to(altaz)
        p2_coord = p2_coord.transform_to(altaz)
        cog_cart = altaz_to_righthanded_cartesian(alt=cog_coord.alt, az=cog_coord.az)
        p2_cart = altaz_to_righthanded_cartesian(alt=p2_coord.alt, az=p2_coord.az)

        pseudo_nominal = CameraFrame(
            telescope_pointing=array_pointing, focal_length=focal_length
        )
        cog_cam = cog_coord.transform_to(pseudo_nominal)
        p2_cam = p2_coord.transform_to(pseudo_nominal)

        corrected_psi = np.arctan(
            (cog_cam.y.to_value(u.m) - p2_cam.y.to_value(u.m))
            / (cog_cam.x.to_value(u.m) - p2_cam.x.to_value(u.m))
        )

        return (
            tel_ids,
            cog_cart,
            p2_cart,
            corrected_psi,
            weights,
            telescope_positions,
            array_pointing,
        )

    @staticmethod
    def estimate_direction(
        norm: np.ndarray, weight: np.ndarray
    ) -> tuple[np.ndarray, u.Quantity]:
        """Estimate the shower direction from weighted plane intersections.

        Parameters
        ----------
        norm
            Normal vectors of the planes defined by the telescope image axes, with three
            Cartesian components per telescope.
        weight
            Weight of each telescope. A pair of intersecting planes receives the product
            of their weights.

        Returns
        -------
        gamma : shape (3) numpy array
            direction of origin of the reconstructed shower as a 3D vector
        crossings : shape (n,3) list
            an error estimate
        """
        index_a, index_b = np.array(list(combinations(range(len(norm)), 2))).T
        crossings = np.cross(norm[index_a], norm[index_b])
        mask = crossings[:, 2] < 0
        crossings[mask] = -crossings[mask]

        result = np.average(
            crossings, weights=weight[index_a] * weight[index_b], axis=0
        )
        result = normalise(result)

        off_angles = angle(result, crossings)
        err_est_dir = np.mean(off_angles)

        return result, u.Quantity(np.rad2deg(err_est_dir), u.deg)

    @staticmethod
    def estimate_core_position(
        array_pointing: SkyCoord, psi: np.ndarray, positions: GroundFrame
    ) -> tuple[GroundFrame, SkyCoord]:
        """
        Estimate the core position by intersecting the major ellipse lines of each telescope.

        Parameters
        ----------
        array_pointing
            Array pointing in AltAz, used to define the tilted ground frame.
        psi
            Corrected orientation of each image's major axis in radians, in the
            same telescope order as ``positions``.
        positions
            Positions of the telescopes used for the reconstruction.

        Returns
        -------
        core_pos_ground : GroundFrame
            Estimated shower impact position projected onto the ground.
        core_pos_tilted : astropy.coordinates.SkyCoord
            Estimated shower core in the tilted ground frame.

        Notes
        -----
        The part of the algorithm taking into account divergent pointing mode and
        the usage of a corrected psi angle is explained in :cite:p:`phd-gasparetto`
        section 7.1.4.
        """
        # Since psi has been recalculated in the fake CameraFrame
        # it doesn't need any further corrections because it is now independent
        # of both pointing and cleaning/parametrization frame.
        # This angle will be used to visualize the telescope-wise directions of
        # the shower core the ground.

        # Estimate the position of the shower's core
        # from the TiltedFrame to the GroundFrame

        z = np.zeros(len(psi))
        uvw_vectors = np.column_stack([np.cos(psi), np.sin(psi), z])

        tilted_frame = TiltedGroundFrame(pointing_direction=array_pointing)
        positions_tilted = positions.transform_to(tilted_frame).cartesian.xyz.T

        core_position = line_line_intersection_3d(
            uvw_vectors,
            positions_tilted.to_value(u.m),
        )
        core_position = u.Quantity(core_position, u.m, copy=False)
        core_pos_tilted = SkyCoord(
            x=core_position[0],
            y=core_position[1],
            z=u.Quantity(0.0, u.m),
            frame=tilted_frame,
        )

        core_pos_ground = project_to_ground(core_pos_tilted)

        return core_pos_ground, core_pos_tilted

    @staticmethod
    def estimate_relative_h_max(
        cog_vectors: np.ndarray, positions: SkyCoord | BaseCoordinateFrame
    ) -> u.Quantity:
        """Estimate the height of shower maximum relative to the observatory.

        The estimate uses intersections of the directions to the image centroids from
        each telescope.

        Parameters
        ----------
        cog_vectors
            Unit vectors from each telescope toward its image centroid, in the same
            Cartesian coordinate system as the telescope positions.
        positions
            Telescope positions in the same order as the centroid vectors, with length
            units.

        Returns
        -------
        astropy.unit.Quantity:
            the estimated height above observatory level (not sea level) of the
            shower-max point

        """
        positions = positions.cartesian.xyz.T.to_value(u.m)
        shower_max = u.Quantity(
            line_line_intersection_3d(cog_vectors, positions),
            u.m,
        )

        return shower_max[2]  # the z-coordinate only
