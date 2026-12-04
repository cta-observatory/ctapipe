"""
Muon Ring fitting to determine optical efficiency.
"""

from functools import lru_cache
from math import erf
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy import units as u
from numba import double, vectorize
from numpy.typing import NDArray
from scipy.constants import alpha
from scipy.ndimage import correlate1d

from ...containers import MuonEfficiencyContainer
from ...coordinates import TelescopeFrame
from ...core import TelescopeComponent
from ...core.env import CTAPIPE_DISABLE_NUMBA_CACHE
from ...core.traits import FloatTelescopeParameter, IntTelescopeParameter
from ...exceptions import OptionalDependencyMissing
from ...instrument.camera.geometry import PixelShape
from ..pixel_likelihood import neg_log_likelihood_approx

if TYPE_CHECKING:
    from ctapipe.instrument.subarray import SubarrayDescription

try:
    from iminuit import Minuit
except ModuleNotFoundError:
    Minuit = None

__all__ = [
    "MuonIntensityFitter",
]

# ratio of the areas of the unit circle and a square of side lengths 2
CIRCLE_SQUARE_AREA_RATIO = np.pi / 4

# ratio of the areas of the unit circle and a hexagon of flat-to-flat lengths 2
CIRCLE_HEXAGON_AREA_RATIO = np.pi / 2 / np.sqrt(3)

# Sqrt of 2, as it is needed multiple times
SQRT2 = np.sqrt(2)


def chord_length(
    radius: float | np.ndarray,
    rho: float | np.ndarray,
    phi: float | np.ndarray,
    phi0: float = 0,
) -> float | np.ndarray:
    """
    Function for integrating the length of a chord across a circle (effective chord length).

    A circular mirror is used for signal, and a circular camera is used for shadowing.
    The function is 2pi-periodic.

    Parameters
    ----------
    radius
        radius of circle
    rho
        fractional distance of impact point from circle center
    phi
        rotation angles to calculate length
        Give angles in radians.
    phi0
        Phase corresponding to the azimuth of maximum
        intensity of the ring.

    Returns
    -------
    float or ndarray:
        effective chord length

    References
    ----------
    See :cite:p:`vacanti19941`.
    Equation 6: for effective chord length calculations inside/outside the ring.
    Equation 7: for filtering out non-physical solutions.


    """
    return _chord_length(radius, rho, phi, phi0)


@vectorize(
    [double(double, double, double, double)], cache=not CTAPIPE_DISABLE_NUMBA_CACHE
)
def _chord_length(radius, rho, phi, phi0):
    phi = phi - phi0

    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)

    discriminant_norm = 1 - (rho**2 * sin_phi**2)
    if discriminant_norm < 0:
        return 0

    if rho <= 1.0:
        # muon has hit the mirror
        effective_chord_length = radius * (np.sqrt(discriminant_norm) + rho * cos_phi)
    else:
        # muon did not hit the mirror

        # Filtering out non-physical solutions for phi
        if (np.abs(sin_phi) < (1.0 / rho)) & (cos_phi > 0):
            effective_chord_length = 2 * radius * np.sqrt(discriminant_norm)
        else:
            return 0

    return effective_chord_length


def intersect_circle(
    mirror_radius: float,
    r: float | np.ndarray,
    angle: float | np.ndarray,
    hole_radius: float = 0,
) -> float | np.ndarray:
    """Compute the mirror path length along a line from the impact point.

    The line is specified by an impact point and an angle in the mirror frame. For a
    mirror with a central hole, subtract the length through the hole.

    Parameters
    ----------
    mirror_radius
        Radius of the outer reflector, in the same length units as ``r``.
    r
        Distance of the muon impact point from the reflector center.
    angle
        Integration direction in radians in the mirror plane, relative to
        the direction in which the effective chord length is maximal.
    hole_radius
        Radius of the central opening, in the same units as the mirror radius.
        Use zero for a reflector without a central opening.

    Returns
    -------
    float or ndarray
        Effective path length through the reflector, excluding the central opening.

    """
    mirror_length = chord_length(mirror_radius, (r / mirror_radius), angle)

    if hole_radius == 0:
        return mirror_length

    hole_length = chord_length(hole_radius, (r / hole_radius), angle)
    return mirror_length - hole_length


def pixels_on_ring(radius, pixel_diameter):
    """Estimate the number of pixels along a ring circumference.

    The estimate uses the pixel diameter and the ring radius.

    Parameters
    ----------
    radius : astropy.units.Quantity
        Angular radius of the ring.
    pixel_diameter : astropy.units.Quantity
        Angular pixel width, compatible with the ring radius.
    """
    circumference = 2 * np.pi * radius
    n_pixels = u.Quantity(circumference / pixel_diameter)
    return int(n_pixels.to_value(u.dimensionless_unscaled))


@lru_cache(maxsize=1000)
def linspace_two_pi(n_points):
    return np.linspace(-np.pi, np.pi, n_points)


def create_profile(
    mirror_radius,
    hole_radius,
    impact_parameter,
    radius,
    phi,
    pixel_diameter,
    oversampling=3,
):
    """
    Perform intersection over all angles and return length

    Parameters
    ----------
    mirror_radius : float
        mirror radius
    hole_radius : float
        hole or camera radius
    impact_parameter : float
        Impact distance from mirror center
    radius : float
        ring radius
    phi : float
        Phase corresponding to the azimuth of maximum
        intensity of the ring.
    pixel_diameter : float
        pixel FoV
    oversampling : int
        Oversampling is used to define how much the phi binning is
        smaller than the single pixel FoV.

    Returns
    -------
    ndarray
        Chord length for each angle
    """
    circumference = 2 * np.pi * radius
    pixels_on_circle = int(circumference / pixel_diameter)

    # The rotation angle of muon image should go in the opposite direction (-phi).
    ang = linspace_two_pi(pixels_on_circle * oversampling) - phi

    length = intersect_circle(mirror_radius, impact_parameter, ang, hole_radius)
    length = correlate1d(length, np.ones(oversampling), mode="wrap", axis=0)
    length /= oversampling

    return ang, length


def image_prediction(
    mirror_radius: u.Quantity,
    hole_radius: u.Quantity,
    impact_parameter: u.Quantity,
    phi: u.Quantity,
    center_x: u.Quantity,
    center_y: u.Quantity,
    radius: u.Quantity,
    ring_width: u.Quantity,
    pixel_x: u.Quantity,
    pixel_y: u.Quantity,
    pixel_diameter: u.Quantity,
    oversampling: int = 3,
    min_lambda: u.Quantity = 300 * u.nm,
    max_lambda: u.Quantity = 600 * u.nm,
    pix_type: PixelShape = PixelShape.HEXAGON,
) -> np.ndarray:
    """
    Predict muon ring image from given parameters.

    Parameters
    ----------
    mirror_radius
        Outer radius of the reflector.
    hole_radius
        Radius of the central opening. Use zero with a length unit for a
        reflector without a central opening.
    impact_parameter
        Distance of the muon impact point from the reflector center.
        Use units of length.
    phi
        Angular phase of the light profile, corresponding to the azimuth of
        maximum light intensity around the ring.
    center_x
        Field-of-view longitude of the ring center in the telescope frame.
    center_y
        Field-of-view latitude of the ring center in the telescope frame.
    radius
        Radius of muon ring in telescope frame
        Use units of angle.
    ring_width
        Gaussian width of muon ring
        Use units of angle.
    pixel_x
        Per-pixel field-of-view longitude in the telescope frame.
    pixel_y
        Per-pixel field-of-view latitude in the telescope frame.
    pixel_diameter
        Angular width of a pixel, used to integrate the ring signal over a
        pixel and to set the angular sampling of the light profile.
    oversampling
        Number of azimuthal samples per pixel width used to build and smooth
        the light profile.
    min_lambda
        Lower wavelength limit for integrating the Cherenkov emission.
    max_lambda
        Upper wavelength limit for integrating the Cherenkov emission.
    pix_type
        Pixel shape used for the area correction. Supports hexagonal, square,
        and circular pixels.

    Returns
    -------
    ndarray
        Expected Cherenkov photons per pixel before applying optical efficiency.
    """
    return image_prediction_no_units(
        mirror_radius.to_value(u.m),
        hole_radius.to_value(u.m),
        impact_parameter.to_value(u.m),
        phi.to_value(u.rad),
        center_x.to_value(u.rad),
        center_y.to_value(u.rad),
        radius.to_value(u.rad),
        ring_width.to_value(u.rad),
        pixel_x.to_value(u.rad),
        pixel_y.to_value(u.rad),
        pixel_diameter.to_value(u.rad),
        oversampling=oversampling,
        min_lambda_m=min_lambda.to_value(u.m),
        max_lambda_m=max_lambda.to_value(u.m),
        pix_type=pix_type,
    )


@vectorize([double(double, double, double)], cache=not CTAPIPE_DISABLE_NUMBA_CACHE)
def gaussian_cdf(x, mu, sig):
    """
    Evaluate a Gaussian cumulative distribution function.

    Parameters
    ----------
    x : float or ndarray
        point, at which the cdf should be evaluated
    mu : float or ndarray
        gaussian mean
    sig : float or ndarray
        gaussian standard deviation

    Returns
    -------
    float or ndarray: cdf-value at x
    """
    return 0.5 * (1 + erf((x - mu) / (SQRT2 * sig)))


def image_prediction_no_units(
    mirror_radius_m,
    hole_radius_m,
    impact_parameter_m,
    phi_rad,
    center_x_rad,
    center_y_rad,
    radius_rad,
    ring_width_rad,
    pixel_x_rad,
    pixel_y_rad,
    pixel_diameter_rad,
    oversampling=3,
    min_lambda_m=300e-9,
    max_lambda_m=600e-9,
    pix_type=PixelShape.HEXAGON,
):
    """
    Unit-less version of `image_prediction`.

    Parameters
    ----------
    mirror_radius_m : float
        Outer reflector radius in metres.
    hole_radius_m : float
        Radius of the central opening in metres. Use zero for an unobscured center.
    impact_parameter_m : float
        Distance of the muon impact point from the reflector center in metres.
    phi_rad : float
        Phase of the maximum ring intensity in radians.
    center_x_rad : float
        Field-of-view longitude of the ring center in radians.
    center_y_rad : float
        Field-of-view latitude of the ring center in radians.
    radius_rad : float
        Angular ring radius in radians.
    ring_width_rad : float
        Standard deviation of the radial light profile in radians.
    pixel_x_rad : ndarray
        Field-of-view longitude of each pixel in radians.
    pixel_y_rad : ndarray
        Field-of-view latitude of each pixel in radians.
    pixel_diameter_rad : float
        Angular pixel width in radians.
    oversampling : int, optional
        Number of azimuthal samples per pixel width used for the light profile.
    min_lambda_m : float, optional
        Lower wavelength bound for the Cherenkov yield integral, in metres.
    max_lambda_m : float, optional
        Upper wavelength bound for the Cherenkov yield integral, in metres.
    pix_type : PixelShape, optional
        Pixel shape used to apply the area correction.
    """
    # First produce angular position of each pixel w.r.t muon center
    dx = pixel_x_rad - center_x_rad
    dy = pixel_y_rad - center_y_rad
    ang = np.arctan2(dy, dx)
    # Subtract muon rotation angle
    ang -= phi_rad

    # Produce smoothed muon profile
    ang_prof, profile = create_profile(
        mirror_radius_m,
        hole_radius_m,
        impact_parameter_m,
        radius_rad,
        phi_rad,
        pixel_diameter_rad,
        oversampling=oversampling,
    )

    # Produce gaussian weight for each pixel given ring width
    radial_dist = np.sqrt(dx**2 + dy**2)
    # The weight is the integral of the ring's radial gaussian profile inside the
    # ring's width
    delta = pixel_diameter_rad / 2
    cdfs = gaussian_cdf(
        [radial_dist + delta, radial_dist - delta], radius_rad, ring_width_rad
    )
    gauss = cdfs[0] - cdfs[1]

    # interpolate profile to find prediction for each pixel
    pred = np.interp(ang, ang_prof, profile)

    # Multiply by integrated emissivity between 300 and 600 nm, and rest of factors to
    # get total number of photons per pixel
    # ^ would be per radian, but no need to put it here, would anyway cancel out below

    pred *= alpha * (min_lambda_m**-1 - max_lambda_m**-1)
    pred *= pixel_diameter_rad / radius_rad
    # multiply by angle (in radians) subtended by pixel width as seen from ring center

    pred *= 0.5 * np.sin(2 * radius_rad)

    # multiply by gaussian weight, to account for "fraction of muon ring" which falls
    # within the pixel
    pred *= gauss

    # Now it would be the total light in an area S delimited by: two radii of the
    # ring, tangent to the sides of the pixel in question, and two circles concentric
    # with the ring, also tangent to the sides of the pixel.
    # A rough correction, assuming pixel is round, is introduced here:
    # [pi*(pixel_diameter/2)**2]/ S. Actually, for the large rings (relative to pixel
    # size) we are concerned with, a good enough approximation is the ratio between a
    # circle's area and that of the square whose side is equal to the circle's
    # diameter. In any case, since in the end we do a data-MC comparison of the muon
    # ring analysis outputs, it is not critical that this value is exact.

    if pix_type == PixelShape.HEXAGON:
        pred *= CIRCLE_HEXAGON_AREA_RATIO
    elif pix_type == PixelShape.SQUARE:
        pred *= CIRCLE_SQUARE_AREA_RATIO
    elif pix_type == PixelShape.CIRCLE:
        return pred

    return pred


def build_negative_log_likelihood(
    image,
    optics,
    geometry_tel_frame,
    mask,
    oversampling,
    min_lambda,
    max_lambda,
    spe_width,
    pedestal,
    hole_radius=0 * u.m,
    pix_type=PixelShape.HEXAGON,
):
    """Build a negative log likelihood function for muon-ring intensity.

    Convert the input geometry and optics to numerical values once and capture them in a
    closure so repeated evaluations do not need unit conversions.

    The likelihood is the gaussian approximation,
    i.e. the unnumbered equation on page 22 between (24) and (25), from [denaurois2009]_

    The logarithm of the likelihood is calculated analytically as far as possible
    and terms constant under differentation are discarded.

    Parameters
    ----------
    image : ndarray
        Observed integrated pixel charge in photoelectrons.
    optics : OpticsDescription
        Telescope optics supplying the reflective mirror area.
    geometry_tel_frame : CameraGeometry
        Camera pixel geometry expressed in the telescope frame.
    mask : ndarray of bool or None
        Mask selecting pixels in the fit. With None, use every pixel.
    oversampling : int
        Number of azimuthal samples per pixel width used for the model.
    min_lambda : astropy.units.Quantity
        Lower wavelength bound for the Cherenkov yield integral.
    max_lambda : astropy.units.Quantity
        Upper wavelength bound for the Cherenkov yield integral.
    spe_width : float
        Width of the single-photoelectron response in photoelectrons.
    pedestal : ndarray
        Pedestal charge standard deviations in photoelectrons, in the original camera
        pixel order.
    hole_radius : astropy.units.Quantity, optional
        Radius of the central reflector opening.
    pix_type : PixelShape, optional
        Pixel shape used for the prediction's area correction.
    """
    # get all the needed values and transform them into appropriate units
    mirror_area = optics.mirror_area.to_value(u.m**2)
    mirror_radius = np.sqrt(mirror_area / np.pi)

    # Use only a subset of pixels, indicated by mask:
    pixel_x = geometry_tel_frame.pix_x.to_value(u.rad)
    pixel_y = geometry_tel_frame.pix_y.to_value(u.rad)

    if mask is not None:
        pixel_x = pixel_x[mask]
        pixel_y = pixel_y[mask]
        image = image[mask]
        pedestal = pedestal[mask]

    pixel_diameter = geometry_tel_frame.pixel_width[0].to_value(u.rad)

    min_lambda = min_lambda.to_value(u.m)
    max_lambda = max_lambda.to_value(u.m)

    hole_radius_m = hole_radius.to_value(u.m)

    def negative_log_likelihood(
        impact_parameter,
        phi,
        center_x,
        center_y,
        radius,
        ring_width,
        optical_efficiency_muon,
    ):
        """
        Likelihood function to be called by minimizer

        Parameters
        ----------
        impact_parameter : float
            Distance of the muon impact point from the reflector center, in metres.
        phi : float
            Azimuthal phase of maximum ring light intensity, in radians.
        center_x : float
            Field-of-view longitude of the ring center, in radians.
        center_y : float
            Field-of-view latitude of the ring center, in radians.
        radius : float
            Angular radius of the ring, in radians.
        ring_width : float
            Standard deviation of the radial light profile, in radians.
        optical_efficiency_muon : float
            Dimensionless factor that scales the model prediction to the observed
            pixel charges.

        Returns
        -------
        float
            Sum of the approximate negative log likelihood across pixels.
        """
        # Generate model prediction
        prediction = image_prediction_no_units(
            mirror_radius_m=mirror_radius,
            hole_radius_m=hole_radius_m,
            impact_parameter_m=impact_parameter,
            phi_rad=phi,
            center_x_rad=center_x,
            center_y_rad=center_y,
            radius_rad=radius,
            ring_width_rad=ring_width,
            pixel_x_rad=pixel_x,
            pixel_y_rad=pixel_y,
            pixel_diameter_rad=pixel_diameter,
            oversampling=oversampling,
            min_lambda_m=min_lambda,
            max_lambda_m=max_lambda,
            pix_type=pix_type,
        )

        # scale prediction by optical efficiency of the telescope
        prediction *= optical_efficiency_muon

        return neg_log_likelihood_approx(image, prediction, spe_width, pedestal).sum()

    return negative_log_likelihood


def create_initial_guess(center_x, center_y, radius, telescope_description):
    geometry = telescope_description.camera.geometry
    optics = telescope_description.optics

    focal_length = optics.equivalent_focal_length.to_value(u.m)
    pixel_area = geometry.pix_area[0].to_value(u.m**2)
    pixel_radius = np.sqrt(pixel_area / np.pi) / focal_length

    mirror_radius = np.sqrt(optics.mirror_area.to_value(u.m**2) / np.pi)

    initial_guess = {}
    initial_guess["impact_parameter"] = mirror_radius / 2
    initial_guess["phi"] = 0
    initial_guess["radius"] = radius.to_value(u.rad)
    initial_guess["center_x"] = center_x.to_value(u.rad)
    initial_guess["center_y"] = center_y.to_value(u.rad)
    initial_guess["ring_width"] = 3 * pixel_radius
    initial_guess["optical_efficiency_muon"] = 0.1

    return initial_guess


class MuonIntensityFitter(TelescopeComponent):
    """
    Fit muon ring images with a theoretical model to estimate optical efficiency.

    The image prediction function is currently modeled after :cite:p:`chalmecalvet2013`.

    For more information, also see :cite:p:`muon-review`.

    Parameters
    ----------
    subarray
        Subarray supplying the camera geometry and optics for predicting the muon-ring
        signal in each pixel.
    **kwargs
        Component configuration and trait values. Pass ``config`` or ``parent`` to
        supply the configuration. For example, set ``hole_radius_m`` to specify the
        central obscuration used in the light-yield model.
    """

    spe_width = FloatTelescopeParameter(
        help="Width of a single photo electron distribution", default_value=0.5
    ).tag(config=True)

    min_lambda_m = FloatTelescopeParameter(
        help="Minimum wavelength for Cherenkov light in m", default_value=300e-9
    ).tag(config=True)

    max_lambda_m = FloatTelescopeParameter(
        help="Minimum wavelength for Cherenkov light in m", default_value=600e-9
    ).tag(config=True)

    hole_radius_m = FloatTelescopeParameter(
        help="The radius of the hole in the center of the primary mirror dish in meters."
        "The hole is not circular in shape; however, it can be well approximated as a circle with the same area."
        "It is defined with the flat-to-flat distance (LST: 1.51 m, MST: 1.2 m, SST: 0.78 m)."
        "We approximate the hexagonal hole with a circle that has the same surface area.",
        default_value=[
            ("type", "LST_*", 0.74),
            ("type", "MST_*", 0.59),
            ("type", "SST_1M_*", 0.38),
        ],
    ).tag(config=True)

    oversampling = IntTelescopeParameter(
        help="Oversampling for the line integration", default_value=3
    ).tag(config=True)

    def __init__(self, subarray: "SubarrayDescription", **kwargs: Any) -> None:
        if Minuit is None:
            raise OptionalDependencyMissing("iminuit") from None

        super().__init__(subarray=subarray, **kwargs)
        self._geometries_tel_frame = {
            tel_id: tel.camera.geometry.transform_to(TelescopeFrame)
            for tel_id, tel in subarray.tel.items()
        }

    def __call__(
        self,
        tel_id: int,
        center_x: u.Quantity,
        center_y: u.Quantity,
        radius: u.Quantity,
        image: np.ndarray,
        pedestal: np.ndarray,
        mask: NDArray[np.bool_] | None = None,
    ) -> MuonEfficiencyContainer:
        """
        Fit optical efficiency and ring width from a muon image.

        The fit keeps the supplied ring center and radius fixed and also fits the
        muon impact position. It supports single-mirror telescopes.

        Parameters
        ----------
        tel_id
            Telescope ID used to select its optics, geometry, and fit settings.
        center_x
            Initial guess for the ring center longitude in the telescope frame.
        center_y
            Initial guess for the ring center latitude in the telescope frame.
        radius
            Initial guess for the angular radius of the ring.
        image
            Integrated charge for each camera pixel.
        pedestal
            Pedestal standard deviation for each pixel, in the same units as image.
        mask
            Pixels to include in the fit. If None, use all pixels.

        Returns
        -------
        ctapipe.containers.MuonEfficiencyContainer
            Fitted optical efficiency, ring width, and impact position, together
            with the likelihood and fit validity and boundary flags.

        Raises
        ------
        NotImplementedError
            If the telescope does not have exactly one mirror.
        """
        telescope = self.subarray.tel[tel_id]
        if telescope.optics.n_mirrors != 1:
            raise NotImplementedError(
                "Currently only single mirror telescopes"
                f" are supported in {self.__class__.__name__}"
            )

        negative_log_likelihood = build_negative_log_likelihood(
            image=image,
            optics=telescope.optics,
            geometry_tel_frame=self._geometries_tel_frame[tel_id],
            mask=mask,
            oversampling=self.oversampling.tel[tel_id],
            min_lambda=self.min_lambda_m.tel[tel_id] * u.m,
            max_lambda=self.max_lambda_m.tel[tel_id] * u.m,
            spe_width=self.spe_width.tel[tel_id],
            pedestal=pedestal,
            hole_radius=self.hole_radius_m.tel[tel_id] * u.m,
            pix_type=telescope.camera.geometry.pix_type,
        )
        negative_log_likelihood.errordef = Minuit.LIKELIHOOD

        initial_guess = create_initial_guess(center_x, center_y, radius, telescope)

        # Create Minuit object with first guesses at parameters
        # strip away the units as Minuit does not like them

        minuit = Minuit(negative_log_likelihood, **initial_guess)

        minuit.print_level = 0

        minuit.errors["impact_parameter"] = 0.5
        minuit.errors["phi"] = np.deg2rad(0.5)
        minuit.errors["ring_width"] = 0.001 * radius.to_value(u.rad)
        minuit.errors["optical_efficiency_muon"] = 0.05

        minuit.limits["impact_parameter"] = (0, None)
        minuit.limits["phi"] = (-np.pi, np.pi)
        minuit.limits["ring_width"] = (0.0, None)
        minuit.limits["optical_efficiency_muon"] = (0.0, None)

        minuit.fixed["radius"] = True
        minuit.fixed["center_x"] = True
        minuit.fixed["center_y"] = True

        # Perform minimisation
        minuit.migrad()

        # Get fitted values
        result = minuit.values

        return MuonEfficiencyContainer(
            impact=result["impact_parameter"] * u.m,
            impact_x=result["impact_parameter"] * np.cos(result["phi"]) * u.m,
            impact_y=result["impact_parameter"] * np.sin(result["phi"]) * u.m,
            width=u.Quantity(np.rad2deg(result["ring_width"]), u.deg),
            optical_efficiency=result["optical_efficiency_muon"],
            is_valid=minuit.valid,
            parameters_at_limit=minuit.fmin.has_parameters_at_limit,
            likelihood_value=minuit.fval,
        )
