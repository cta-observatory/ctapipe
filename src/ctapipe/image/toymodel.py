# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Utilities to generate toymodel (fake) reconstruction inputs for testing purposes.

Examples
--------

.. code-block:: python

    >>> from ctapipe.instrument import CameraGeometry
    >>> geom = CameraGeometry.make_rectangular(20, 20)
    >>> showermodel = Gaussian(
    ...    x=0.25 * u.m, y=0.0 * u.m,
    ...    length=0.1 * u.m, width=0.02 * u.m,
    ...    psi='40d'
    ... )
    >>> image, signal, noise = showermodel.generate_image(geom, intensity=1000)
    >>> print(image.shape)
    (400,)
"""

from abc import ABCMeta, abstractmethod
from typing import Self

import astropy.units as u
import numpy as np
from astropy.coordinates import Angle
from numpy.random import default_rng
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.ndimage import convolve1d
from scipy.special import ellipe
from scipy.stats import multivariate_normal, norm, skewnorm

from ctapipe.calib.camera.gainselection import GainChannel
from ctapipe.image.hillas import camera_to_shower_coordinates
from ctapipe.instrument.camera.geometry import CameraGeometry
from ctapipe.instrument.camera.readout import CameraReadout
from ctapipe.utils import linalg

__all__ = [
    "WaveformModel",
    "Gaussian",
    "SkewedGaussian",
    "ImageModel",
    "obtain_time_image",
]


TOYMODEL_RNG = default_rng(0)
VALID_GAIN_CHANNEL = {"HIGH", "LOW", "ALL"}


def obtain_time_image(
    x: u.Quantity,
    y: u.Quantity,
    centroid_x: u.Quantity,
    centroid_y: u.Quantity,
    psi: Angle | u.Quantity | str | ArrayLike,
    time_gradient: u.Quantity,
    time_intercept: u.Quantity,
) -> float | np.ndarray:
    """Generate a pulse time image for a simulated shower.

    Assumes the time development occurs only along the longitudinal (major) axis of the
    shower, and scales
    linearly with distance along the axis.

    Parameters
    ----------
    x
        X camera coordinate to evaluate the time at.
        Usually the array of pixel X positions
        Use units of length.
    y
        Y camera coordinate to evaluate the time at.
        Usually the array of pixel Y positions
        Use units of length.
    centroid_x
        X camera coordinate for the centroid of the shower
        Use units of length.
    centroid_y
        Y camera coordinate for the centroid of the shower
        Use units of length.
    psi
        rotation angle about the centroid (0=x-axis)
    time_gradient
        Rate at which the time changes with distance along the shower axis
        Use units of time per angle.
    time_intercept
        Pulse time at the shower centroid

    Returns
    -------
    float or ndarray
        Pulse time in nanoseconds at (x, y)

    """
    unit = x.unit
    x = x.to_value(unit)
    y = y.to_value(unit)
    centroid_x = centroid_x.to_value(unit)
    centroid_y = centroid_y.to_value(unit)
    psi = psi.to_value(u.rad)
    time_gradient = time_gradient.to_value(u.ns / unit)
    time_intercept = time_intercept.to_value(u.ns)

    longitudinal, _ = camera_to_shower_coordinates(x, y, centroid_x, centroid_y, psi)
    return longitudinal * time_gradient + time_intercept


class WaveformModel:
    """Generate toy pixel waveforms from a camera's reference pulses.

    Place each pixel's charge at the requested arrival time, convolve with
    the reference pulse for each gain channel, and sample at the camera
    readout rate. Use this model to test image extraction. It omits electronic
    noise and the photosensor's excess noise factor, so it cannot estimate
    camera charge resolution.

    Parameters
    ----------
    reference_pulse
        Reference pulse samples with shape (n_channels, n_samples).
    reference_pulse_sample_width
        Duration of one reference pulse sample.
    sample_width
        Duration of one sample in the generated waveform.
    """

    @u.quantity_input(reference_pulse_sample_width=u.ns, sample_width=u.ns)
    def __init__(
        self,
        reference_pulse: np.ndarray,
        reference_pulse_sample_width: u.Quantity,
        sample_width: u.Quantity,
    ) -> None:
        self.n_channels = reference_pulse.shape[-2]
        self.upsampling = 10
        reference_pulse_sample_width = reference_pulse_sample_width.to_value(u.ns)
        sample_width_ns = sample_width.to_value(u.ns)
        ref_max_sample = reference_pulse[0].size * reference_pulse_sample_width
        reference_pulse_x = np.arange(0, ref_max_sample, reference_pulse_sample_width)
        self.ref_width_ns = sample_width_ns / self.upsampling
        self.ref_interp_x = np.arange(0, reference_pulse_x.max(), self.ref_width_ns)
        self.ref_interp_y = np.zeros((self.n_channels, self.ref_interp_x.size))
        for channel in range(self.n_channels):
            self.ref_interp_y[channel] = np.interp(
                self.ref_interp_x, reference_pulse_x, reference_pulse[channel]
            )
        self.ref_interp_y = (
            self.ref_interp_y.T / (self.ref_interp_y.sum(-1) * self.ref_width_ns)
        ).T
        self.origin = self.ref_interp_y.argmax(-1) - self.ref_interp_y[0].size // 2

    def get_waveform(
        self, charge: np.ndarray, time: np.ndarray, n_samples: int
    ) -> np.ndarray:
        """Obtain the waveform toy model.

        Parameters
        ----------
        charge
            Amount of charge in each pixel
            Shape: (n_pixels)
        time
            The signal time in the waveform in nanoseconds
            Shape: (n_pixels)
        n_samples
            Number of samples in the waveform

        Returns
        -------
        waveform : ndarray
            Toy model waveform
            Shape (n_channels, n_pixels, n_samples)

        """
        n_pixels = charge.size
        n_upsampled_samples = n_samples * self.upsampling
        readout = np.zeros((n_pixels, n_upsampled_samples))

        sample = (time / self.ref_width_ns).astype(np.int64)
        outofrange = (sample < 0) | (sample >= n_upsampled_samples)
        sample[outofrange] = 0
        charge[outofrange] = 0
        readout[np.arange(n_pixels), sample] = charge
        convolved = np.zeros((self.n_channels, n_pixels, n_upsampled_samples))
        for channel in range(self.n_channels):
            convolved[channel] = convolve1d(
                readout,
                self.ref_interp_y[channel],
                mode="constant",
                origin=self.origin[channel],
            )
        sampled = (
            convolved.reshape(
                (
                    self.n_channels,
                    n_pixels,
                    convolved.shape[-1] // self.upsampling,
                    self.upsampling,
                )
            ).sum(-1)
            * self.ref_width_ns  # Waveform units: p.e.
        )
        return sampled

    @classmethod
    def from_camera_readout(
        cls, readout: CameraReadout, gain_channel: str = "ALL"
    ) -> Self:
        """Create class from a `ctapipe.instrument.CameraReadout`.

        Parameters
        ----------
        readout
            Camera readout supplying the reference pulse shapes, reference pulse
            sample width, and waveform sampling rate.
        gain_channel
            The reference pulse gain channel to use.
            Choose between 'HIGH', 'LOW' and 'ALL'.

        Returns
        -------
        WaveformModel

        """
        if gain_channel not in VALID_GAIN_CHANNEL:
            raise ValueError(f"gain_channel must be one of {VALID_GAIN_CHANNEL}")

        ref_pulse_shape = readout.reference_pulse_shape
        if gain_channel != "ALL":
            ref_pulse_shape = ref_pulse_shape[np.newaxis, GainChannel[gain_channel]]

        return cls(
            ref_pulse_shape,
            readout.reference_pulse_sample_width,
            (1 / readout.sampling_rate).to(u.ns),
        )


class ImageModel(metaclass=ABCMeta):
    """Base class for generating toy shower images on a camera geometry.

    Subclasses provide a spatial probability density. The model scales it
    by the pixel area and expected total signal, then can draw Poisson signal
    and night-sky background to make a randomized DL1 image.
    """

    @abstractmethod
    def pdf(self, x: u.Quantity, y: u.Quantity) -> u.Quantity:
        """Probability density function.

        Parameters
        ----------
        x
            Camera-plane x coordinates of the evaluation points.
        y
            Camera-plane y coordinates of the corresponding points, with units
            compatible with x.
        """

    def generate_image(
        self,
        camera: CameraGeometry,
        intensity: float = 50,
        nsb_level_pe: float = 20,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate a randomized DL1 shower image.

        For the signal, poisson random numbers are drawn from
        the expected signal distribution for each pixel.
        For the background, for each pixel a poisson random number
        if drawn with mean ``nsb_level_pe``.

        Parameters
        ----------
        camera
            camera geometry object
        intensity
            Total expected signal in photoelectrons before sampling.
        nsb_level_pe
            Mean night-sky background in photoelectrons per pixel.
        rng
            Generator for the Poisson draws of signal and background. With None,
            use the module's default generator.

        Returns
        -------
        image: array with length n_pixels containing the image
        signal: only the signal part of image
        noise: only the noise part of image

        """
        if rng is None:
            rng = TOYMODEL_RNG

        expected_signal = self.expected_signal(camera, intensity)

        signal = rng.poisson(expected_signal)
        noise = rng.poisson(nsb_level_pe, size=signal.shape)
        image = (signal + noise) - np.mean(noise)

        return image, signal, noise

    def expected_signal(self, camera: CameraGeometry, intensity: float) -> np.ndarray:
        """Expected signal in each pixel for the given camera and total intensity.

        Parameters
        ----------
        camera
            camera geometry object
        intensity
            Total number of expected photo electrons

        Returns
        -------
        image: array with length n_pixels containing the image

        """
        pdf = self.pdf(camera.pix_x, camera.pix_y)
        return (pdf * intensity * camera.pix_area).to_value(u.one)


class Gaussian(ImageModel):
    """Model a shower image as an elliptical Gaussian in two dimensions.

    Use the model to predict the charge pattern on a camera or generate
    toy images for analysis and reconstruction tests.

    Parameters
    ----------
    x
        First coordinate of the centroid in the camera or telescope frame.
    y
        Second coordinate of the centroid, in units compatible with ``x``.
    length
        Standard deviation along the major axis, in units compatible with ``x``.
    width
        Standard deviation along the minor axis, in units compatible with ``x``.
    psi
        Orientation of the major axis. Zero aligns it with the x axis.
    """

    def __init__(
        self,
        x: u.Quantity,
        y: u.Quantity,
        length: u.Quantity,
        width: u.Quantity,
        psi: u.Quantity | str,
    ) -> None:
        self.unit = x.unit
        self.x = x
        self.y = y
        self.width = width
        self.length = length
        self.psi = psi

        aligned_covariance = np.array(
            [
                [self.length.to_value(self.unit) ** 2, 0],
                [0, self.width.to_value(self.unit) ** 2],
            ]
        )
        # rotate by psi angle: C' = R C R+
        rotation = linalg.rotation_matrix_2d(self.psi)
        rotated_covariance = rotation @ aligned_covariance @ rotation.T
        self.dist = multivariate_normal(
            mean=u.Quantity([self.x, self.y]).to_value(self.unit),
            cov=rotated_covariance,
        )

    def pdf(self, x: u.Quantity, y: u.Quantity) -> u.Quantity:
        """2d probability for photon electrons in the camera plane

        Parameters
        ----------
        x
            Camera-plane x coordinates of the evaluation points.
        y
            Camera-plane y coordinates of the corresponding points, with units
            compatible with x.
        """
        X = np.column_stack([x.to_value(self.unit), y.to_value(self.unit)])
        return u.Quantity(
            self.dist.pdf(X),
            unit=1 / self.unit**2,
            copy=False,
        )


class SkewedGaussian(ImageModel):
    """A shower image that has a skewness along the major axis.

    Parameters
    ----------
    x
        Image centroid x coordinate in the camera plane.
    y
        Image centroid y coordinate in the camera plane, with units compatible with x.
    length
        Standard deviation along the major axis.
    width
        Standard deviation along the minor axis.
    psi
        Angle of the major axis measured from the x-axis.
    skewness
        Dimensionless skewness along the major axis. Zero gives a symmetric image.
    """

    def __init__(
        self,
        x: u.Quantity,
        y: u.Quantity,
        length: u.Quantity,
        width: u.Quantity,
        psi: u.Quantity,
        skewness: float,
    ) -> None:
        """Create 2D skewed Gaussian model for a shower image in a camera.

        Skewness is only applied along the main shower axis.
        See https://en.wikipedia.org/wiki/Skew_normal_distribution and
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skewnorm.html
        for details.

        Parameters
        ----------
        x
            Centroid x coordinate in the camera plane.
        y
            Centroid y coordinate in the camera plane, in units compatible with x.
        length
            Standard deviation along the shower's major axis.
        width
            Standard deviation along the shower's minor axis.
        psi
            Orientation of the major axis about the centroid, measured from the x-axis.
        skewness
            Dimensionless skewness along the major axis. Zero gives a symmetric profile.

        """
        self.unit = x.unit
        self.x = x
        self.y = y
        self.width = width
        self.length = length
        self.psi = psi
        self.skewness = skewness

        a, loc, scale = self._moments_to_parameters()
        self.long_dist = skewnorm(a=a, loc=loc, scale=scale)
        self.trans_dist = norm(loc=0, scale=self.width.to_value(self.unit))
        self.rotation = linalg.rotation_matrix_2d(-self.psi)
        self.mu = u.Quantity([self.x, self.y]).to_value(self.unit)

    def _moments_to_parameters(self):
        """Returns loc and scale from mean, std and skewnewss."""
        # see https://en.wikipedia.org/wiki/Skew_normal_distribution#Estimation
        skew23 = np.abs(self.skewness) ** (2 / 3)
        delta = np.sign(self.skewness) * np.sqrt(
            (np.pi / 2 * skew23) / (skew23 + (0.5 * (4 - np.pi)) ** (2 / 3))
        )
        a = delta / np.sqrt(1 - delta**2)
        scale = self.length.to_value(self.unit) / np.sqrt(1 - 2 * delta**2 / np.pi)
        loc = -scale * delta * np.sqrt(2 / np.pi)
        return a, loc, scale

    def pdf(self, x: u.Quantity, y: u.Quantity) -> u.Quantity:
        """2d probability for photon electrons in the camera plane.

        Parameters
        ----------
        x
            Camera-plane x coordinates of the evaluation points.
        y
            Camera-plane y coordinates of the corresponding points, with units
            compatible with x.
        """
        pos = np.column_stack([x.to_value(self.unit), y.to_value(self.unit)])
        long, trans = self.rotation @ (pos - self.mu).T
        return u.Quantity(
            self.trans_dist.pdf(trans) * self.long_dist.pdf(long),
            unit=1 / self.unit**2,
            copy=False,
        )


class RingGaussian(ImageModel):
    """A shower image consisting of a ring with gaussian radial profile.

    Simplified model for a muon ring, optionally with asymmetry based on the muon impact.

    Parameters
    ----------
    x : u.Quantity
        x-coordinate of the ring center
    y : u.Quantity
        y-coordinate of the ring center
    radius : u.Quantity
        ring radius
    sigma : u.Quantity
        std. dev. along the radial axis, i.e. the width of point spread function
    rho : float
        Ratio of the muon impact parameter to the mirror radius. A value of
        0 means a homogeneously illuminated ring, values > 1 result in only
        partially illuminated rings.
    phi0 : u.Quantity[angle]
        Position angle of the muon impact on the mirror.
    """

    def __init__(
        self,
        x,
        y,
        radius,
        sigma,
        rho=0.0,
        phi0=0 * u.deg,
    ):
        self.unit = x.unit
        self.x = x
        self.y = y
        self.sigma = sigma
        self.radius = radius
        self.r_dist = norm(
            self.radius.to_value(self.unit), self.sigma.to_value(self.unit)
        )
        self.rho = rho
        self.phi0 = phi0.to(u.rad)

        if rho >= 1:
            self.phi_max = np.arcsin(1 / self.rho)
            integral, _ = quad(self._inner_term, 0, self.phi_max)
            self.norm = 1.0 / (2.0 * integral)
        else:
            self.norm = 0.25 / ellipe(self.rho**2)

    def pdf(self, x, y):
        """2d probability for photon electrons in the camera plane.

        Parameters
        ----------
        x : astropy.units.Quantity
            Camera-plane x coordinates of the evaluation points.
        y : astropy.units.Quantity
            Camera-plane y coordinates of the corresponding points, with units
            compatible with x.
        """
        dx = (x - self.x).to_value(self.unit)
        dy = (y - self.y).to_value(self.unit)
        r = np.sqrt(dx**2 + dy**2)
        phi = np.arctan2(dy, dx)
        return u.Quantity(
            self.r_dist.pdf(r) * self._pdf_phi(phi), unit=1 / self.unit**2, copy=False
        )

    def _inner_term(self, phi):
        return np.sqrt(1 - self.rho**2 * np.sin(phi) ** 2)

    def _pdf_phi(self, phi):
        phi = phi + self.phi0.to_value(u.rad)
        if self.rho >= 1:
            mask = np.abs(phi) < self.phi_max
            pdf = np.zeros(phi.shape)
            pdf[mask] = self._inner_term(phi[mask])
            return self.norm * pdf
        else:
            return self.norm * (self._inner_term(phi) + self.rho * np.cos(phi))
