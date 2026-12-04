"""
Methods to interpolate broken pixels
"""

from abc import ABCMeta, abstractmethod

import numpy as np

from ..core import TelescopeComponent

__all__ = [
    "InvalidPixelHandler",
    "NeighborAverage",
]


class InvalidPixelHandler(TelescopeComponent, metaclass=ABCMeta):
    """
    An abstract base class for algorithms treating invalid pixel data in images
    """

    @abstractmethod
    def __call__(
        self,
        tel_id: int,
        image: np.ndarray,
        peak_time: np.ndarray,
        pixel_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Handle invalid (broken, high noise, ...) pixels.

        E.g. replace by average over neighbors, see `NeighborAverage`).

        Parameters
        ----------
        tel_id
            telescope id
        image
            Array of pixel image values
        peak_time
            Array of pixel peak_time values
        pixel_mask
            Boolean mask of the pixels to be interpolated
            Shape: (n_channels, n_pixels), matching the image channels.
            For gain-selected images, use a gain-selected mask of shape (1, n_pixels).

        Returns
        -------
        image : np.ndarray
            Image with interpolated values
        peak_time : np.ndarray
            peak_time with interpolated values
        """


class NeighborAverage(InvalidPixelHandler):
    """Replace invalid image pixels with the mean of their valid neighbors.

    Apply the camera's pixel adjacency separately for each gain channel.
    The handler updates the charge and, when supplied, the peak time in place.
    It fills pixels that have no valid neighbors with zeros.
    """

    def __call__(
        self,
        tel_id: int,
        image: np.ndarray,
        peak_time: np.ndarray,
        pixel_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate pixels in dl1 images and peak_times

        Pixels to be interpolated are replaced by the average value of their neighbors.

        Pixels where no valid neighbors are available are filled with zeros.

        Parameters
        ----------
        tel_id
            telescope id
        image
            Array of pixel image values
        peak_time
            Array of pixel peak_time values
        pixel_mask
            Boolean mask of the pixels to be interpolated
            Shape: (n_channels, n_pixels), matching the image channels.
            For gain-selected images, use a gain-selected mask of shape (1, n_pixels).

        Returns
        -------
        image : np.ndarray
            Image with interpolated values
        peak_time : np.ndarray
            peak_time with interpolated values
        """
        geometry = self.subarray.tel[tel_id].camera.geometry

        n_interpolated = np.count_nonzero(pixel_mask, axis=-1, keepdims=True)
        if (n_interpolated == 0).all():
            return image, peak_time

        input_1d = image.ndim == 1
        image = np.atleast_2d(image)

        if peak_time is not None:
            peak_time = np.atleast_2d(peak_time)

        n_channels = image.shape[0]
        for channel in range(n_channels):
            if n_interpolated[channel] == 0:
                continue
            # exclude to-be-interpolated pixels from neighbors
            neighbors = (
                geometry.neighbor_matrix[pixel_mask[channel]] & ~pixel_mask[channel]
            )

            index, neighbor = np.nonzero(neighbors)

            count = np.zeros(n_interpolated[channel], dtype=int)
            np.add.at(count, index, 1)
            valid = count > 0

            # calculate average of image
            image_sum = np.zeros(n_interpolated[channel], dtype=image.dtype)
            np.add.at(image_sum, index, image[channel, neighbor])
            np.divide(image_sum, count, out=image_sum, where=valid)
            image[channel, pixel_mask[channel]] = image_sum

            # if given, also calculate average of peak_time
            if peak_time is not None:
                peak_time_sum = np.zeros(n_interpolated[channel], dtype=peak_time.dtype)
                np.add.at(peak_time_sum, index, peak_time[channel, neighbor])
                np.divide(peak_time_sum, count, out=peak_time_sum, where=valid)
                peak_time[channel, pixel_mask[channel]] = peak_time_sum

        if input_1d:
            image = image[0]
            if peak_time is not None:
                peak_time = peak_time[0]

        return image, peak_time
