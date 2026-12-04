"""
Algorithms to select correct gain channel
"""

from abc import abstractmethod
from enum import IntEnum
from typing import override

import numpy as np
from numpy.typing import NDArray

from ctapipe.core import Component, traits

__all__ = [
    "GainChannel",
    "GainSelector",
    "ManualGainSelector",
    "ThresholdGainSelector",
]


class GainChannel(IntEnum):
    """
    Possible gain channels
    """

    HIGH = 0
    LOW = 1


class GainSelector(Component):
    """
    Base class for algorithms that decide on the gain channel to use
    """

    def __call__(self, waveforms: np.ndarray) -> np.ndarray:
        """
        Reduce the waveform to a single gain channel

        Parameters
        ----------
        waveforms
            Waveforms stored in a numpy array of shape
            (n_chan, n_pix, n_samples).

        Returns
        -------
        selected_gain_channel : ndarray
            Gain channel to use for each pixel
            Shape: n_pix
            Dtype: int8
        """
        if waveforms.ndim != 3:
            raise ValueError(
                f"Cannot handle waveform array of shape: {waveforms.shape}"
            )

        n_channels, n_pixels, _ = waveforms.shape
        if n_channels == 1:
            return np.zeros(n_pixels, dtype=np.int8)
        return self.select_channel(waveforms)

    @abstractmethod
    def select_channel(self, waveforms: np.ndarray) -> np.ndarray:
        """
        Abstract method to be defined by a GainSelector subclass.

        Call the relevant functions to decide on the gain channel used for
        each pixel.

        Parameters
        ----------
        waveforms
            Waveforms stored in a numpy array of shape
            (n_chan, n_pix, n_samples).

        Returns
        -------
        selected_gain_channel : ndarray
            Gain channel to use for each pixel
            Shape: n_pix
            Dtype: int8
        """


class ManualGainSelector(GainSelector):
    """
    Manually choose a gain channel.
    """

    channel = traits.CaselessStrEnum(
        ["HIGH", "LOW"], default_value="HIGH", help="Which gain channel to retain"
    ).tag(config=True)

    @override
    def select_channel(self, waveforms: np.ndarray) -> NDArray[np.integer]:
        n_pixels = waveforms.shape[1]
        return np.full(n_pixels, GainChannel[self.channel])


class ThresholdGainSelector(GainSelector):
    """
    Select gain channel according to a maximum threshold value.
    """

    threshold = traits.Float(
        default_value=4000,
        help="Threshold value in waveform sample units. If a waveform "
        "contains a sample above this threshold, use the low gain "
        "channel for that pixel.",
    ).tag(config=True)

    @override
    def select_channel(self, waveforms: np.ndarray) -> NDArray[np.integer]:
        return (waveforms[0] > self.threshold).any(axis=1).astype(np.int8)
