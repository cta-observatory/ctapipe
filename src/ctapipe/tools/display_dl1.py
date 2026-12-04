"""
Calibrate dl0 data to dl1, and plot the photoelectron images.
"""

from contextlib import ExitStack
from copy import copy
from typing import TYPE_CHECKING, Any, override

from traitlets.config import Config

from ctapipe.containers import SubarrayEventContainer

from ..calib import CameraCalibrator
from ..core import Component, QualityQuery, Tool
from ..core.tool import ToolConfigurationError
from ..core.traits import Bool, Int, Path, classes_with_traits, flag
from ..exceptions import InputMissing, OptionalDependencyMissing
from ..image.extractor import ImageExtractor
from ..io import EventSource
from ..io.datalevels import DataLevel
from ..utils import get_dataset_path
from ..visualization import CameraDisplay

if TYPE_CHECKING:
    from ctapipe.instrument.subarray import SubarrayDescription

__all__ = ["ImagePlotter", "DisplayDL1Calib"]


class ImagePlotter(Component):
    """Plotter for camera images

    Parameters
    ----------
    subarray
        Subarray supplying the camera geometry for each telescope's charge and
        pulse-time displays.
    config
        Configuration to use when no parent is provided.
    parent
        Parent from which to inherit configuration and logging.
        Mutually exclusive with ``config``.
    **kwargs
        Trait values that override the configuration. Set ``output_path`` to write a PDF
        of the camera displays.
    """

    display = Bool(
        True, help="Display the photoelectron images on-screen as they are produced."
    ).tag(config=True)

    output_path = Path(
        directory_ok=False,
        allow_none=True,
        default_value=None,
        help=(
            "Output path for the pdf containing all the images."
            " Set to None for no saved output."
        ),
    ).tag(config=True)

    def __init__(
        self,
        subarray: "SubarrayDescription",
        config: Config | None = None,
        parent: Component | Tool | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Plotter for camera images.

        Parameters
        ----------
        subarray
            Subarray supplying camera geometries for the telescope images.
        config
            Configuration specified by config file or cmdline arguments.
            Used to set traitlet values.
            Set to None if no configuration to pass.
        parent
            Parent supplying configuration and logging. Mutually exclusive with
            ``config``.
        **kwargs
            Trait values that override the configuration.
        """
        super().__init__(config=config, parent=parent, **kwargs)
        self._current_tel = None
        self.c_intensity = None
        self.c_peak_time = None
        self.cb_intensity = None
        self.cb_peak_time = None
        self.pdf = None
        self.closed = False
        self.subarray = subarray
        self._exit_stack = ExitStack()

        self._init_figure()

    def _init_figure(self):
        try:
            from matplotlib import pyplot as plt
            from matplotlib.backends.backend_pdf import PdfPages
        except ModuleNotFoundError:
            raise OptionalDependencyMissing("matplotlib") from None

        self.fig = plt.figure(figsize=(16, 7), layout="constrained")
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        self.ax_intensity = self.fig.add_subplot(1, 2, 1)
        self.ax_peak_time = self.fig.add_subplot(1, 2, 2)
        if self.output_path:
            self.log.info(f"Creating PDF: {self.output_path}")
            self.pdf = self._exit_stack.enter_context(PdfPages(self.output_path))

    def _on_close(self, event):
        self.closed = True

    def plot(self, event: SubarrayEventContainer, tel_id: int) -> None:
        """Update plot with new event data.

        Parameters
        ----------
        event
            Event containing the telescope's DL1 charge and pulse-time images.
        tel_id
            Telescope ID whose camera display to update.
        """
        from matplotlib import pyplot as plt

        image = event.tel[tel_id].dl1.image
        peak_time = event.tel[tel_id].dl1.peak_time

        if self._current_tel != tel_id:
            self._current_tel = tel_id

            self.ax_intensity.cla()
            self.ax_peak_time.cla()

            # Redraw camera
            geom = self.subarray.tel[tel_id].camera.geometry
            image_cmap = copy(plt.get_cmap("inferno"))
            image_cmap.set_bad("gray")
            self.c_intensity = CameraDisplay(
                geom, ax=self.ax_intensity, cmap=image_cmap
            )

            time_cmap = copy(plt.get_cmap("RdBu_r"))
            time_cmap.set_under("gray")
            time_cmap.set_over("gray")
            time_cmap.set_bad("gray")
            self.c_peak_time = CameraDisplay(geom, ax=self.ax_peak_time, cmap=time_cmap)

            for d in (self.c_intensity, self.c_peak_time):
                d.pixels.set_rasterized(True)

            if not self.cb_intensity:
                self.c_intensity.add_colorbar(
                    ax=self.ax_intensity, label="Intensity (p.e.)"
                )
                self.cb_intensity = self.c_intensity.colorbar
            else:
                self.c_intensity.colorbar = self.cb_intensity
                self.c_intensity.update()
            if not self.cb_peak_time:
                self.c_peak_time.add_colorbar(
                    ax=self.ax_peak_time, label="Pulse Time (ns)"
                )
                self.cb_peak_time = self.c_peak_time.colorbar
            else:
                self.c_peak_time.colorbar = self.cb_peak_time
                self.c_peak_time.update()

        self.c_intensity.image = image
        self.c_peak_time.image = peak_time

        # center around brightes pixel, show 10ns total
        t_chargemax = peak_time[image.argmax()]
        self.c_peak_time.set_limits_minmax(t_chargemax - 5, t_chargemax + 5)

        self.fig.suptitle(
            "event_index={}  event_id={}  tel_id={}".format(
                event.count, event.index.event_id, tel_id
            )
        )

        if self.display:
            plt.pause(0.001)

        if self.pdf is not None:
            self.pdf.savefig(self.fig, dpi=200)

    def __enter__(self):
        self._exit_stack.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return self._exit_stack.__exit__(exc_type, exc_value, traceback)

    def finish(self) -> None:
        """Close the output PDF if one has been opened."""
        if self.pdf is not None:
            self.log.info("Closing PDF")
            self.pdf.close()


class DisplayDL1Calib(Tool):
    """Display pixel charge and pulse time for selected DL1 telescope events.

    Read existing DL1 images or extract them from waveforms when needed.
    Inspect the plots on screen or save them to a PDF.

    Parameters
    ----------
    **kwargs
        Configuration and trait overrides passed to `ctapipe.core.Tool`.
    """

    name = "ctapipe-display-dl1"
    description = __doc__

    telescope = Int(
        None,
        allow_none=True,
        help="Telescope to view. Set to None to display all telescopes.",
    ).tag(config=True)

    aliases = {
        ("i", "input"): "EventSource.input_url",
        ("m", "max-events"): "EventSource.max_events",
        ("t", "telescope"): "DisplayDL1Calib.telescope",
        ("o", "output"): "ImagePlotter.output_path",
    }
    flags = flag(
        "display",
        "ImagePlotter.display",
        "Display the photo-electron images on-screen as they are produced.",
    )

    classes = [EventSource, ImagePlotter] + classes_with_traits(ImageExtractor)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.config.EventSource.input_url = get_dataset_path(
            "gamma_test_large.simtel.gz"
        )
        self.eventsource = None
        self.calibrator = None
        self.plotter = None

    @override
    def setup(self) -> None:
        try:
            self.eventsource = self.enter_context(EventSource(parent=self))
        except InputMissing:
            self.log.critical(
                "Specifying EventSource.input_url is required (via -i, --input or a config file)."
            )
            self.exit(1)

        self.quality_query = QualityQuery(parent=self)

        compatible_datalevels = [DataLevel.R1, DataLevel.DL0, DataLevel.DL1_IMAGES]

        if not self.eventsource.has_any_datalevel(compatible_datalevels):
            raise ToolConfigurationError(
                "The input file contains no pixelwise information. "
                "Images can not be constructed."
            )
        subarray = self.eventsource.subarray

        self.calibrator = CameraCalibrator(parent=self, subarray=subarray)
        self.plotter = self.enter_context(ImagePlotter(parent=self, subarray=subarray))

    @override
    def start(self) -> None:
        for event in self.eventsource:
            if self.eventsource.has_any_datalevel((DataLevel.R1, DataLevel.DL0)):
                self.calibrator(event)

            tels = event.tel.keys()
            if self.telescope:
                if self.telescope not in tels:
                    continue

                tels = [self.telescope]

            for tel_id in tels:
                if all(self.quality_query(dl1=event.tel[tel_id].dl1)):
                    self.plotter.plot(event, tel_id)
                    if self.plotter.display and self.plotter.closed:
                        self.log.info(
                            "Display window closed, stopping event processing"
                        )
                        return

    @override
    def finish(self) -> None:
        self.plotter.finish()


def main():
    exe = DisplayDL1Calib()
    exe.run()
