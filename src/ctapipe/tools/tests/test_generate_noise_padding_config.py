import pytest
from traitlets.config.loader import Config

from ctapipe.containers import EventType
from ctapipe.core import run_tool
from ctapipe.io import read_table
from ctapipe.tools.calculate_pixel_stats import PixelStatisticsCalculatorTool
from ctapipe.tools.generate_noise_padding_config import GenerateNoisePaddingConfigTool
from ctapipe.tools.process import ProcessorTool
from ctapipe.utils import get_dataset_path

# (NSB level, run ID) of the simulated file (sim_file)
SIM_PARAMS = (1, 1)

# Only LSTN-1 is available in simulations
TEST_NSB_CASES = [
    # (NSB level, run ID, expected_nsb_level)
    (
        1,
        1,
        {1: 0},
    ),  # input and reference pedestal contain the same NSB level -> no additional NSB
    (
        5,
        5,
        {1: 15},
    ),  # for NSB-only with 0.25*(dark NSB), input (5*dark NSB) and sim (dark NSB) -> add 16 NSB-only waveforms at 0.25 dark NSB, but the obtained value is 15, which very close.
]
CHUNK_SIZE = 100  # same number of events as ped_file


def _process_dl1_sim_pedestal(ped_file, tmp_path):

    dl1_path = tmp_path / f"{ped_file.stem}_dl1.h5"
    config = Config(
        {
            "EventSource": {
                "skip_calibration_events": False,
            },
            "EventTypeFilter": {
                "allowed_types": {EventType.SKY_PEDESTAL, EventType.PEDESTAL}
            },
            "CameraCalibrator": {
                "image_extractor_type": [("type", "*", "FixedWindowSum")],
            },
            "FixedWindowSum": {
                "window_width": 12,
                "window_shift": 6,
                "apply_integration_correction": False,
            },
        }
    )

    ret = run_tool(
        ProcessorTool(config=config),
        argv=[
            f"--input={ped_file}",
            f"--output={dl1_path}",
            "--write-images",
            "--no-write-parameters",
            "--overwrite",
        ],
    )

    assert ret == 0

    return dl1_path


def _calculate_pixel_stat(dl1_path, tmp_path, chunk_size):

    stats_path = tmp_path / f"{dl1_path.stem}_stats_chunk{chunk_size}.h5"
    config = Config(
        {
            "PixelStatisticsCalculatorTool": {
                "input_column_name": "image",
            },
            "PixelStatisticsCalculator": {
                "stats_aggregator_type": [
                    ("type", "*", "PlainAggregator"),
                ],
            },
            "SizeChunking": {
                "chunk_size": chunk_size,
            },
        }
    )

    ret = run_tool(
        PixelStatisticsCalculatorTool(config=config),
        argv=[f"--input_url={dl1_path}", f"--output_path={stats_path}", "--overwrite"],
    )

    assert ret == 0

    return stats_path


@pytest.fixture(scope="module")
def precomputed_stats(tmp_path_factory):
    """Create DL1 file and run pixel stats once per module."""
    tmp_dir = tmp_path_factory.mktemp("nsb_prep")
    stats = {}
    for insb_lvl, run, _ in TEST_NSB_CASES:
        ped_file = get_dataset_path(
            f"nsb-padding/pedestals_run00000{run}_za00deg_azm000deg_North_LSTN-01_7.0.1_nsb-{insb_lvl}x.simtel.zst"
        )
        ped_dl1 = _process_dl1_sim_pedestal(ped_file, tmp_dir)
        stats[insb_lvl] = _calculate_pixel_stat(ped_dl1, tmp_dir, CHUNK_SIZE)

    return stats


@pytest.fixture
def base_config():
    """Return a fresh Config object for each test."""
    return Config(
        {
            "GenerateNoisePaddingConfigTool": {
                "quantile_threshold": 0.9,
                "min_npixels_valid": 1000,
                "min_nped_events": CHUNK_SIZE,
                "image_extractor_type": "FixedWindowSum",
            },
            "FixedWindowSum": {
                "window_width": 12,
                "window_shift": 6,
                "apply_integration_correction": False,
            },
        }
    )


@pytest.mark.parametrize(
    ("insb_lvl", "expected"),
    [(lvl, exp) for lvl, _, exp in TEST_NSB_CASES],
)
def test_generate_noise_padding_config(
    tmp_path, precomputed_stats, base_config, insb_lvl, expected
):
    """Run GenerateNoisePaddingConfigTool and validate its output."""
    nsb_file = get_dataset_path(
        "nsb-padding/pedestals_nsb_only_run000007_za00deg_azm000deg_North_LSTN-01_7.0.1_nsb-0p25x-only.simtel.zst"
    )
    sim_file = get_dataset_path(
        f"nsb-padding/pedestals_run00000{SIM_PARAMS[1]}_za00deg_azm000deg_North_LSTN-01_7.0.1_nsb-{SIM_PARAMS[0]}x.simtel.zst"
    )
    output_path = tmp_path / "nsb_params.h5"

    ret = run_tool(
        GenerateNoisePaddingConfigTool(config=base_config),
        argv=[
            f"--input-file={precomputed_stats[insb_lvl]}",
            f"--nsb-file={nsb_file}",
            f"--sim-file={sim_file}",
            f"--output={output_path}",
            "--overwrite",
        ],
    )
    assert ret == 0
    assert output_path.exists()

    for tel_id in expected.keys():
        nsb_tab = read_table(
            output_path,
            path=f"/dl1/monitoring/nsb/tel_{tel_id:03d}",
        )
        assert {"exact_nsb_level", "nsb_level", "is_valid"}.issubset(nsb_tab.colnames)
        # The test files contain 100 events and the chunk size is also 100
        assert len(nsb_tab) == 1
        assert nsb_tab["is_valid"].all()
        assert (nsb_tab["nsb_level"] == expected[tel_id]).all()
