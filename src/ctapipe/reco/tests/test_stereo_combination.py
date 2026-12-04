import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table
from numpy.testing import assert_allclose, assert_array_equal

from ctapipe.containers import (
    HillasParametersContainer,
    ImageParametersContainer,
    LeakageContainer,
    ParticleClassificationContainer,
    ReconstructedEnergyContainer,
    ReconstructedGeometryContainer,
    ReconstructedShowerContainer,
    SubarrayEventContainer,
    TelescopeDL1Container,
    TelescopeDL2Container,
)
from ctapipe.reco.reconstructor import ReconstructionProperty
from ctapipe.reco.stereo_combination import StereoMeanCombiner


@pytest.fixture(scope="module")
def mono_table():
    """
    Dummy table of telescope events with a
    prediction and weights.
    """
    return Table(
        {
            "obs_id": [1, 1, 1, 1, 1, 2],
            "event_id": [1, 1, 1, 2, 2, 1],
            "tel_id": [1, 2, 3, 5, 7, 1],
            "hillas_intensity": [1, 2, 0, 1, 5, 9],
            "hillas_width": [0.1, 0.2, 0.1, 0.1, 0.2, 0.1] * u.deg,
            "hillas_length": 3 * ([0.1, 0.2, 0.1, 0.1, 0.2, 0.1] * u.deg),
            "leakage_intensity_width_2": [0.0, 0.1, 0.0, 0.2, 0.05, 0.3],
            "dummy_tel_energy": [1, 10, 4, 0.5, 0.7, 1] * u.TeV,
            "dummy_tel_is_valid": [
                True,
                True,
                True,
                True,
                False,
                False,
            ],
            "classifier_tel_prediction": [1, 0, 0.5, 0, 0.6, 1],
            "classifier_tel_is_valid": [
                True,
                True,
                False,
                True,
                True,
                True,
            ],
            "disp_tel_alt": [58.5, 58, 62.5, 72, 74.5, 81] * u.deg,
            "disp_tel_az": [12.5, 15, 13, 21, 20, 14.5] * u.deg,
            "disp_tel_is_valid": [
                True,
                False,
                True,
                True,
                True,
                True,
            ],
        }
    )


@pytest.mark.parametrize(
    "weights",
    [
        "aspect-weighted-intensity",
        "containment-weighted-intensity",
        "intensity",
        "none",
    ],
)
def test_predict_mean_energy(weights, mono_table):
    combine = StereoMeanCombiner(
        prefix="dummy",
        property=ReconstructionProperty.ENERGY,
        weights=weights,
    )
    stereo = combine.predict_table(mono_table)
    assert stereo.colnames == [
        "obs_id",
        "event_id",
        "dummy_energy",
        "dummy_energy_uncert",
        "dummy_is_valid",
        "dummy_goodness_of_fit",
        "dummy_telescopes",
    ]
    assert_array_equal(stereo["obs_id"], np.array([1, 1, 2]))
    assert_array_equal(stereo["event_id"], np.array([1, 2, 1]))
    if weights == "intensity":
        assert_array_equal(stereo["dummy_energy"], [7, 0.5, np.nan] * u.TeV)
        assert_allclose(
            stereo["dummy_energy_uncert"].quantity,
            [4.242641, 0, np.nan] * u.TeV,
            atol=1e-7,
        )
    elif weights == "none":
        assert_array_equal(stereo["dummy_energy"], [5, 0.5, np.nan] * u.TeV)
        assert_allclose(
            stereo["dummy_energy_uncert"].quantity,
            [3.741657, 0, np.nan] * u.TeV,
            atol=1e-7,
        )

    assert_array_equal(stereo["dummy_telescopes"][0], np.array([1, 2, 3]))
    assert_array_equal(stereo["dummy_telescopes"][1], 5)


@pytest.mark.parametrize("weights, expected", [("none", 5), ("intensity", 7)])
def test_predict_mean_energy_without_unused_parameters(mono_table, weights, expected):
    table = mono_table.copy()
    table.remove_columns(["hillas_width", "hillas_length", "leakage_intensity_width_2"])
    if weights == "none":
        table.remove_column("hillas_intensity")

    combine = StereoMeanCombiner(
        prefix="dummy", property=ReconstructionProperty.ENERGY, weights=weights
    )
    stereo = combine.predict_table(table)
    assert_allclose(stereo["dummy_energy"].quantity, [expected, 0.5, np.nan] * u.TeV)


def test_predict_mean_classification(mono_table):
    combine = StereoMeanCombiner(
        prefix="classifier",
        property=ReconstructionProperty.PARTICLE_TYPE,
    )
    stereo = combine.predict_table(mono_table)
    assert stereo.colnames == [
        "obs_id",
        "event_id",
        "classifier_prediction",
        "classifier_is_valid",
        "classifier_goodness_of_fit",
        "classifier_telescopes",
    ]
    assert_array_equal(stereo["obs_id"], np.array([1, 1, 2]))
    assert_array_equal(stereo["event_id"], np.array([1, 2, 1]))
    assert_array_equal(
        stereo["classifier_prediction"],
        [0.5, 0.3, 1],
    )
    tel_ids = stereo["classifier_telescopes"]
    assert_array_equal(tel_ids[0], [1, 2])
    assert_array_equal(tel_ids[1], [5, 7])
    assert_array_equal(tel_ids[2], [1])


def test_predict_mean_disp(mono_table):
    combine = StereoMeanCombiner(
        prefix="disp",
        property=ReconstructionProperty.GEOMETRY,
    )
    stereo = combine.predict_table(mono_table)

    for name, field in ReconstructedGeometryContainer.fields.items():
        colname = f"disp_{name}"
        assert colname in stereo.colnames
        assert stereo[colname].description == field.description

    assert "obs_id" in stereo.colnames
    assert "event_id" in stereo.colnames

    assert_array_equal(stereo["obs_id"], np.array([1, 1, 2]))
    assert_array_equal(stereo["event_id"], np.array([1, 2, 1]))
    assert_allclose(
        stereo["disp_alt"].quantity,
        [60.5002328, 73.2505989, 81] * u.deg,
        atol=1e-7,
    )
    assert_allclose(
        stereo["disp_az"].quantity,
        [12.7345693, 20.5362510, 14.5] * u.deg,
        atol=1e-7,
    )
    tel_ids = stereo["disp_telescopes"]
    assert_array_equal(tel_ids[0], [1, 3])
    assert_array_equal(tel_ids[1], [5, 7])
    assert_array_equal(tel_ids[2], [1])


def _containment_particle_expected():
    # (1 - leakage)**4 differs per telescope (leakage = 0.0, 0.1, 0.2), so the
    # containment weight is a general image-quality weight affecting all prediction
    # types.  The other three schemes coincidentally give 0.6 because the test
    # intensities (100, 200, 400) and equal aspect ratios happen to cancel out.
    w = np.array(
        [
            (100 * (1 - 0.1 / 0.3)) ** 2 * (1 - 0.0) ** 4,  # tel 25
            (200 * (1 - 0.1 / 0.3)) ** 2 * (1 - 0.1) ** 4,  # tel 125
            (400 * (1 - 0.1 / 0.3)) ** 2 * (1 - 0.2) ** 4,  # tel 130
        ]
    )
    return float(np.average([1.0, 0.0, 0.8], weights=w))


@pytest.mark.parametrize(
    ("weights", "expected_particle_prediction"),
    [
        ("aspect-weighted-intensity", 0.6),
        ("containment-weighted-intensity", _containment_particle_expected()),
        ("intensity", 0.6),
        ("none", 0.6),
    ],
)
def test_mean_prediction_single_event(weights, expected_particle_prediction):
    event = SubarrayEventContainer()

    for tel_id, intensity, leakage in zip(
        (25, 125, 130), (100, 200, 400), (0.0, 0.1, 0.2)
    ):
        event.tel[tel_id].dl1 = TelescopeDL1Container()
        event.tel[tel_id].dl1.parameters = ImageParametersContainer(
            hillas=HillasParametersContainer(
                intensity=intensity,
                width=0.1 * u.deg,
                length=0.3 * u.deg,
            ),
            leakage=LeakageContainer(intensity_width_2=leakage),
        )

    event.tel[25].dl2 = TelescopeDL2Container(
        energy={
            "dummy": ReconstructedEnergyContainer(energy=10 * u.GeV, is_valid=True)
        },
        particle_type={
            "dummy": ParticleClassificationContainer(prediction=1.0, is_valid=True)
        },
        geometry={
            "dummy": ReconstructedGeometryContainer(
                alt=60 * u.deg, az=15 * u.deg, is_valid=True
            )
        },
    )
    event.tel[125].dl2 = TelescopeDL2Container(
        energy={
            "dummy": ReconstructedEnergyContainer(energy=20 * u.GeV, is_valid=True)
        },
        particle_type={
            "dummy": ParticleClassificationContainer(prediction=0.0, is_valid=True)
        },
        geometry={
            "dummy": ReconstructedGeometryContainer(
                alt=50 * u.deg, az=30 * u.deg, is_valid=True
            )
        },
    )
    event.tel[130].dl2 = TelescopeDL2Container(
        energy={
            "dummy": ReconstructedEnergyContainer(energy=0.04 * u.TeV, is_valid=True)
        },
        particle_type={
            "dummy": ParticleClassificationContainer(prediction=0.8, is_valid=True)
        },
        geometry={
            "dummy": ReconstructedGeometryContainer(
                alt=45 * u.deg, az=280 * u.deg, is_valid=True
            )
        },
    )

    combine_energy = StereoMeanCombiner(
        prefix="dummy",
        property=ReconstructionProperty.ENERGY,
        weights=weights,
    )
    combine_classification = StereoMeanCombiner(
        prefix="dummy",
        property=ReconstructionProperty.PARTICLE_TYPE,
        weights=weights,
    )
    combine_geometry = StereoMeanCombiner(
        prefix="dummy",
        property=ReconstructionProperty.GEOMETRY,
        weights=weights,
    )
    combine_energy(event)
    combine_classification(event)
    combine_geometry(event)
    if weights == "none":
        assert u.isclose(event.dl2.energy["dummy"].energy, (70 / 3) * u.GeV)
        assert u.isclose(event.dl2.geometry["dummy"].alt, 63.0738383 * u.deg)
        assert u.isclose(event.dl2.geometry["dummy"].az, 348.0716693 * u.deg)
    elif weights == "intensity":
        assert u.isclose(event.dl2.energy["dummy"].energy, 30 * u.GeV)
        assert u.isclose(event.dl2.geometry["dummy"].alt, 60.9748605 * u.deg)
        assert u.isclose(event.dl2.geometry["dummy"].az, 316.0365515 * u.deg)
    # For none/intensity/aspect the weighted mean of [1.0, 0.0, 0.8] coincidentally
    # equals 0.6 because the test intensities (100, 200, 400) and equal aspect ratios
    # cancel out.  containment-weighted-intensity breaks that coincidence because
    # (1 - leakage)**4 differs per telescope (leakage = 0.0, 0.1, 0.2), so the
    # containment weight is a general image-quality weight affecting all prediction
    # types, not just geometry.
    assert event.dl2.particle_type["dummy"].prediction == pytest.approx(
        expected_particle_prediction
    )


@pytest.mark.parametrize("weights", StereoMeanCombiner.weights.values)
@pytest.mark.parametrize(
    "property",
    [
        ReconstructionProperty.ENERGY,
        ReconstructionProperty.PARTICLE_TYPE,
        ReconstructionProperty.GEOMETRY,
    ],
)
def test_mean_prediction_without_dl1(property, weights):
    """Mono DL2 data only needs image parameters when using image-based weights."""
    event = SubarrayEventContainer()
    for tel_id in (1, 2):
        tel_event = event.tel[tel_id]
        tel_event.dl2 = TelescopeDL2Container()
        tel_event.dl2.energy["dummy"] = ReconstructedEnergyContainer(
            energy=tel_id * 10 * u.GeV, is_valid=True
        )
        tel_event.dl2.particle_type["dummy"] = ParticleClassificationContainer(
            prediction=0.2 if tel_id == 1 else 0.8, is_valid=True
        )
        tel_event.dl2.geometry["dummy"] = ReconstructedGeometryContainer(
            alt=(40 + tel_id * 10) * u.deg, az=0 * u.deg, is_valid=True
        )

    combine = StereoMeanCombiner(prefix="dummy", property=property, weights=weights)
    if weights != "none":
        with pytest.raises(ValueError, match="No parameters for weighting available"):
            combine(event)
        return

    combine(event)
    result = getattr(event.dl2, str(property))["dummy"]
    assert result.is_valid
    assert result.telescopes == [1, 2]
    if property is ReconstructionProperty.ENERGY:
        assert u.isclose(result.energy, 15 * u.GeV)
    elif property is ReconstructionProperty.PARTICLE_TYPE:
        assert result.prediction == pytest.approx(0.5)
    else:
        assert u.isclose(result.alt, 55 * u.deg)
        assert u.isclose(result.az, 0 * u.deg)


def _combine_energy_event(energies, intensities, **kwargs):
    combiner = StereoMeanCombiner(
        prefix="dummy", property=ReconstructionProperty.ENERGY, **kwargs
    )
    event = SubarrayEventContainer()
    for tel_id, (energy, intensity) in enumerate(zip(energies, intensities), 1):
        event.tel[tel_id].dl1 = TelescopeDL1Container(
            parameters=ImageParametersContainer(
                hillas=HillasParametersContainer(intensity=intensity)
            )
        )
        event.tel[tel_id].dl2 = TelescopeDL2Container(
            energy={"dummy": ReconstructedEnergyContainer(energy=energy, is_valid=True)}
        )
    combiner(event)
    result = event.dl2.energy["dummy"]
    return result.energy, result.energy_uncert


def _combine_energy_table(energies, intensities, **kwargs):
    combiner = StereoMeanCombiner(
        prefix="dummy", property=ReconstructionProperty.ENERGY, **kwargs
    )
    n_tels = len(energies)
    table = Table(
        {
            "obs_id": np.ones(n_tels, dtype=int),
            "event_id": np.ones(n_tels, dtype=int),
            "tel_id": np.arange(1, n_tels + 1),
            "hillas_intensity": intensities,
            "dummy_tel_energy": u.Quantity(energies),
            "dummy_tel_is_valid": np.ones(n_tels, dtype=bool),
        }
    )
    stereo = combiner.predict_table(table)
    return stereo["dummy_energy"].quantity[0], stereo["dummy_energy_uncert"].quantity[0]


@pytest.mark.parametrize("log_target", [False, True])
@pytest.mark.parametrize("weights", ["none", "intensity"])
@pytest.mark.parametrize(
    "energies",
    [[1.0, 2.0, 6.0] * u.TeV, [0.5, 0.8] * u.TeV, [3.0] * u.TeV],
)
def test_energy_uncertainty_event_and_table_agree(energies, weights, log_target):
    """The event-wise and the table-wise combination must give the same result."""
    intensities = np.array([100.0, 300.0, 50.0])[: len(energies)]
    kwargs = dict(weights=weights, log_target=log_target)

    energy_event, uncert_event = _combine_energy_event(energies, intensities, **kwargs)
    energy_table, uncert_table = _combine_energy_table(energies, intensities, **kwargs)

    assert u.isclose(energy_event, energy_table)
    assert u.isclose(uncert_event, uncert_table)


@pytest.mark.parametrize("log_target", [False, True])
def test_energy_uncertainty_values(log_target):
    """Check the combined energy uncertainty against direct calculations."""
    energies = [1.0, 2.0, 6.0] * u.TeV
    intensities = np.ones(3)
    kwargs = dict(weights="none", log_target=log_target)

    if log_target:
        log_e = np.log(energies.to_value(u.TeV))
        mean = np.exp(log_e.mean())
        expected = mean * np.std(log_e) * u.TeV
    else:
        expected = np.std(energies)

    for combine in (_combine_energy_event, _combine_energy_table):
        _, uncert = combine(energies, intensities, **kwargs)
        assert u.isclose(uncert, expected)

        # identical predictions have no spread, also with a single telescope
        _, uncert = combine([0.05, 0.05] * u.TeV, intensities[:2], **kwargs)
        assert u.isclose(uncert, 0 * u.TeV, atol=1e-12 * u.TeV)
        _, uncert = combine([0.05] * u.TeV, intensities[:1], **kwargs)
        assert u.isclose(uncert, 0 * u.TeV, atol=1e-12 * u.TeV)


def test_reconstructed_container_warning():
    from ctapipe.utils.deprecation import CTAPipeDeprecationWarning

    container = ReconstructedShowerContainer()

    with pytest.warns(CTAPipeDeprecationWarning, match="renamed"):
        _ = container.classification
