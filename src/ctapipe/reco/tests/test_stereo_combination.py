import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import AltAz, SkyCoord
from astropy.table import QTable, Table
from numpy.testing import assert_allclose, assert_array_equal
from traitlets.config import Config

from ctapipe.containers import (
    DispContainer,
    HillasParametersContainer,
    ImageParametersContainer,
    LeakageContainer,
    MorphologyContainer,
    ParticleClassificationContainer,
    ReconstructedEnergyContainer,
    ReconstructedGeometryContainer,
    ReconstructedShowerContainer,
    SubarrayEventContainer,
    SubarrayPointingContainer,
    TelescopeDL1Container,
    TelescopeDL2Container,
    TelescopePointingContainer,
)
from ctapipe.coordinates import TelescopeFrame
from ctapipe.core.traits import TraitError
from ctapipe.reco.reconstructor import ReconstructionProperty
from ctapipe.reco.stereo_combination import StereoDispCombiner, StereoMeanCombiner


@pytest.fixture(scope="module")
def mono_table():
    """
    Dummy table of telescope events with a
    prediction and weights.
    """
    return Table(
        {
            "obs_id": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
            "event_id": [1, 1, 1, 2, 2, 1, 2, 2, 2, 2],
            "tel_id": [1, 2, 3, 5, 7, 1, 1, 3, 4, 5],
            "hillas_intensity": [100, 200, 100, 100, 500, 900, 1000, 2000, 100, 200],
            "hillas_width": [0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.2] * u.deg,
            "morphology_n_pixels": [10] * 10,
            "hillas_length": 3
            * ([0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.2] * u.deg),
            "leakage_intensity_width_2": [
                0.0,
                0.1,
                0.0,
                0.2,
                0.05,
                0.3,
                0.1,
                0.0,
                0.01,
                0.01,
            ],
            "hillas_fov_lon": [-0.5, 0, 0.5, -1, 1, 1.5, -0.5, 0, 0.5, -1] * u.deg,
            "hillas_fov_lat": [0.3, -0.3, 0.3, 0.5, 0.5, 0.2, 0.3, -0.3, 0.3, 0.5]
            * u.deg,
            "hillas_psi": [40, 85, -40, -35, 35, 55, 40, 85, -40, -35] * u.deg,
            "dummy_tel_energy": [1, 10, 4, 0.5, 0.7, 1, 1, 9, 4, 0.5] * u.TeV,
            "dummy_tel_is_valid": [
                True,
                True,
                True,
                True,
                False,
                False,
                True,
                True,
                True,
                True,
            ],
            "classifier_tel_prediction": [1, 0, 0.5, 0, 0.6, 1, 1, 0, 0.5, 0],
            "classifier_tel_is_valid": [
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
            ],
            "disp_tel_alt": [58.5, 58, 62.5, 72, 74.5, 81, 58.5, 58, 62.5, 72] * u.deg,
            "disp_tel_az": [12.5, 15, 13, 21, 20, 14.5, 12.5, 15, 13, 21] * u.deg,
            "disp_tel_is_valid": [
                True,
                False,
                True,
                False,
                False,
                True,
                True,
                True,
                True,
                True,
            ],
            "disp_tel_parameter": [0.65, 1.1, 0.7, 0.9, 1, 0.5, 0.65, 1.1, 0.7, 0.9]
            * u.deg,
            "disp_tel_sign_score": [
                0.65,
                0.87,
                0.7,
                0.5,
                0.3,
                0.99,
                0.65,
                0.3,
                0.2,
                0.86,
            ],
            "subarray_pointing_lat": 10 * [70] * u.deg,
            "subarray_pointing_lon": 10 * [0] * u.deg,
            "telescope_pointing_altitude": 10 * [70] * u.deg,
            "telescope_pointing_azimuth": 10 * [0] * u.deg,
        }
    )


@pytest.fixture
def disp_table_with_zero_weights(mono_table):
    table = mono_table.copy()
    table["disp_tel_is_valid"][3:5] = True
    table["leakage_intensity_width_2"][[2, 3, 4, 8, 9]] = 1
    return table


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
    assert_array_equal(stereo["obs_id"], np.array([1, 1, 2, 2]))
    assert_array_equal(stereo["event_id"], np.array([1, 2, 1, 2]))
    if weights == "intensity":
        assert_allclose(
            stereo["dummy_energy"].quantity,
            [6.25, 0.5, np.nan, 5.90909091] * u.TeV,
            atol=1e-7,
        )
        assert_allclose(
            stereo["dummy_energy_uncert"].quantity,
            [3.89711432, 0, np.nan, 3.869959] * u.TeV,
            atol=1e-7,
        )
    elif weights == "none":
        assert_allclose(
            stereo["dummy_energy"].quantity, [5, 0.5, np.nan, 3.625] * u.TeV, atol=1e-7
        )
        assert_allclose(
            stereo["dummy_energy_uncert"].quantity,
            [3.741657, 0, np.nan, 3.3796265] * u.TeV,
            atol=1e-7,
        )

    assert_array_equal(stereo["dummy_telescopes"][0], np.array([1, 2, 3]))
    assert_array_equal(stereo["dummy_telescopes"][1], 5)
    assert_array_equal(stereo["dummy_telescopes"][3], np.array([1, 3, 4, 5]))


def test_calculate_weights_without_dl1_parameters():
    combine = StereoMeanCombiner(
        prefix="dummy",
        property=ReconstructionProperty.ENERGY,
        weights="none",
    )
    assert combine._calculate_weights(ImageParametersContainer()) == 1
    assert_array_equal(combine._calculate_weights(Table({"a": [1, 2]})), [1, 1])

    combine.weights = "intensity"
    with pytest.raises(ValueError, match="finite DL1 parameter 'hillas_intensity'"):
        combine._calculate_weights(ImageParametersContainer())

    with pytest.raises(KeyError, match="DL1 parameter 'hillas_intensity'"):
        combine._calculate_weights(Table({"a": [1, 2]}))


@pytest.mark.parametrize(
    "weights, expected",
    [("none", [5, 0.5, np.nan, 3.625]), ("intensity", [6.25, 0.5, np.nan, 5.90909091])],
)
def test_predict_mean_energy_without_unused_parameters(mono_table, weights, expected):
    table = mono_table.copy()
    table.remove_columns(
        [
            "hillas_width",
            "hillas_length",
            "leakage_intensity_width_2",
            "morphology_n_pixels",
        ]
    )
    if weights == "none":
        table.remove_column("hillas_intensity")

    config = Config()
    config.StereoMeanCombiner.StereoTableQualityQuery.quality_criteria = []
    combine = StereoMeanCombiner(
        prefix="dummy",
        property=ReconstructionProperty.ENERGY,
        weights=weights,
        config=config,
    )
    stereo = combine.predict_table(table)
    assert_allclose(stereo["dummy_energy"].quantity, expected * u.TeV)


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
    assert_array_equal(stereo["obs_id"], np.array([1, 1, 2, 2]))
    assert_array_equal(stereo["event_id"], np.array([1, 2, 1, 2]))
    assert_array_equal(
        stereo["classifier_prediction"],
        [0.5, 0.3, 1, 0.375],
    )
    tel_ids = stereo["classifier_telescopes"]
    assert_array_equal(tel_ids[0], [1, 2])
    assert_array_equal(tel_ids[1], [5, 7])
    assert_array_equal(tel_ids[2], [1])
    assert_array_equal(tel_ids[3], [1, 3, 4, 5])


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

    assert_array_equal(stereo["obs_id"], np.array([1, 1, 2, 2]))
    assert_array_equal(stereo["event_id"], np.array([1, 2, 1, 2]))
    assert_allclose(
        stereo["disp_alt"].quantity,
        [60.5002328, np.nan, 81, 62.773741] * u.deg,
        atol=1e-7,
    )
    assert_allclose(
        stereo["disp_az"].quantity,
        [12.7345693, np.nan, 14.5, 14.792156] * u.deg,
        atol=1e-7,
    )
    tel_ids = stereo["disp_telescopes"]
    assert_array_equal(tel_ids[0], [1, 3])
    assert_array_equal(tel_ids[1], [])
    assert_array_equal(tel_ids[2], [1])
    assert_array_equal(tel_ids[3], [1, 3, 4, 5])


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
            morphology=MorphologyContainer(
                n_pixels=10,
            ),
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


def test_reconstructed_container_warning():
    from ctapipe.utils.deprecation import CTAPipeDeprecationWarning

    container = ReconstructedShowerContainer()

    with pytest.warns(CTAPipeDeprecationWarning, match="renamed"):
        _ = container.classification


def _make_disp_event(event_dict, prefix="dummy"):
    event = SubarrayEventContainer()

    for i, tel_id in enumerate(event_dict["tel_id"]):
        tel_event = event.tel[tel_id]
        parameters = ImageParametersContainer(
            hillas=HillasParametersContainer(
                intensity=event_dict["hillas_intensity"][i],
                fov_lon=event_dict["hillas_fov_lon"][i],
                fov_lat=event_dict["hillas_fov_lat"][i],
                psi=event_dict["hillas_psi"][i],
                width=event_dict["hillas_width"][i],
                length=event_dict["hillas_length"][i],
            ),
            morphology=MorphologyContainer(n_pixels=10),
            leakage=LeakageContainer(
                intensity_width_2=event_dict["leakage_intensity_width_2"][i]
            ),
        )
        tel_event.dl1 = TelescopeDL1Container(parameters=parameters)

        tel_event.dl2 = TelescopeDL2Container(
            disp={
                prefix: DispContainer(
                    parameter=event_dict["disp_tel_parameter"][i],
                    sign_score=event_dict["disp_tel_sign_score"][i],
                )
            },
            geometry={
                prefix: ReconstructedGeometryContainer(
                    alt=event_dict["disp_tel_alt"][i],
                    az=event_dict["disp_tel_az"][i],
                    is_valid=event_dict["disp_tel_is_valid"][i],
                )
            },
        )

        tel_event.monitoring.pointing = TelescopePointingContainer(
            azimuth=0 * u.deg,
            altitude=70 * u.deg,
        )

    event.monitoring.pointing = SubarrayPointingContainer(
        azimuth=0 * u.deg,
        altitude=70 * u.deg,
    )
    return event


@pytest.mark.parametrize("combiner_cls", [StereoMeanCombiner, StereoDispCombiner])
@pytest.mark.parametrize(
    ("threshold", "weights", "expected_tel_ids"),
    [
        (None, "none", [3, 4, 5]),
        (100, "none", [4, 5]),
        (100, "containment-weighted-intensity", [4, 5]),
    ],
)
def test_stereo_quality_cuts_match_between_event_and_table(
    combiner_cls, threshold, weights, expected_tel_ids, mono_table
):
    table = mono_table[-4:].copy()
    table["hillas_intensity"] = [50, 100, 200, 300]
    if weights == "containment-weighted-intensity":
        table["hillas_length"] = 2 * table["hillas_width"]
        # The first telescope fails the intensity cut.
        table["leakage_intensity_width_2"][0] = np.nan
    event = _make_disp_event(QTable(table), prefix="disp")

    config = Config()
    if threshold is not None:
        config.StereoCombiner.StereoQualityQuery.quality_criteria = [
            ("Intensity", f"parameters.hillas.intensity > {threshold}")
        ]
        config.StereoCombiner.StereoTableQualityQuery.quality_criteria = [
            ("Intensity", f"hillas_intensity > {threshold}")
        ]
    combiner = combiner_cls(
        prefix="disp",
        property=ReconstructionProperty.GEOMETRY,
        weights=weights,
        config=config,
    )

    combiner(event)
    stereo = combiner.predict_table(table)

    event_geometry = event.dl2.geometry["disp"]
    assert event_geometry.is_valid
    assert stereo["disp_is_valid"][0]
    assert_array_equal(event_geometry.telescopes, expected_tel_ids)
    assert_array_equal(stereo["disp_telescopes"][0], expected_tel_ids)
    assert u.isclose(event_geometry.alt, stereo["disp_alt"].quantity[0])
    assert u.isclose(event_geometry.az, stereo["disp_az"].quantity[0])
    assert np.all(table["disp_tel_is_valid"])


def test_disp_combiner_trait_validation():
    assert StereoDispCombiner().property is ReconstructionProperty.GEOMETRY

    with pytest.raises(NotImplementedError, match="Combination of energy"):
        StereoDispCombiner(property=ReconstructionProperty.ENERGY)

    with pytest.raises(TraitError):
        StereoDispCombiner(n_tel_combinations=1)

    with pytest.raises(TraitError):
        StereoDispCombiner(n_best_tels=1)

    with pytest.raises(TraitError):
        StereoDispCombiner(n_tel_combinations=3, n_best_tels=2)

    with pytest.raises(
        TraitError, match="weights must not be 'none' when n_best_tels is set"
    ):
        StereoDispCombiner(n_best_tels=2)


@pytest.mark.parametrize(
    "weights",
    [
        "containment-weighted-intensity",
        "aspect-weighted-intensity",
        "intensity",
        "none",
    ],
)
def test_disp_combiner_single_event(weights):
    event_dict = {
        "tel_id": [1, 2, 9, 10],
        "hillas_intensity": [100, 200, 75, 30],
        "hillas_width": [0.1, 0.2, 0.1, 0.1] * u.deg,
        "hillas_length": 3 * ([0.1, 0.2, 0.1, 0.1] * u.deg),
        "hillas_fov_lon": [-0.5, 0, 0.5, 0.1] * u.deg,
        "hillas_fov_lat": [0.3, -0.3, 0.3, 0.2] * u.deg,
        "hillas_psi": [40, 85, -40, 30] * u.deg,
        "leakage_intensity_width_2": [0.1, 0.05, 0.2, 0.25],
        "disp_tel_alt": [58.5, 58, 62.5, 20] * u.deg,
        "disp_tel_az": [12.5, 15, 13, 30] * u.deg,
        "disp_tel_parameter": [0.65, 1.1, 0.7, 1.0] * u.deg,
        "disp_tel_sign_score": [0.95, 0.98, 0.66, 0],
        "disp_tel_is_valid": [True, True, True, False],
    }

    event = _make_disp_event(event_dict)

    disp_combiner = StereoDispCombiner(
        prefix="dummy",
        weights=weights,
    )
    disp_combiner(event)
    if weights == "containment-weighted-intensity":
        assert u.isclose(event.dl2.geometry["dummy"].alt, 70.7807836 * u.deg)
        assert u.isclose(event.dl2.geometry["dummy"].az, 0.22180993 * u.deg)
    elif weights in ["intensity", "aspect-weighted-intensity"]:
        assert u.isclose(event.dl2.geometry["dummy"].alt, 70.76579427 * u.deg)
        assert u.isclose(event.dl2.geometry["dummy"].az, 0.13152707 * u.deg)
    elif weights == "none":
        assert u.isclose(event.dl2.geometry["dummy"].alt, 70.75451665 * u.deg)
        assert u.isclose(event.dl2.geometry["dummy"].az, 0.05821327 * u.deg)


@pytest.mark.parametrize(
    ("rows", "tel_ids"),
    [(slice(0, 3), [1]), (slice(3, 5), []), (slice(6, 10), [1, 3])],
)
def test_disp_combiner_zero_weights(disp_table_with_zero_weights, rows, tel_ids):
    table = disp_table_with_zero_weights[rows]
    event = _make_disp_event(QTable(table), prefix="disp")
    combiner = StereoDispCombiner(
        prefix="disp", weights="containment-weighted-intensity"
    )

    combiner(event)

    stereo = event.dl2.geometry["disp"]
    assert stereo.is_valid == bool(tel_ids)
    assert_array_equal(stereo.telescopes, tel_ids)
    if tel_ids:
        expected = combiner.predict_table(table[np.isin(table["tel_id"], tel_ids)])
        assert u.isclose(stereo.alt, expected["disp_alt"].quantity[0])
        assert u.isclose(stereo.az, expected["disp_az"].quantity[0])
    else:
        assert np.isnan(stereo.alt)
        assert np.isnan(stereo.az)


def test_disp_combiner_single_telescope_uses_mono_geometry():
    event_dict = {
        "tel_id": [1],
        "hillas_intensity": [100],
        "hillas_width": [0.1] * u.deg,
        "hillas_length": [0.3] * u.deg,
        "hillas_fov_lon": [0.5] * u.deg,
        "hillas_fov_lat": [0.3] * u.deg,
        "hillas_psi": [40] * u.deg,
        "leakage_intensity_width_2": [0.1],
        "disp_tel_alt": [58.5] * u.deg,
        "disp_tel_az": [12.5] * u.deg,
        "disp_tel_parameter": [-0.65] * u.deg,
        "disp_tel_sign_score": [0.95],
        "disp_tel_is_valid": [True],
    }
    event = _make_disp_event(event_dict)

    StereoDispCombiner(prefix="dummy")(event)

    geometry = event.dl2.geometry["dummy"]
    assert geometry.is_valid
    assert geometry.alt == event.tel[1].dl2.geometry["dummy"].alt
    assert geometry.az == event.tel[1].dl2.geometry["dummy"].az


def _make_divergent_disp_data():
    source_position = SkyCoord(alt=70.2 * u.deg, az=0.1 * u.deg, frame=AltAz())
    telescope_pointings = [
        SkyCoord(alt=69.5 * u.deg, az=-1 * u.deg, frame=AltAz()),
        SkyCoord(alt=70.5 * u.deg, az=1 * u.deg, frame=AltAz()),
    ]
    source_in_telescope_frames = [
        source_position.transform_to(TelescopeFrame(telescope_pointing=pointing))
        for pointing in telescope_pointings
    ]

    hillas_psis = [20, 100] * u.deg
    disp_parameters = [0.7, 0.8] * u.deg
    source_fov_lons = u.Quantity(
        [coordinate.fov_lon for coordinate in source_in_telescope_frames]
    )
    source_fov_lats = u.Quantity(
        [coordinate.fov_lat for coordinate in source_in_telescope_frames]
    )

    # Shift each source backwards along its Hillas axis by the DISP distance.
    # Assumes that disp predictions are 100% correct
    hillas_centroid_fov_lons = source_fov_lons - disp_parameters * np.cos(hillas_psis)
    hillas_centroid_fov_lats = source_fov_lats - disp_parameters * np.sin(hillas_psis)

    event_data = {
        "tel_id": [1, 2],
        "hillas_intensity": [100, 200],
        "hillas_width": [0.1, 0.1] * u.deg,
        "hillas_length": [0.3, 0.3] * u.deg,
        "hillas_fov_lon": hillas_centroid_fov_lons,
        "hillas_fov_lat": hillas_centroid_fov_lats,
        "hillas_psi": hillas_psis,
        "leakage_intensity_width_2": [0.1, 0.05],
        # Mono directions are not combined directly. Just use the known source here.
        "disp_tel_alt": u.Quantity([source_position.alt, source_position.alt]),
        "disp_tel_az": u.Quantity([source_position.az, source_position.az]),
        "disp_tel_parameter": disp_parameters,
        "disp_tel_sign_score": [1, 1],
        "disp_tel_is_valid": [True, True],
    }
    return source_position, telescope_pointings, event_data


def test_disp_combiner_single_event_divergent_pointing():
    source_position, telescope_pointings, event_data = _make_divergent_disp_data()
    event = _make_disp_event(event_data)
    for tel_id, pointing in zip(event_data["tel_id"], telescope_pointings):
        event.tel[tel_id].monitoring.pointing.altitude = pointing.alt
        event.tel[tel_id].monitoring.pointing.azimuth = pointing.az

    StereoDispCombiner(prefix="dummy")(event)

    reconstructed_geometry = event.dl2.geometry["dummy"]
    assert reconstructed_geometry.is_valid
    assert u.isclose(reconstructed_geometry.alt, source_position.alt)
    assert u.isclose(reconstructed_geometry.az, source_position.az)


def test_predict_disp_combiner_divergent_pointing():
    source_position, telescope_pointings, event_data = _make_divergent_disp_data()
    mono_predictions = Table(
        {
            "obs_id": [1, 1],
            "event_id": [1, 1],
            **event_data,
            "morphology_n_pixels": [10, 10],
            "subarray_pointing_lat": [70, 70] * u.deg,
            "subarray_pointing_lon": [0, 0] * u.deg,
            "telescope_pointing_altitude": u.Quantity(
                [pointing.alt for pointing in telescope_pointings]
            ),
            "telescope_pointing_azimuth": u.Quantity(
                [pointing.az for pointing in telescope_pointings]
            ),
        }
    )

    stereo = StereoDispCombiner(prefix="disp").predict_table(mono_predictions)

    assert stereo["disp_is_valid"][0]
    assert u.isclose(stereo["disp_alt"].quantity[0], source_position.alt)
    assert u.isclose(stereo["disp_az"].quantity[0], source_position.az)


def test_disp_combiner_without_telescope_dl2():
    event = SubarrayEventContainer()
    event.tel[1].dl1 = TelescopeDL1Container()

    StereoDispCombiner(prefix="dummy")(event)

    geometry = event.dl2.geometry["dummy"]
    assert not geometry.is_valid
    assert len(geometry.telescopes) == 0


def test_disp_combiner_single_event_disp_parameter():
    _, _, event_data = _make_divergent_disp_data()
    event = _make_disp_event(event_data)
    del event.tel[1].dl2.disp["dummy"]

    with pytest.raises(RuntimeError, match="No valid DISP reconstruction parameter"):
        StereoDispCombiner(prefix="dummy")(event)


def test_disp_combiner_without_dl1():
    _, _, event_data = _make_divergent_disp_data()
    event = _make_disp_event(event_data)
    event.tel[1].dl1 = None

    with pytest.raises(ValueError, match="No dl1 parameters available for telescope 1"):
        StereoDispCombiner(prefix="dummy")(event)


def test_disp_combiner_without_telescope_pointing():
    _, _, event_data = _make_divergent_disp_data()
    event = _make_disp_event(event_data)
    event.tel[1].monitoring.pointing = None

    with pytest.raises(
        ValueError, match="No telescope pointing available for telescope 1"
    ):
        StereoDispCombiner(prefix="dummy")(event)


def test_disp_combiner_single_event_min_ang_diff():
    event_dict = {
        "tel_id": [1, 2],
        "hillas_intensity": [100, 200],
        "hillas_width": [0.1, 0.1] * u.deg,
        "hillas_length": [0.3, 0.3] * u.deg,
        "hillas_fov_lon": [0.0, 0.1] * u.deg,
        "hillas_fov_lat": [0.0, 0.1] * u.deg,
        "hillas_psi": [5, 8] * u.deg,
        "leakage_intensity_width_2": [0.1, 0.2],
        "disp_tel_alt": [58.5, 58] * u.deg,
        "disp_tel_az": [12.5, 15] * u.deg,
        "disp_tel_parameter": [0.65, 1.1] * u.deg,
        "disp_tel_sign_score": [0.95, 0.98],
        "disp_tel_is_valid": [True, True],
    }
    event = _make_disp_event(event_dict)

    disp_combiner = StereoDispCombiner(
        prefix="dummy",
        min_ang_diff=10 * u.deg,
    )
    disp_combiner(event)

    geometry = event.dl2.geometry["dummy"]
    assert not geometry.is_valid
    assert np.isnan(geometry.alt.to_value(u.deg))
    assert np.isnan(geometry.az.to_value(u.deg))


def test_disp_combiner_min_ang_diff_filters_combinations_event():
    event_dict = {
        "tel_id": [1, 2, 3],
        "hillas_intensity": [150, 300, 100],
        "hillas_width": [0.1, 0.2, 0.1] * u.deg,
        "hillas_length": [0.3, 0.4, 0.2] * u.deg,
        "hillas_fov_lon": [-0.5, 0.1, 0.3] * u.deg,
        "hillas_fov_lat": [0.3, -0.2, 0.1] * u.deg,
        "hillas_psi": [40, 85, -40] * u.deg,
        "leakage_intensity_width_2": [0.1, 0.05, 0.2],
        "disp_tel_alt": [58.5, 58, 62.5] * u.deg,
        "disp_tel_az": [12.5, 15, 13] * u.deg,
        "disp_tel_parameter": [0.65, 1.1, 0.7] * u.deg,
        "disp_tel_sign_score": [0.95, 0.98, 0.66],
        "disp_tel_is_valid": [True, True, True],
    }
    event = _make_disp_event(event_dict)
    expected_event = _make_disp_event(event_dict)
    expected_event.tel[2].dl2.geometry["dummy"].is_valid = False

    StereoDispCombiner(prefix="dummy", min_ang_diff=60 * u.deg)(event)
    StereoDispCombiner(prefix="dummy")(expected_event)

    geometry = event.dl2.geometry["dummy"]
    expected = expected_event.dl2.geometry["dummy"]
    assert geometry.is_valid
    assert u.isclose(geometry.alt, expected.alt)
    assert u.isclose(geometry.az, expected.az)
    assert_array_equal(geometry.telescopes, [1, 3])


def test_disp_combiner_negative_min_ang_diff():
    with pytest.raises(TraitError, match="min_ang_diff must be non-negative"):
        StereoDispCombiner(min_ang_diff=-1 * u.deg)


def test_disp_combiner_n_best_tels_event():
    event_dict = {
        "tel_id": [1, 2, 3],
        "hillas_intensity": [150, 300, 100],
        "hillas_width": [0.1, 0.2, 0.1] * u.deg,
        "hillas_length": [0.3, 0.4, 0.2] * u.deg,
        "hillas_fov_lon": [-0.5, 0.1, 0.3] * u.deg,
        "hillas_fov_lat": [0.3, -0.2, 0.1] * u.deg,
        "hillas_psi": [40, 80, -20] * u.deg,
        "leakage_intensity_width_2": [0.1, 0.05, 0.2],
        "disp_tel_alt": [58.5, 58, 62.5] * u.deg,
        "disp_tel_az": [12.5, 15, 13] * u.deg,
        "disp_tel_parameter": [0.65, 1.1, 0.7] * u.deg,
        "disp_tel_sign_score": [0.95, 0.98, 0.66],
        "disp_tel_is_valid": [True, True, True],
    }
    event = _make_disp_event(event_dict)
    disp_combiner = StereoDispCombiner(
        prefix="dummy",
        weights="intensity",
        n_best_tels=2,
    )
    disp_combiner(event)

    expected_event = _make_disp_event(
        {key: value[:2] for key, value in event_dict.items()}
    )
    expected_combiner = StereoDispCombiner(
        prefix="dummy",
        weights="intensity",
        n_best_tels=None,
    )
    expected_combiner(expected_event)

    geometry = event.dl2.geometry["dummy"]
    expected_geometry = expected_event.dl2.geometry["dummy"]
    assert u.isclose(geometry.alt, expected_geometry.alt)
    assert u.isclose(geometry.az, expected_geometry.az)
    assert_array_equal(np.sort(geometry.telescopes), [1, 2])


def test_disp_combiner_n_tel_combinations_event():
    event_dict = {
        "tel_id": [1, 2, 3],
        "hillas_intensity": [150, 300, 50],
        "hillas_width": [0.1, 0.2, 0.1] * u.deg,
        "hillas_length": [0.3, 0.4, 0.2] * u.deg,
        "hillas_fov_lon": [-0.5, 0.1, 0.3] * u.deg,
        "hillas_fov_lat": [0.3, -0.2, 0.1] * u.deg,
        "hillas_psi": [40, 80, -20] * u.deg,
        "leakage_intensity_width_2": [0.1, 0.05, 0.2],
        "disp_tel_alt": [58.5, 58, 62.5] * u.deg,
        "disp_tel_az": [12.5, 15, 13] * u.deg,
        "disp_tel_parameter": [0.65, 1.1, 0.7] * u.deg,
        "disp_tel_sign_score": [0.95, 0.98, 0.66],
        "disp_tel_is_valid": [True, True, True],
    }
    event = _make_disp_event(event_dict)

    disp_combiner = StereoDispCombiner(
        prefix="dummy",
        n_tel_combinations=3,
    )
    disp_combiner(event)

    stereo = event.dl2.geometry["dummy"]
    assert stereo.is_valid
    assert u.isclose(stereo.alt, 70.80002984 * u.deg)
    assert u.isclose(stereo.az, 0.43926108 * u.deg)


def test_predict_disp_combiner(mono_table):
    disp_combiner = StereoDispCombiner(
        prefix="disp",
        n_tel_combinations=2,
    )
    stereo = disp_combiner.predict_table(mono_table)

    for name, field in ReconstructedGeometryContainer.fields.items():
        colname = f"disp_{name}"
        assert colname in stereo.colnames
        assert stereo[colname].description == field.description

    assert "obs_id" in stereo.colnames
    assert "event_id" in stereo.colnames

    assert_array_equal(stereo["obs_id"], np.array([1, 1, 2, 2]))
    assert_array_equal(stereo["event_id"], np.array([1, 2, 1, 2]))
    assert_allclose(
        stereo["disp_alt"].quantity,
        [70.7338725, np.nan, 81, 70.4917615] * u.deg,
        atol=1e-7,
    )
    assert_allclose(
        stereo["disp_az"].quantity,
        [359.9419634, np.nan, 14.5, 359.5978866] * u.deg,
        atol=1e-7,
    )
    tel_ids = stereo["disp_telescopes"]
    assert_array_equal(tel_ids[0], [1, 3])
    assert_array_equal(tel_ids[1], [])
    assert_array_equal(tel_ids[2], [1])
    assert_array_equal(tel_ids[3], [1, 3, 4, 5])


@pytest.mark.parametrize("n_best_tels", [None, 3])
def test_predict_disp_combiner_zero_weights(disp_table_with_zero_weights, n_best_tels):
    combiner = StereoDispCombiner(
        prefix="disp", weights="containment-weighted-intensity", n_best_tels=n_best_tels
    )
    table = disp_table_with_zero_weights

    stereo = combiner.predict_table(table)

    assert_array_equal(stereo["disp_is_valid"], [True, False, True, True])
    for tel_ids, expected in zip(stereo["disp_telescopes"], ([1], [], [1], [1, 3])):
        assert_array_equal(tel_ids, expected)

    expected = combiner.predict_table(table[[0, 5, 6, 7]])
    for name in ("disp_alt", "disp_az"):
        assert np.isnan(stereo[name][1])
        assert_allclose(stereo[name][[0, 2, 3]], expected[name])


def test_predict_disp_combiner_n_best_tels(mono_table):
    disp_combiner = StereoDispCombiner(
        prefix="disp",
        weights="intensity",
        n_best_tels=2,
    )
    stereo = disp_combiner.predict_table(mono_table)

    expected_combiner = StereoDispCombiner(
        prefix="disp",
        weights="intensity",
        n_best_tels=None,
    )
    expected = expected_combiner.predict_table(mono_table[:-2])

    assert np.all(
        u.isclose(
            stereo["disp_alt"].quantity,
            expected["disp_alt"].quantity,
            equal_nan=True,
        )
    )
    assert np.all(
        u.isclose(
            stereo["disp_az"].quantity,
            expected["disp_az"].quantity,
            equal_nan=True,
        )
    )
    assert_array_equal(stereo["disp_telescopes"][-1], [1, 3])


def test_predict_disp_combiner_min_ang_diff(mono_table):
    disp_combiner = StereoDispCombiner(
        prefix="disp",
        min_ang_diff=85 * u.deg,
    )
    stereo = disp_combiner.predict_table(mono_table)

    assert np.isnan(stereo["disp_alt"][0])
    assert np.isnan(stereo["disp_az"][0])
    assert not stereo["disp_is_valid"][0]
    assert len(stereo["disp_telescopes"][0]) == 0

    disp_combiner = StereoDispCombiner(
        prefix="disp",
        min_ang_diff=75 * u.deg,
    )
    stereo = disp_combiner.predict_table(mono_table)

    assert np.isfinite(stereo["disp_alt"][0])
    assert np.isfinite(stereo["disp_az"][0])
    assert stereo["disp_is_valid"][0]
    assert stereo["disp_telescopes"][0] == [1, 3]


def test_predict_disp_combiner_min_ang_diff_filters_combinations(mono_table):
    mono_predictions = mono_table[:3].copy()
    mono_predictions["disp_tel_is_valid"] = True

    stereo = StereoDispCombiner(
        prefix="disp",
        min_ang_diff=60 * u.deg,
    ).predict_table(mono_predictions)
    expected = StereoDispCombiner(prefix="disp").predict_table(mono_predictions[[0, 2]])

    assert stereo["disp_is_valid"][0]
    assert u.isclose(stereo["disp_alt"][0], expected["disp_alt"][0])
    assert u.isclose(stereo["disp_az"][0], expected["disp_az"][0])
    assert_array_equal(stereo["disp_telescopes"][0], [1, 3])


def test_predict_disp_combiner_min_ang_diff_lower_multiplicity(mono_table):
    stereo = StereoDispCombiner(
        prefix="disp",
        n_tel_combinations=3,
        min_ang_diff=85 * u.deg,
    ).predict_table(mono_table[:3])

    assert not stereo["disp_is_valid"][0]
    assert np.isnan(stereo["disp_alt"][0])
    assert np.isnan(stereo["disp_az"][0])
    assert len(stereo["disp_telescopes"][0]) == 0


def test_predict_disp_combiner_n_tel_combinations(mono_table):
    disp_combiner = StereoDispCombiner(
        prefix="disp",
        n_tel_combinations=3,
    )
    stereo = disp_combiner.predict_table(mono_table)

    assert_allclose(
        stereo["disp_alt"].quantity,
        [70.7338725, np.nan, 81, 70.5617748] * u.deg,
        atol=1e-7,
    )
    assert_allclose(
        stereo["disp_az"].quantity,
        [359.9419634, np.nan, 14.5, 359.84586059] * u.deg,
        atol=1e-7,
    )
    tel_ids = stereo["disp_telescopes"]
    assert_array_equal(tel_ids[0], [1, 3])
    assert_array_equal(tel_ids[1], [])
    assert_array_equal(tel_ids[2], [1])
    assert_array_equal(tel_ids[3], [1, 3, 4, 5])


def test_predict_disp_combiner_only_lower_multiplicities(mono_table):
    disp_combiner = StereoDispCombiner(
        prefix="disp",
        n_tel_combinations=3,
    )
    stereo = disp_combiner.predict_table(mono_table[:6])

    assert_allclose(
        stereo["disp_alt"].quantity,
        [70.7338725, np.nan, 81] * u.deg,
        atol=1e-7,
    )
    assert_allclose(
        stereo["disp_az"].quantity,
        [359.9419634, np.nan, 14.5] * u.deg,
        atol=1e-7,
    )

    disp_combiner = StereoDispCombiner(prefix="disp")
    stereo = disp_combiner.predict_table(mono_table[5:6])

    assert_allclose(stereo["disp_alt"].quantity, [81] * u.deg)
    assert_allclose(stereo["disp_az"].quantity, [14.5] * u.deg)


def test_predict_disp_combiner_empty_table(mono_table):
    disp_combiner = StereoDispCombiner(
        prefix="disp",
    )
    empty_table = mono_table[:0]
    stereo = disp_combiner.predict_table(empty_table)
    cols = [
        "obs_id",
        "event_id",
        "disp_alt",
        "disp_az",
        "disp_is_valid",
        "disp_telescopes",
    ]

    for col in cols:
        assert col in stereo.colnames
    assert len(stereo) == 0


def test_predict_disp_combiner_missing_disp_column(mono_table):
    disp_combiner = StereoDispCombiner(
        prefix="disp",
    )
    broken_table = mono_table.copy()
    del broken_table["disp_tel_parameter"]
    with pytest.raises(KeyError, match="Required DISP column"):
        disp_combiner.predict_table(broken_table)
