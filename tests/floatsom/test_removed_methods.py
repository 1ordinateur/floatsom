"""FloatSOM has no ``hdsssom`` sampling and no ``colors`` processing.

A configuration with one of these methods stops with the permitted values.
Settings and models that an older version saved with a different method still
load. These older files name the parameters of the two removed methods.
"""

import json

import numpy as np
import pytest

pytest.importorskip("cupy")

from floatsom.base.floatsom import FloatSOM
from floatsom.base.floatsom_factories import (
    create_floatsom,
    get_available_processing_methods,
    get_available_sampling_methods,
)
from floatsom.floatsom_params import FloatSOMParams, ProcessingConfig, SamplingConfig

# The settings that only the two methods used, with values that an older version wrote.
OLD_SAMPLING = {
    "block_size": 1000,
    "p_block_difficulty": 0.9,
    "p_exemplar_difficulty": 0.7,
    "alpha": 0.9,
    "min_blocks_to_select": 1,
    "enable_dynamic_lr": False,
    "lr_min": 0.001,
    "lr_max": 0.1,
}
OLD_PROCESSING = {
    "processing_mode": "equal_sized",
    "sample_order": "random",
    "max_rounds": 1,
    "num_color_sets": None,
    "color_set_algorithm": "greedy_balanced",
    "scale_color_updates_by_fraction": True,
    "recompute_bmus_per_color_set": False,
    "enable_adaptive_bmu": True,
    "bmu_recalc_initial": None,
    "bmu_recalc_decay_type": "exponential",
    "bmu_recalc_min_samples": 1000,
}
OLD_RAY = {"color_stage_timeout_s": 0.0, "iteration_timeout_max_retries": 1}
REMOVED_NAMES = [*OLD_SAMPLING, *OLD_PROCESSING, *OLD_RAY]
SAMPLING_MESSAGE = r"Invalid sampling method: hdsssom\. Must be one of \['full', 'random'\]"
PROCESSING_MESSAGE = r"Invalid processing method: colors\. Must be one of \['batch'\]"


def old_settings(method="batch", sampling="random"):
    """Return the settings dict that an older version saved."""
    return {
        "input_dim": 3,
        "seed": 5,
        "sampling_config": {"method": sampling, "target_proportion": 0.3, **OLD_SAMPLING},
        "processing_config": {
            "method": method,
            "chunk_size": 64,
            "ray_config": {
                "chunk_size": 64, "storage_path": "shared", "local_storage_path": "local",
                "iteration_timeout_s": 7.0, **OLD_RAY,
            },
            **OLD_PROCESSING,
        },
        "topology_config": {"topology_type": "hexagonal", "grid_size": 4},
    }


def test_hdsssom_stops_and_the_message_lists_the_permitted_methods():
    with pytest.raises(ValueError, match=SAMPLING_MESSAGE):
        FloatSOMParams(input_dim=3, sampling_config=SamplingConfig(method="hdsssom"))


def test_colors_stops_and_the_message_lists_the_permitted_methods():
    with pytest.raises(ValueError, match=PROCESSING_MESSAGE):
        FloatSOMParams(input_dim=3, processing_config=ProcessingConfig(method="colors"))


@pytest.mark.parametrize("change,message", [
    ({"sampling": "hdsssom"}, SAMPLING_MESSAGE),
    ({"method": "colors"}, PROCESSING_MESSAGE),
])
def test_old_settings_with_a_removed_method_stop_with_the_permitted_methods(change, message):
    with pytest.raises(ValueError, match=message):
        FloatSOMParams.from_dict(old_settings(**change))


def test_available_methods():
    assert get_available_sampling_methods() == ["full", "random"]
    assert get_available_processing_methods() == ["batch"]


def test_old_settings_load_without_the_removed_parameters():
    data = old_settings()
    params = FloatSOMParams.from_dict(data)
    assert params.seed == 5
    assert params.sampling_config.target_proportion == 0.3
    assert params.processing_config.chunk_size == 64
    assert params.processing_config.ray_config.iteration_timeout_s == 7.0
    assert data == old_settings()  # The input stays as it was.
    text = json.dumps(params.to_dict())
    assert [name for name in REMOVED_NAMES if f'"{name}"' in text] == []


def test_a_removed_parameter_in_the_wrong_section_is_still_unknown():
    with pytest.raises(ValueError, match="Unknown setting 'topology_config.alpha'"):
        FloatSOMParams.from_dict({"input_dim": 3, "topology_config": {"alpha": 0.9}})


def test_a_model_of_an_older_version_loads_and_predicts(tmp_path):
    rng = np.random.default_rng(4)
    data = rng.normal(size=(40, 3)).astype(np.float32)
    weights = rng.normal(size=(16, 3)).astype(np.float32)
    path = tmp_path / "old_model.npz"
    metadata = {
        "format": "floatsom-model", "version": 1, "params": old_settings(),
        "grid_reform": None, "feature_names": None,
    }
    np.savez(path, weights=weights, metadata=np.array(json.dumps(metadata)))

    som = FloatSOM.load(path)

    expected = ((data[:, None, :] - weights[None]) ** 2).sum(axis=2).argmin(axis=1)
    np.testing.assert_array_equal(som.predict(data), expected)
    assert not set(REMOVED_NAMES) & set(vars(som.params.processing_config))
    assert not set(REMOVED_NAMES) & set(vars(som.params.sampling_config))
