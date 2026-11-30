"""Reference values for the neighbourhood and the count-based normalization.

The expected values come from the written formulas, not from floatsom code.
"""

import math

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from floatsom.processing.utils import apply_normalization, bubble_influence, gaussian_influence

from ..conftest import GPU_AVAILABLE

pytestmark = pytest.mark.skipif(not GPU_AVAILABLE, reason="Requires a GPU")


@pytest.mark.parametrize("radius", [0.0, 0.01, 0.5, 1.0, 3.0, 7.5])
def test_gaussian_influence_has_a_sigma_of_one_third_of_the_radius(radius):
    distance = [0.0, 0.005, 0.3, 1.0, 2.0, 5.0]
    sigma = max(radius / 3.0, 0.01)
    expected = [math.exp(-d * d / (2.0 * sigma * sigma)) for d in distance]
    result = gaussian_influence(cp.asarray(distance, cp.float64), radius)
    np.testing.assert_allclose(cp.asnumpy(result), expected, rtol=1e-6, atol=1e-30)


def test_bubble_influence_includes_the_radius():
    distance = cp.asarray([0.0, 1.999, 2.0, 2.001, 9.0], cp.float32)
    result = cp.asnumpy(bubble_influence(distance, 2.0))
    np.testing.assert_array_equal(result, [1, 1, 1, 0, 0])
    assert result.dtype == np.float32


@pytest.mark.parametrize("ratio", [0.2, 0.5, 1.0])
@pytest.mark.parametrize("batch", [4, 400])
def test_count_based_normalization_adds_the_virtual_samples(batch, ratio):
    influence = [0.0, 1.0, 10.0, 100.0]
    update = [[1.0, -2.0], [3.0, 4.0], [5.0, 6.0], [-7.0, 8.0]]
    virtual = max(ratio * batch / 4, 1.0)
    expected = [[value / (weight + virtual) for value in row] for row, weight in zip(update, influence)]
    result = apply_normalization(
        cp.asarray(update, cp.float64), cp.asarray(influence, cp.float64), batch,
        "count_based", virtual_ratio=ratio,
    )
    np.testing.assert_allclose(cp.asnumpy(result), expected, rtol=1e-12)
