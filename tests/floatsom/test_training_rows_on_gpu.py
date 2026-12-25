"""Host training rows: one GPU copy for the training, no copy after it, and equal results."""

import gc
import weakref

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from floatsom.base.floatsom import FloatSOM
from floatsom.data.sources.array import ArrayDataSource
from floatsom.floatsom_params import FloatSOMParams, ProcessingConfig, SamplingConfig, TopologyConfig
from floatsom.processing import batch_processor
from floatsom.processing.batch_processor import BatchProcessor
from floatsom.processing.processing_params import BatchConfig
from floatsom.sampling.full_selector import FullSelector
from floatsom.sampling.random_selector import RandomSelector
from floatsom.topology.topology_factory import create_topology

from ..conftest import GPU_AVAILABLE

pytestmark = pytest.mark.skipif(not GPU_AVAILABLE, reason="Requires a GPU")

ITERATIONS = 6
MODES = ["full_batch", "minibatch"]


def _rows(seed=0):
    return np.random.default_rng(seed).normal(size=(300, 5)).astype(np.float32)


def _som(mode="full_batch", metric="cosine", samples_per_epoch=None, topology_type="rng"):
    sampling = SamplingConfig(method="full")
    selector = FullSelector()
    if samples_per_epoch is not None:
        sampling = SamplingConfig(method="random", samples_per_epoch=samples_per_epoch, random_seed=0)
        selector = RandomSelector(sampling)
    params = FloatSOMParams(
        input_dim=5, total_iterations=ITERATIONS, initialization_method="random", seed=0,
        sampling_config=sampling,
        topology_config=TopologyConfig(topology_type=topology_type, grid_size=4, num_nodes=16),
        processing_config=ProcessingConfig(
            chunk_size=64, method="batch", batch_mode=mode, distance_metric=metric,
            distance_metric_params={"p": 3.0} if metric == "norm_p" else None,
        ),
    )
    processor = BatchProcessor(BatchConfig(batch_mode=mode, chunk_size=64))
    return FloatSOM(selector, processor, create_topology(params), params)


class _Uploads(list):
    """The content and a weak reference of each GPU copy of host rows."""

    def alive(self):
        gc.collect()
        return [copy() for _, copy in self if copy() is not None]


def _release_finished_copies():
    """Let CuPy release the host arrays of its finished copies.

    CuPy can keep the host array of an asynchronous copy until its next copy or this call. On ROCm 6
    and later, CuPy 14 does this for all host arrays, because it reads their memory as pinned.
    """
    cp.cuda.get_current_stream().synchronize()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    gc.collect()


@pytest.fixture
def uploads(monkeypatch):
    record, asarray = _Uploads(), cp.asarray

    def recording_asarray(array, *args, **kwargs):
        copy = asarray(array, *args, **kwargs)
        if not isinstance(array, cp.ndarray) and np.shape(array)[1:] == (5,):
            record.append((np.array(array), weakref.ref(copy)))
        return copy

    monkeypatch.setattr(cp, "asarray", recording_asarray)
    return record


@pytest.mark.parametrize("mode", MODES)
def test_full_sampling_copies_the_rows_one_time(mode, uploads):
    rows = _rows()
    _som(mode).train(rows)
    assert len(uploads) == 1
    np.testing.assert_array_equal(uploads[0][0], rows)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("metric", ["cosine", "euclidean", "manhattan", "norm_p"])
def test_training_does_not_change_the_rows(mode, metric, uploads):
    rows, som = _rows(), _som(mode, metric)
    update_topology, seen = som.topology.update_topology, []

    def check_rows(weights, iteration):
        seen.extend(cp.asnumpy(copy) for copy in uploads.alive())
        np.testing.assert_array_equal(rows, _rows())
        return update_topology(weights, iteration)

    som.topology.update_topology = check_rows
    som.train(rows)
    for copy in seen:
        np.testing.assert_array_equal(copy, _rows())


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("topology_type", ["rng", "mst", "hexagonal"])
def test_host_rows_and_gpu_rows_give_bit_identical_weights(mode, topology_type):
    def train(rows):
        som = _som(mode, topology_type=topology_type)
        som.train(rows)
        return cp.asnumpy(som.weights), som.predict(_rows())

    for host, device in zip(train(_rows()), train(cp.asarray(_rows()))):
        np.testing.assert_array_equal(host, device)


def test_random_sampling_keeps_no_sample_of_an_earlier_iteration(uploads):
    som = _som(samples_per_epoch=50)
    update_topology, alive = som.topology.update_topology, []

    def count_copies(weights, iteration):
        alive.append(len(uploads.alive()))
        return update_topology(weights, iteration)

    som.topology.update_topology = count_copies
    som.train(_rows())
    assert len(uploads) == ITERATIONS
    assert alive == [0] * ITERATIONS


def test_the_copy_is_released_before_the_last_graph_update(uploads):
    som, alive = _som(), []
    finalize_topology = som.topology.finalize_topology

    def count_copies(weights):
        alive.append(len(uploads.alive()))
        return finalize_topology(weights)

    som.topology.finalize_topology = count_copies
    som.train(_rows())
    assert alive == [0]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("place", ["graph update", "weight update"])
def test_a_failed_training_releases_the_rows(place, error, uploads, monkeypatch):
    rows, som = _rows(), _som()

    def fail(*args, **kwargs):
        raise error("synthetic failure")

    if place == "graph update":
        som.topology.update_topology = fail
    else:
        monkeypatch.setattr(batch_processor, "update_weights_vectorized", fail)
    try:
        som.train(rows)
    except error:
        pass
    host = weakref.ref(rows)
    del rows
    assert len(uploads) == 1
    assert uploads.alive() == []
    _release_finished_copies()
    assert host() is None


def test_a_trained_som_does_not_keep_the_host_rows():
    rows, som = _rows(), _som()
    som.train(rows)
    host = weakref.ref(rows)
    del rows
    _release_finished_copies()
    assert host() is None


def test_a_second_training_reads_the_rows_again(uploads):
    rows, som = _rows(), _som()
    som.train(rows)
    rows *= 2
    som.train(rows)
    np.testing.assert_array_equal(uploads[-1][0], 2 * _rows())


def test_a_new_data_source_replaces_the_rows_of_the_processor():
    """A direct user can call initialize again without finalize."""
    first, second = _rows(1), _rows(2)

    def update(*sources):
        som = _som(topology_type="hexagonal")
        for rows in sources:
            som._initialize_with_data_source(ArrayDataSource(rows))
            som.params.current_radius = som.params.initial_radius
            som.params.current_learning_rate = 0.5
            som.params.current_momentum = 0.0
            som.params.delta_weights = None
            weights = som.processor.process_samples(
                rows, cp.asarray(_rows(3)[:16]), som.topology, som.params)
        return cp.asnumpy(weights)

    np.testing.assert_array_equal(update(first, second), update(second))
