"""The PCA initialization must see rows from the full dataset, not only the first rows."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from floatsom.data.sources.array import ArrayDataSource
from floatsom.data.sources.file import FileDataSource

from ..conftest import GPU_AVAILABLE

requires_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="Requires a GPU")


def _indexed_rows(n_rows):
    """Column 0 holds the row number, so a sample shows which rows it took."""
    data = np.zeros((n_rows, 2), dtype=np.float32)
    data[:, 0] = np.arange(n_rows)
    return data


def _array_source(data, tmp_path):
    return ArrayDataSource(data)


def _npy_source(data, tmp_path):
    path = tmp_path / "data.npy"
    np.save(path, data)
    return FileDataSource(str(path))


def _fast_source(data, tmp_path):
    from floatsom.data.fast_array_store import FastArrayStore

    path = str(tmp_path / "data.fast")
    store = FastArrayStore(path, mode="w")
    store.create(shape=data.shape, dtype=np.float32, chunks=(100, data.shape[1]))[:] = data
    store.close()
    return FileDataSource(path)


def _zarr_source(data, tmp_path):
    zarr = pytest.importorskip("zarr")
    path = str(tmp_path / "data.zarr")
    array = zarr.open(path, mode="w", shape=data.shape, chunks=(64, data.shape[1]), dtype="f4")
    array[:] = data
    return FileDataSource(path)


SOURCES = {"array": _array_source, "npy": _npy_source, "fast": _fast_source, "zarr": _zarr_source}


def _sample_rows(source, count, seed):
    source.initialization_seed = seed
    return np.asarray(source.get_initialization_sample(count, use_gpu=False))[:, 0].astype(int)


@pytest.mark.parametrize("kind", sorted(SOURCES))
def test_the_sample_spans_the_full_dataset(kind, tmp_path):
    source = SOURCES[kind](_indexed_rows(20_000), tmp_path)
    rows = _sample_rows(source, 2_000, seed=7)
    counts, _ = np.histogram(rows, bins=20, range=(0, 20_000))
    assert len(rows) == 2_000
    assert counts.min() >= 50 and counts.max() <= 150


@pytest.mark.parametrize("kind", sorted(SOURCES))
def test_the_seed_selects_the_rows(kind, tmp_path):
    source = SOURCES[kind](_indexed_rows(5_000), tmp_path)
    first = _sample_rows(source, 500, seed=1)
    np.testing.assert_array_equal(first, _sample_rows(source, 500, seed=1))
    assert not np.array_equal(first, _sample_rows(source, 500, seed=2))


@pytest.mark.parametrize("n_rows,count", [
    (1, 1), (2, 1), (300, 255), (300, 256), (300, 257), (257, 256),
    (1000, 999), (1000, 1000), (1000, 1001), (4097, 1234),
])
def test_the_sample_has_the_exact_number_of_different_rows(n_rows, count):
    for seed in range(5):
        rows = _sample_rows(ArrayDataSource(_indexed_rows(n_rows)), count, seed)
        assert len(rows) == min(n_rows, count)
        assert np.all(np.diff(rows) > 0)
        assert rows.min() >= 0 and rows.max() < n_rows


def test_each_row_can_be_selected():
    seen = set()
    for seed in range(200):
        seen.update(_sample_rows(ArrayDataSource(_indexed_rows(50)), 10, seed))
    assert seen == set(range(50))


def test_the_sample_does_not_change_the_global_random_state():
    np.random.seed(3)
    expected = np.random.rand(4)
    np.random.seed(3)
    _sample_rows(ArrayDataSource(_indexed_rows(500)), 50, seed=3)
    np.testing.assert_array_equal(np.random.rand(4), expected)


def test_a_source_without_a_limit_gives_all_rows():
    rows = _sample_rows(ArrayDataSource(_indexed_rows(500)), None, seed=3)
    np.testing.assert_array_equal(rows, np.arange(500))


def _ordered_data(n_rows, n_first):
    """The first rows change on feature 0, the other rows change much more on feature 1."""
    rng = np.random.default_rng(0)
    data = np.zeros((n_rows, 4), dtype=np.float32)
    data[:n_first, 0] = rng.normal(0, 1, n_first)
    data[n_first:, 1] = rng.normal(0, 10, n_rows - n_first)
    data[:, 2:] = rng.normal(0, 0.01, (n_rows, 2))
    return data


def _som(topology_type, seed=0):
    from floatsom.base.floatsom import FloatSOM
    from floatsom.floatsom_params import FloatSOMParams, ProcessingConfig, TopologyConfig
    from floatsom.processing.batch_processor import BatchProcessor
    from floatsom.processing.processing_params import BatchConfig
    from floatsom.sampling.full_selector import FullSelector
    from floatsom.topology.topology_factory import create_topology

    params = FloatSOMParams(
        input_dim=4, total_iterations=2, initialization_method="pca", seed=seed,
        topology_config=TopologyConfig(topology_type=topology_type, grid_size=4, num_nodes=16),
        processing_config=ProcessingConfig(chunk_size=64, method="batch"),
    )
    processor = BatchProcessor(BatchConfig(batch_mode="full_batch", chunk_size=64))
    return FloatSOM(FullSelector(), processor, create_topology(params), params)


@requires_gpu
@pytest.mark.parametrize("topology_type", ["mst", "rng"])
def test_pca_weights_follow_the_variance_of_all_rows(topology_type):
    som = _som(topology_type)
    weights = cp.asnumpy(som.topology.initialize_weights(cp.asarray(_ordered_data(4_000, 100))))
    assert np.abs(weights[:, 1]).max() > 0.9


@requires_gpu
def test_tree_weights_do_not_depend_on_the_row_order():
    data = _ordered_data(4_000, 100)
    shuffled = data[np.random.default_rng(1).permutation(len(data))]
    first = cp.asnumpy(_som("rng").topology.initialize_weights(cp.asarray(data)))
    second = cp.asnumpy(_som("rng").topology.initialize_weights(cp.asarray(shuffled)))
    np.testing.assert_allclose(np.abs(first), np.abs(second), atol=1e-3)


class _RecordingSource(ArrayDataSource):
    """A real array source that records each request."""

    requests = ()

    def get_initialization_sample(self, *args, **kwargs):
        self.requests += ((args, kwargs, self.initialization_seed),)
        return super().get_initialization_sample(*args, **kwargs)


@requires_gpu
@pytest.mark.parametrize("topology_type,limit", [("mst", 100_000), ("rng", 100_000), ("grid", None), ("hexagonal", None)])
def test_training_asks_the_source_for_the_rows_of_the_topology(topology_type, limit):
    som = _som(topology_type, seed=11)
    source = _RecordingSource(_ordered_data(1_000, 100))
    som._initialize_with_data_source(source)
    (args, kwargs, seed), = source.requests
    assert (args[0] if args else kwargs.get("max_samples")) == limit
    assert seed == 11
    assert som.weights.shape == (16, 4)


@requires_gpu
def test_a_map_with_more_nodes_than_the_limit_gets_one_row_for_each_node():
    from floatsom.topology.mst_topology import MSTTopology

    assert MSTTopology(num_nodes=16, input_dim=4, seed=0).initialization_sample_rows == 100_000
    topology = MSTTopology.__new__(MSTTopology)
    topology._grid_slot_count = 250_000
    assert topology.initialization_sample_rows == 250_000


@requires_gpu
def test_the_file_source_gpu_limit_also_spans_the_dataset(tmp_path, monkeypatch):
    source = _npy_source(_indexed_rows(20_000), tmp_path)

    class _SmallDevice:
        mem_info = (int(2_000 * 2 * 4 / 0.3) + 8, 0)

    monkeypatch.setattr(cp.cuda, "Device", lambda *a: _SmallDevice())
    rows = cp.asnumpy(source.get_initialization_sample())[:, 0]
    assert 1_900 <= len(rows) <= 2_100
    assert rows.max() > 19_000
