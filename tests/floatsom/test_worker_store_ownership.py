"""A Ray worker deletes only the local shards that it wrote, never a user store."""

import os

import numpy as np
import pytest

pytest.importorskip("cupy")
pytest.importorskip("ray")

from floatsom.data.fast_array_store import FastArrayStore
from floatsom.processing.ray_ops.workers.ray_pipeline_base_worker import RayPipelineBaseWorker

from ..conftest import GPU_AVAILABLE

pytestmark = pytest.mark.skipif(not GPU_AVAILABLE, reason="Requires a GPU")


@pytest.fixture
def worker(tmp_path):
    return RayPipelineBaseWorker(
        worker_id=0, num_gpus=1, gpu_id=0, chunk_size=8,
        worker_config={"local_storage_path": str(tmp_path / "local")},
    )


@pytest.fixture
def user_store(tmp_path):
    path = str(tmp_path / "user" / "training.fast")
    os.makedirs(os.path.dirname(path))
    store = FastArrayStore(path, mode="w")
    store.create(shape=(32, 3), dtype=np.float32, chunks=(8, 3))[:] = np.arange(96).reshape(32, 3)
    store.close()
    return path


def _tree(path):
    return sorted(os.path.join(root, name) for root, _, names in os.walk(path) for name in names)


def test_the_constructor_sets_the_profile_state(worker):
    assert worker._worker_profile is None
    assert worker._worker_profile_active is False
    assert worker._worker_profile_written is False


def test_cleanup_keeps_a_user_store(worker, user_store):
    before = _tree(user_store)
    worker.use_existing_fast_array(user_store)
    worker.cleanup()
    assert _tree(user_store) == before
    assert worker.data_path is None


def test_cleanup_deletes_a_written_shard(worker):
    meta = worker.write_fast_array_shard(np.ones((16, 3), np.float32), 0)
    assert os.path.exists(meta["path"])
    worker.cleanup()
    assert not os.path.exists(meta["path"])


def test_cleanup_deletes_a_local_copy_and_keeps_its_source(worker, user_store):
    before = _tree(user_store)
    worker.create_local_fast_array(user_store, 0, 16, 0, run_id="run")
    local = worker.data_path
    assert os.path.exists(local)
    worker.cleanup()
    assert not os.path.exists(local)
    assert _tree(user_store) == before


def test_cleanup_deletes_a_shard_from_zarr_and_keeps_the_zarr_store(worker, tmp_path):
    zarr = pytest.importorskip("zarr")
    path = str(tmp_path / "source.zarr")
    array = zarr.open_array(path, mode="w", shape=(32, 3), chunks=(8, 3), dtype="f4")
    array[:] = 1.0
    before = _tree(path)
    worker.create_local_fast_array_from_zarr(path, 0, 16, 0, run_id="run")
    local = worker.data_path
    worker.cleanup()
    assert not os.path.exists(local)
    assert _tree(path) == before


def test_a_user_store_after_a_shard_is_not_deleted(worker, user_store):
    worker.write_fast_array_shard(np.ones((16, 3), np.float32), 0)
    before = _tree(user_store)
    worker.use_existing_fast_array(user_store)
    worker.cleanup()
    assert _tree(user_store) == before


def test_cleanup_keeps_the_shard_of_another_worker_in_the_same_run(worker, user_store):
    worker.create_local_fast_array(user_store, 0, 16, 0, run_id="run")
    other = os.path.join(os.path.dirname(worker.data_path), "shard_1")
    os.makedirs(other)
    worker.cleanup()
    assert os.path.isdir(other)


def test_cleanup_can_run_two_times(worker):
    worker.write_fast_array_shard(np.ones((16, 3), np.float32), 0)
    worker.cleanup()
    worker.cleanup()
