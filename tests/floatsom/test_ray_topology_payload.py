"""The driver serialises a changed topology one time, and each Ray worker gets it."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")
pytest.importorskip("ray")

from floatsom.floatsom_params import RayConfig
from floatsom.processing.processing_params import BatchConfig
from floatsom.processing.ray_ops.ray_batch_processor import RayBatchProcessor

WORKERS = 3


class _Topology:
    """It becomes a string on the workers and counts its serialisations on the driver."""

    def __init__(self, label):
        self.label = label
        self.serialised = 0

    def __reduce__(self):
        self.serialised += 1
        return str, (self.label,)


def _start_workers(ray):
    # A class in a function: Ray sends it by value, and the workers do not import this test.
    class Worker:
        def __init__(self):
            self.payloads = []

        def process_batch_iteration(self, weights, topology, *args, **kwargs):
            self.payloads.append(topology)
            return {"status": "success", "worker_id": 0, "samples_processed": 1}

        def received(self):
            return self.payloads

    return [ray.remote(num_cpus=0)(Worker).remote() for _ in range(WORKERS)]


@pytest.fixture
def processor(ray_context, tmp_path):
    ray_config = RayConfig(
        chunk_size=64, num_gpus=1,
        storage_path=str(tmp_path / "shared"), local_storage_path=str(tmp_path / "local"),
    )
    processor = RayBatchProcessor(BatchConfig(batch_mode="full_batch", chunk_size=64), ray_config)
    manager = processor.worker_manager
    manager.workers = _start_workers(ray_context)
    manager.data_distributed, manager.total_samples = True, 3
    manager.collective_group_name = "test"
    yield processor
    for worker in manager.workers:
        ray_context.kill(worker)
    manager.workers = []


def test_each_topology_is_serialised_one_time_and_each_worker_gets_it(processor, ray_context):
    first, second = _Topology("first"), _Topology("second")
    weights = np.zeros((1, 1), dtype=np.float32)

    def iterate(topology, iteration):
        processor.process_samples(None, weights, topology, SimpleNamespace(current_iteration=iteration))

    iterate(first, 0)
    iterate(first, 1)
    processor.update_topology(second)
    iterate(second, 2)
    iterate(second, 3)

    received = ray_context.get([worker.received.remote() for worker in processor.worker_manager.workers])
    assert received == [["first", None, "second", None]] * WORKERS
    assert (first.serialised, second.serialised) == (1, 1)
