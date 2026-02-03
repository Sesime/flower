# Copyright 2025 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Memory profiling tests for simulation memory leak verification.

These tests verify that the memory leak fixes in the simulation engine work
correctly. The fixes address:

1. _cid_to_future dictionary in VirtualClientEngineActorPool - entries are now
   properly deleted after results are fetched instead of just reset to None.

2. run_infos in DeprecatedRunInfoStore - added clear_run() and clear_all_runs()
   methods to allow cleanup of contexts.

3. Ray ObjectRef references - futures are now explicitly deleted after ray.get()
   to help Ray's garbage collection.

4. node_info_stores - added _cleanup_node_info_stores() function to clean up
   after runs complete.
"""

import gc

import ray

from flwr.client import Client, NumPyClient
from flwr.client.run_info_store import DeprecatedRunInfoStore
from flwr.clientapp import ClientApp
from flwr.common import (
    Config,
    Context,
    Message,
    MessageTypeLegacy,
    Scalar,
)
from flwr.common.constant import NUM_PARTITIONS_KEY, PARTITION_ID_KEY
from flwr.common.recorddict_compat import (
    getpropertiesins_to_recorddict,
)
from flwr.common.recorddict_compat_test import _get_valid_getpropertiesins
from flwr.simulation.ray_transport.ray_actor import (
    ClientAppActor,
    VirtualClientEngineActor,
    VirtualClientEngineActorPool,
)


class SimpleClient(NumPyClient):
    """A simple client for memory tests."""

    def __init__(self, node_id: int) -> None:
        self.node_id = node_id

    def get_properties(self, config: Config) -> dict[str, Scalar]:
        """Return properties."""
        return {"node_id": self.node_id}


def get_simple_client(context: Context) -> Client:
    """Return a SimpleClient converted to Client type."""
    return SimpleClient(context.node_id).to_client()


def test_cid_to_future_cleanup() -> None:
    """Test that _cid_to_future entries are cleaned up after fetching results.

    This test verifies the fix for the memory leak where _cid_to_future
    entries were never deleted, causing unbounded growth.
    """
    client_resources = {"num_cpus": 1, "num_gpus": 0.0}

    def create_actor_fn() -> type[VirtualClientEngineActor]:
        return ClientAppActor.options(**client_resources).remote()

    ray.init(include_dashboard=False, num_cpus=4)

    pool = VirtualClientEngineActorPool(
        create_actor_fn=create_actor_fn,
        client_resources=client_resources,
    )

    num_clients = 20
    num_rounds = 5

    getproperties_ins = _get_valid_getpropertiesins()
    recorddict = getpropertiesins_to_recorddict(getproperties_ins)

    def _load_app() -> ClientApp:
        return ClientApp(client_fn=get_simple_client)

    for round_num in range(num_rounds):
        # Submit jobs for all clients with unique cids per round
        for client_id in range(num_clients):
            cid = f"client_{client_id}_round_{round_num}"

            node_info_store = DeprecatedRunInfoStore(
                node_id=client_id,
                node_config={
                    PARTITION_ID_KEY: str(client_id),
                    NUM_PARTITIONS_KEY: str(num_clients),
                },
            )
            node_info_store.register_context(run_id=0)
            context = node_info_store.retrieve_context(run_id=0)

            message = Message(
                content=recorddict,
                dst_node_id=client_id,
                message_type=MessageTypeLegacy.GET_PROPERTIES,
                group_id=str(0),
            )
            message.metadata.__dict__["_run_id"] = 0

            pool.submit_client_job(
                lambda a, c_fn, j_fn, nid_, state: a.run.remote(c_fn, j_fn, nid_, state),
                (_load_app, message, cid, context),
            )

        # Collect all results
        for client_id in range(num_clients):
            cid = f"client_{client_id}_round_{round_num}"
            _, _ = pool.get_client_result(cid, timeout=None)

        gc.collect()

        # After fetching results, _cid_to_future should be empty
        # (entries are deleted after results are fetched)
        cid_dict_size = len(pool._cid_to_future)
        print(f"Round {round_num + 1}: _cid_to_future has {cid_dict_size} entries")

        # With the fix, the dictionary should be empty after all results are fetched
        assert cid_dict_size == 0, (
            f"Memory leak: _cid_to_future has {cid_dict_size} entries "
            f"(expected 0 after fetching all results)"
        )

    pool.terminate_all_actors()
    ray.shutdown()

    print("\n✓ _cid_to_future cleanup working correctly")


def test_run_info_store_cleanup() -> None:
    """Test that DeprecatedRunInfoStore.run_infos can be cleaned up.

    This test verifies the new clear_run() and clear_all_runs() methods
    work correctly.
    """
    num_nodes = 5
    num_runs = 10

    stores: dict[int, DeprecatedRunInfoStore] = {}

    # Create stores for each node
    for node_id in range(num_nodes):
        stores[node_id] = DeprecatedRunInfoStore(
            node_id=node_id,
            node_config={
                PARTITION_ID_KEY: str(node_id),
                NUM_PARTITIONS_KEY: str(num_nodes),
            },
        )

    # Register contexts for multiple runs
    for run_id in range(num_runs):
        for node_id in range(num_nodes):
            stores[node_id].register_context(run_id=run_id)

    # Verify all contexts are registered
    total_entries = sum(len(store.run_infos) for store in stores.values())
    assert total_entries == num_nodes * num_runs, (
        f"Expected {num_nodes * num_runs} entries, got {total_entries}"
    )
    print(f"Registered {total_entries} context entries")

    # Test clear_run() - clear a specific run
    for node_id in range(num_nodes):
        stores[node_id].clear_run(run_id=5)

    total_after_clear_one = sum(len(store.run_infos) for store in stores.values())
    expected_after_clear_one = num_nodes * (num_runs - 1)
    assert total_after_clear_one == expected_after_clear_one, (
        f"Expected {expected_after_clear_one} entries after clearing run 5, "
        f"got {total_after_clear_one}"
    )
    print(f"After clear_run(5): {total_after_clear_one} entries")

    # Test get_run_ids()
    for node_id in range(num_nodes):
        run_ids = stores[node_id].get_run_ids()
        assert 5 not in run_ids, "Run 5 should have been cleared"
        assert len(run_ids) == num_runs - 1

    print("✓ get_run_ids() returns correct run IDs")

    # Test clear_all_runs()
    for node_id in range(num_nodes):
        stores[node_id].clear_all_runs()

    total_after_clear_all = sum(len(store.run_infos) for store in stores.values())
    assert total_after_clear_all == 0, (
        f"Expected 0 entries after clear_all_runs(), got {total_after_clear_all}"
    )
    print(f"After clear_all_runs(): {total_after_clear_all} entries")

    print("\n✓ DeprecatedRunInfoStore cleanup methods working correctly")


def test_actor_pool_terminate_cleanup() -> None:
    """Test that terminate_all_actors() cleans up tracking state.

    This test verifies that terminating the pool also clears internal
    tracking dictionaries.
    """
    client_resources = {"num_cpus": 1, "num_gpus": 0.0}

    def create_actor_fn() -> type[VirtualClientEngineActor]:
        return ClientAppActor.options(**client_resources).remote()

    ray.init(include_dashboard=False, num_cpus=4)

    pool = VirtualClientEngineActorPool(
        create_actor_fn=create_actor_fn,
        client_resources=client_resources,
    )

    num_clients = 10

    getproperties_ins = _get_valid_getpropertiesins()
    recorddict = getpropertiesins_to_recorddict(getproperties_ins)

    def _load_app() -> ClientApp:
        return ClientApp(client_fn=get_simple_client)

    # Submit and fetch some jobs
    for client_id in range(num_clients):
        cid = f"client_{client_id}"

        node_info_store = DeprecatedRunInfoStore(
            node_id=client_id,
            node_config={
                PARTITION_ID_KEY: str(client_id),
                NUM_PARTITIONS_KEY: str(num_clients),
            },
        )
        node_info_store.register_context(run_id=0)
        context = node_info_store.retrieve_context(run_id=0)

        message = Message(
            content=recorddict,
            dst_node_id=client_id,
            message_type=MessageTypeLegacy.GET_PROPERTIES,
            group_id=str(0),
        )
        message.metadata.__dict__["_run_id"] = 0

        pool.submit_client_job(
            lambda a, c_fn, j_fn, nid_, state: a.run.remote(c_fn, j_fn, nid_, state),
            (_load_app, message, cid, context),
        )

    for client_id in range(num_clients):
        cid = f"client_{client_id}"
        _, _ = pool.get_client_result(cid, timeout=None)

    # Terminate the pool
    pool.terminate_all_actors()

    # Verify all tracking state is cleared
    assert len(pool._cid_to_future) == 0, (
        f"_cid_to_future should be empty after terminate, has {len(pool._cid_to_future)}"
    )
    assert len(pool.actor_to_remove) == 0, (
        f"actor_to_remove should be empty after terminate, has {len(pool.actor_to_remove)}"
    )
    assert len(pool._future_to_actor) == 0, (
        f"_future_to_actor should be empty after terminate, has {len(pool._future_to_actor)}"
    )

    ray.shutdown()

    print("\n✓ terminate_all_actors() cleanup working correctly")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing _cid_to_future cleanup (verifying fix)")
    print("=" * 60)
    test_cid_to_future_cleanup()

    print("\n" + "=" * 60)
    print("Testing DeprecatedRunInfoStore cleanup methods")
    print("=" * 60)
    test_run_info_store_cleanup()

    print("\n" + "=" * 60)
    print("Testing terminate_all_actors() cleanup")
    print("=" * 60)
    test_actor_pool_terminate_cleanup()

    print("\n" + "=" * 60)
    print("All memory leak fixes verified successfully!")
    print("=" * 60)
