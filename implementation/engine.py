import os
import time
from typing import Dict, List, Tuple, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch

from implementation.client import Client
from implementation.topology import DynamicTopology
from implementation.aggregation import decentralized_fedavg
from implementation.attacks import apply_sign_flip


class ParallelDecentralizedEngine:
    """
    Parallel orchestration engine for Decentralized Federated Learning.
    Executes client local training, weight aggregation, and evaluation
    concurrently across a persistent pool of worker threads.
    """
    def __init__(
        self,
        clients: Dict[int, Client],
        topology: DynamicTopology,
        max_workers: Optional[int] = None,
        attack: str = "none",
        malicious_clients: Optional[Set[int]] = None,
        sign_flip_scale: float = 1.0,
    ):
        self.clients = clients
        self.num_clients = len(clients)
        self.topology = topology
        self.attack = attack
        self.malicious_clients: Set[int] = set(malicious_clients) if malicious_clients else set()
        self.sign_flip_scale = float(sign_flip_scale)

        # Cap workers cleanly on CPU/CUDA (use 1 GPU worker when offloading large models to avoid cuDNN contention)
        sample_client = next(iter(clients.values()), None)
        self._trainable_param_keys: Optional[Set[str]] = (
            {name for name, _ in sample_client.model.named_parameters()}
            if sample_client is not None else None
        )
        is_cuda = sample_client is not None and sample_client.device.type == "cuda"
        is_offload = sample_client is not None and getattr(sample_client, "offload_to_cpu", False)

        if max_workers is None:
            if is_cuda:
                self.max_workers = 1 if is_offload else min(self.num_clients, 4)
            else:
                cpu_count = os.cpu_count() or 4
                self.max_workers = min(self.num_clients, max(4, min(8, cpu_count)))
        else:
            self.max_workers = max_workers

        # Prevent each Python worker thread from spawning nested OpenMP intra-op threads on CPU
        if sample_client is not None and sample_client.device.type == "cpu":
            torch.set_num_threads(1)

        # Reuse persistent executors: GPU offload runs cleanly on 1 stream while CPU FedAvg runs in parallel
        cpu_agg_workers = min(self.num_clients, max(4, min(8, os.cpu_count() or 4))) if is_offload else self.max_workers
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self._agg_executor = (
            ThreadPoolExecutor(max_workers=cpu_agg_workers)
            if cpu_agg_workers != self.max_workers else self._executor
        )

    def close(self):
        """Shuts down the persistent worker pool(s)."""
        if getattr(self, "_agg_executor", None) is not None and self._agg_executor is not getattr(self, "_executor", None):
            self._agg_executor.shutdown(wait=True)
        self._agg_executor = None
        if getattr(self, "_executor", None) is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __del__(self):
        self.close()

    def parallel_train(self, epochs: int = 1) -> Dict[int, Tuple[float, float]]:
        """
        Executes local training for all clients in parallel.
        Returns:
            Dict[client_id, (train_loss, train_accuracy)]
        """
        results: Dict[int, Tuple[float, float]] = {}

        def _train_worker(cid: int, client: Client):
            loss, acc = client.train_epoch(epochs=epochs)
            return cid, (loss, acc)

        futures = [
            self._executor.submit(_train_worker, cid, self.clients[cid])
            for cid in range(self.num_clients)
        ]
        for future in as_completed(futures):
            cid, res = future.result()
            results[cid] = res

        return results

    def parallel_exchange_and_aggregate(
        self,
        round_num: int,
        pre_train_weights: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    ) -> Dict[int, List[int]]:
        """
        1. Obtains the dynamic neighbor graph for round_num.
        2. Gathers current weights from all clients in parallel.
        3. Applies model-poisoning (if enabled) to malicious clients' shared weights.
        4. Aggregates neighbor weights using FedAvg in parallel.
        5. Updates each client's model weights.

        Returns:
            round_topology: Dict[client_id, List[neighbor_ids]]
        """
        # Step 1: Dynamic neighborhood generation for this iteration
        round_topology = self.topology.get_neighbors_for_round(round_num)

        # Step 2: Extract current model weights in parallel
        current_weights: Dict[int, Dict[str, torch.Tensor]] = {}

        def _get_weights_worker(cid: int, client: Client):
            return cid, client.get_weights()

        futures = [
            self._agg_executor.submit(_get_weights_worker, cid, self.clients[cid])
            for cid in range(self.num_clients)
        ]
        for future in as_completed(futures):
            cid, w = future.result()
            current_weights[cid] = w

        # Step 2b: Apply sign-flipping to malicious clients' outgoing neighbor weights
        shared_weights = dict(current_weights)
        if self.attack == "sign_flipping" and pre_train_weights:
            def _poison_worker(cid: int):
                return cid, apply_sign_flip(
                    pre_weights=pre_train_weights[cid],
                    post_weights=current_weights[cid],
                    scale=self.sign_flip_scale,
                    param_keys=self._trainable_param_keys,
                )

            poison_futures = [
                self._agg_executor.submit(_poison_worker, cid)
                for cid in pre_train_weights
            ]
            for future in as_completed(poison_futures):
                cid, poisoned = future.result()
                shared_weights[cid] = poisoned

        # Step 3 & 4: Decentralized FedAvg aggregation and weight update in parallel
        sample_counts_map = {
            cid: len(self.clients[cid].train_loader.dataset)
            for cid in range(self.num_clients)
        }

        def _aggregate_worker(cid: int, client: Client):
            neighbors = round_topology[cid]
            neighbor_weights = [shared_weights[nid] for nid in neighbors]
            counts = [sample_counts_map[cid]] + [sample_counts_map[nid] for nid in neighbors]
            new_weights = decentralized_fedavg(
                local_weights=current_weights[cid],
                neighbor_weights_list=neighbor_weights,
                sample_counts=counts
            )
            client.set_weights(new_weights)
            return cid

        futures = [
            self._agg_executor.submit(_aggregate_worker, cid, self.clients[cid])
            for cid in range(self.num_clients)
        ]
        for future in as_completed(futures):
            future.result()

        return round_topology

    def parallel_evaluate(
        self,
        dataset_type: str = "val"
    ) -> Dict[int, Tuple[float, float]]:
        """
        Evaluates all clients on their local dataset ('val' or 'test') in parallel.
        Returns:
            Dict[client_id, (loss, accuracy)]
        """
        results: Dict[int, Tuple[float, float]] = {}

        def _eval_worker(cid: int, client: Client):
            loss, acc = client.evaluate(dataset_type=dataset_type)
            return cid, (loss, acc)

        futures = [
            self._executor.submit(_eval_worker, cid, self.clients[cid])
            for cid in range(self.num_clients)
        ]
        for future in as_completed(futures):
            cid, res = future.result()
            results[cid] = res

        return results

    def run_round(
        self,
        round_num: int,
        local_epochs: int = 1
    ) -> Dict[str, any]:
        """
        Orchestrates one complete decentralized parallel iteration:
        1. Parallel local training
        2. Dynamic topology & parallel peer FedAvg aggregation
        3. Parallel local validation evaluation
        """
        t0 = time.time()

        # Snapshot pre-training weights for sign-flipping attackers
        pre_train_weights: Optional[Dict[int, Dict[str, torch.Tensor]]] = None
        if self.attack == "sign_flipping" and self.malicious_clients:
            pre_train_weights = {
                cid: self.clients[cid].get_weights()
                for cid in self.malicious_clients
            }

        # 1. Parallel Local Training
        train_results = self.parallel_train(epochs=local_epochs)

        # 2. Dynamic Peer Exchange & Aggregation
        round_topology = self.parallel_exchange_and_aggregate(
            round_num=round_num,
            pre_train_weights=pre_train_weights,
        )

        # 3. Parallel Validation Evaluation
        val_results = self.parallel_evaluate(dataset_type="val")

        elapsed = time.time() - t0

        avg_train_loss = sum(r[0] for r in train_results.values()) / self.num_clients
        avg_train_acc = sum(r[1] for r in train_results.values()) / self.num_clients
        avg_val_loss = sum(r[0] for r in val_results.values()) / self.num_clients
        avg_val_acc = sum(r[1] for r in val_results.values()) / self.num_clients

        return {
            "round": round_num,
            "train_results": train_results,
            "val_results": val_results,
            "avg_train_loss": avg_train_loss,
            "avg_train_acc": avg_train_acc,
            "avg_val_loss": avg_val_loss,
            "avg_val_acc": avg_val_acc,
            "topology": round_topology,
            "round_duration": elapsed
        }
