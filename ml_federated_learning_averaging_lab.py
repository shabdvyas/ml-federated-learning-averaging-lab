"""
Federated Averaging (FedAvg) Lab.

Implements the FedAvg algorithm (McMahan et al., 2017) from scratch
with the standard library only. Five simulated clients each hold a
private, non-IID shard of a 3-class dataset (label skew: each client
mostly sees one class). Clients train a shared logistic-regression
model locally with SGD and the server averages their weights each
round -- raw data never leaves a client. Global accuracy per round is
compared with a centralised baseline trained on all pooled data.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Vector = list[float]
Matrix = list[list[float]]
Dataset = list[tuple[Vector, int]]


def make_example(label: int, rng: random.Random) -> tuple[Vector, int]:
    """One 4-D point from the Gaussian blob of the given class."""
    centres = [(1.5, 0.0, 0.0, 0.0), (0.0, 1.5, 0.0, 0.0),
               (0.0, 0.0, 1.5, 0.0)]
    x = [centres[label][d] + 0.5 * rng.gauss(0, 1) for d in range(4)]
    return x, label


def make_iid_dataset(n: int, rng: random.Random) -> Dataset:
    data = [make_example(i % 3, rng) for i in range(n)]
    rng.shuffle(data)
    return data


def make_non_iid_shards(num_clients: int, per_client: int,
                        rng: random.Random, skew: float = 0.8) -> list[Dataset]:
    """Label-skew shards: each client draws `skew` of its examples
    from one dominant class and the rest uniformly from the others.
    This is the hard case for FedAvg (client drift)."""
    shards: list[Dataset] = []
    for client in range(num_clients):
        dominant = client % 3
        shard: Dataset = []
        for _ in range(per_client):
            if rng.random() < skew:
                label = dominant
            else:
                label = rng.choice([c for c in range(3) if c != dominant])
            shard.append(make_example(label, rng))
        rng.shuffle(shard)
        shards.append(shard)
    return shards


def softmax(logits: Vector) -> Vector:
    peak = max(logits)
    exps = [math.exp(z - peak) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


class SoftmaxRegression:
    """Multinomial logistic regression: weights (classes x features)."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        self.weights: Matrix = [[0.0] * input_dim
                                for _ in range(num_classes)]
        self.bias: Vector = [0.0] * num_classes

    def logits(self, x: Vector) -> Vector:
        return [sum(self.weights[c][i] * x[i] for i in range(len(x)))
                + self.bias[c] for c in range(len(self.bias))]

    def predict(self, x: Vector) -> int:
        scores = self.logits(x)
        return max(range(len(scores)), key=lambda i: scores[i])

    def accuracy(self, data: Dataset) -> float:
        return sum(1 for x, y in data if self.predict(x) == y) / len(data)

    def loss(self, data: Dataset) -> float:
        total = 0.0
        for x, y in data:
            probs = softmax(self.logits(x))
            total += -math.log(max(probs[y], 1e-12))
        return total / len(data)

    def sgd_epochs(self, data: Dataset, rng: random.Random,
                   epochs: int, lr: float) -> None:
        """Local training: plain mini-batch-free SGD on private data."""
        for _ in range(epochs):
            order = list(range(len(data)))
            rng.shuffle(order)
            for idx in order:
                x, y = data[idx]
                probs = softmax(self.logits(x))
                for c in range(len(self.bias)):
                    grad = probs[c] - (1.0 if c == y else 0.0)
                    for i in range(len(x)):
                        self.weights[c][i] -= lr * grad * x[i]
                    self.bias[c] -= lr * grad

    def clone(self) -> "SoftmaxRegression":
        copy_model = SoftmaxRegression(len(self.weights[0]), len(self.bias))
        copy_model.weights = [row[:] for row in self.weights]
        copy_model.bias = self.bias[:]
        return copy_model

    def load(self, weights: Matrix, bias: Vector) -> None:
        self.weights = [row[:] for row in weights]
        self.bias = bias[:]


def federated_average(models: list[SoftmaxRegression],
                      sample_counts: list[int]) -> tuple[Matrix, Vector]:
    """FedAvg aggregation: sample-weighted average of client weights,
    w = sum_k (n_k / n) * w_k."""
    total = sum(sample_counts)
    num_classes = len(models[0].bias)
    input_dim = len(models[0].weights[0])
    avg_w: Matrix = [[0.0] * input_dim for _ in range(num_classes)]
    avg_b: Vector = [0.0] * num_classes
    for model, n_k in zip(models, sample_counts):
        weight = n_k / total
        for c in range(num_classes):
            for i in range(input_dim):
                avg_w[c][i] += weight * model.weights[c][i]
            avg_b[c] += weight * model.bias[c]
    return avg_w, avg_b


@dataclass
class FedConfig:
    rounds: int = 12
    local_epochs: int = 3
    lr: float = 0.1
    clients_per_round: int = 5  # fraction C = 1.0 here (all clients)


def run_federated(shards: list[Dataset], test: Dataset,
                  rng: random.Random, config: FedConfig) -> list[float]:
    """Run FedAvg; print and return global test accuracy per round."""
    global_model = SoftmaxRegression(input_dim=4, num_classes=3)
    history: list[float] = []
    print(f"{'round':>6} {'global test acc':>16} {'global test loss':>17} "
          f"{'mean client acc':>16}")
    for round_no in range(1, config.rounds + 1):
        chosen = rng.sample(range(len(shards)),
                            min(config.clients_per_round, len(shards)))
        local_models: list[SoftmaxRegression] = []
        counts: list[int] = []
        client_accs: list[float] = []
        for client in chosen:
            local = global_model.clone()  # broadcast global weights
            local.sgd_epochs(shards[client], rng,
                             epochs=config.local_epochs, lr=config.lr)
            local_models.append(local)
            counts.append(len(shards[client]))
            client_accs.append(local.accuracy(shards[client]))
        avg_w, avg_b = federated_average(local_models, counts)
        global_model.load(avg_w, avg_b)
        acc = global_model.accuracy(test)
        history.append(acc)
        print(f"{round_no:>6} {acc:>16.3f} {global_model.loss(test):>17.4f} "
              f"{sum(client_accs) / len(client_accs):>16.3f}")
    return history


def class_distribution(shard: Dataset) -> str:
    counts = [sum(1 for _, y in shard if y == c) for c in range(3)]
    return "/".join(str(c) for c in counts)


def main() -> None:
    rng = random.Random(42)
    num_clients, per_client = 5, 120
    shards = make_non_iid_shards(num_clients, per_client, rng, skew=0.8)
    test = make_iid_dataset(300, rng)
    pooled: Dataset = [example for shard in shards for example in shard]

    print("=== Federated Averaging (FedAvg) Lab ===")
    print(f"Clients: {num_clients}, examples each: {per_client}, "
          f"test set: {len(test)} (IID)")
    print("Non-IID label skew per client (class 0/1/2 counts):")
    for i, shard in enumerate(shards):
        print(f"  client {i}: {class_distribution(shard)}")
    print()

    print("Centralised baseline (all data pooled, privacy ignored):")
    central = SoftmaxRegression(input_dim=4, num_classes=3)
    for epoch_block in range(4):
        central.sgd_epochs(pooled, rng, epochs=3, lr=0.1)
        print(f"  after {3 * (epoch_block + 1):>2} epochs: "
              f"test accuracy {central.accuracy(test):.3f}")
    print()

    print("FedAvg (data stays on clients, only weights are averaged):")
    config = FedConfig(rounds=12, local_epochs=3, lr=0.1)
    history = run_federated(shards, test, rng, config)
    print()
    print(f"FedAvg final test accuracy:      {history[-1]:.3f}")
    print(f"Centralised final test accuracy: {central.accuracy(test):.3f}")
    print()
    print("Takeaway: even with strongly non-IID client data, averaging")
    print("locally trained weights each round recovers most of the")
    print("centralised accuracy without pooling anyone's raw data.")


if __name__ == "__main__":
    main()
