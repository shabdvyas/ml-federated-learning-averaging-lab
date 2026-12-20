# Ml Federated Learning Averaging Lab

![Python](https://img.shields.io/badge/Python-3.x-blue)

Federated averaging (FedAvg) from scratch: non-IID client shards, local SGD, server weight averaging, compared with a centralised baseline.

## Features

- Label-skew non-IID client shards (each client mostly one class)
- Local SGD training on private client data only
- Sample-weighted FedAvg aggregation of client weights each round
- Global test accuracy and loss printed per communication round
- Centralised pooled-data baseline for direct comparison

## How to run

```bash
python3 ml_federated_learning_averaging_lab.py
```

## Author

Shabd Vyas — AI Engineer
Website: https://shabdvyas.in
LinkedIn: https://www.linkedin.com/in/shabdvyas
