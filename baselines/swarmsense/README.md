---
title: "SwarmSense-DNN: A Trustworthy and Decentralized Neural Framework for Proactive Anomaly Defense in Consumer IoT"
url: https://arxiv.org/abs/2606.11803
labels: [anomaly detection, intrusion detection, IoT, Byzantine robustness, hierarchical aggregation, cross-device]
dataset: [NSL-KDD, UNSW-NB15]
---

# SwarmSense-DNN: Trust-Weighted Hierarchical Federated Anomaly Detection

> [!NOTE]
> If you use this baseline in your work, please remember to cite the original authors of the paper as well as the Flower paper.

**Paper:** [arxiv.org/abs/2606.11803](https://arxiv.org/abs/2606.11803) (published in *IEEE Transactions on Consumer Electronics*, [doi:10.1109/TCE.2025.3634160](https://doi.org/10.1109/TCE.2025.3634160))

**Authors:** Jing Yang, Vijay Govindarajan, Saad Arif, Xu Xu, Mohamed Kallel, Zaffar Ahmed Shaikh, Zhe Liu, C. Z. Yuan, Lip Yee Por

**Abstract:** The rapid growth of consumer IoT devices has introduced unprecedented challenges in trustworthy anomaly detection against AI-enabled cyber threats, requiring real-time, privacy-preserving, and scalable defense mechanisms. Traditional centralized strategies face critical limitations, including communication bottlenecks, single points of failure, and privacy vulnerabilities when processing distributed consumer data. We propose SwarmSense-DNN, a novel decentralized neural framework employing swarm intelligence for secure, cooperative anomaly detection across distributed IoT environments. The framework integrates autonomous agents with deep neural networks to form a self-organizing defense system that detects evolving anomalies without centralized coordination. It utilizes hierarchical federated learning with graph neural networks and attention mechanisms to capture local and global anomaly behaviors while ensuring data privacy. Extensive experiments demonstrate SwarmSense-DNN's superior performance: it achieves 95.44% average detection accuracy across five benchmark datasets while reducing communication overhead by 67%. The framework maintains robust resilience against adversarial threats through differential privacy safeguards and demonstrates strong fault tolerance under node failures and AI-enabled attacks.


## About this baseline

**What's implemented:** The SwarmSense aggregation strategy (`SwarmSense` in `strategy.py`), the node model (residual Conv1D + BatchNorm blocks, Eq. 5, and 8-head self-attention, Eqs. 7-9), and a Byzantine model-poisoning attack. The baseline compares SwarmSense with FedAvg using the same model on NSL-KDD and UNSW-NB15, with and without 20% Byzantine nodes. This is a reimplementation from the paper by one of its authors; details the paper does not specify are listed under [Differences from the paper](#differences-from-the-paper).

**Datasets:** NSL-KDD (`KDDTrain+`, 125,973 records) and UNSW-NB15 (training set, 175,341 records). Both are small CSV files (about 19 MB and 32 MB). The data is read from local CSV files and partitioned across nodes with [Flower Datasets](https://flower.ai/docs/datasets/index.html).

**Hardware Setup:** CPU only. The results below were produced on a machine with 2 CPU cores and no GPU; one 15-round run with 100 nodes takes about 3 to 6 minutes. Any machine with 2 or more cores can run it.

**Contributors:** Vijay Govindarajan


## Experimental Setup

**Task:** Binary network intrusion detection (normal traffic vs. attack) in consumer IoT networks.

**Model:** `SwarmSenseNode` in `model.py`, the per-node detector described in Section III of the paper:

| Layer | Details |
| :--- | :--- |
| Stem | Conv1d(1, 32, kernel 5, stride 4) over the encoded feature vector |
| Residual blocks (Eq. 5) | 2 x [Conv1d(32, 32, kernel 3) + BatchNorm1d], ReLU, skip connection |
| Self-attention (Eqs. 7-9) | 8-head multi-head attention over the sequence, with residual |
| Head | Mean pooling, Linear(32, 32), ReLU, Linear(32, 1) |

**Aggregation:** Nodes are grouped into clusters of 10. Inside each cluster, each node's update is scored by its cosine agreement with the cluster's coordinate-wise median update, scaled by the node's pheromone and passed through a softmax to give its weight. Each node's pheromone decays at rate rho and is reinforced by positive agreement, so nodes that keep sending inconsistent updates lose influence. The global model is the mean of the cluster models.

**Dataset:**

| Dataset | Records | Features after encoding | Split | Partitioning | Nodes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NSL-KDD | 125,973 | 122 | 70/15/15 train/val/test | IID over the training split | 100 |
| UNSW-NB15 | 175,341 | 194 | 70/15/15 train/val/test | IID over the training split | 100 |

Categorical columns are one-hot encoded; numeric columns are transformed with log1p and standardized with training-split statistics. The validation split is used for per-round evaluation and the test split after the last round, both on the server.

**Training Hyperparameters:**

| Hyperparameter | Default | Source |
| :--- | :---: | :--- |
| Nodes / cluster size | 100 / 10 | Paper |
| Rounds | 15 | This baseline (CPU budget) |
| Local epochs | 1 | This baseline (paper: 50) |
| Optimizer | AdamW, lr 1e-3, weight decay 0.01 | Paper |
| Batch size | 32 | Paper |
| Pheromone decay (rho) | 0.1 | Paper |
| Softmax temperature / reinforcement | 5.0 / 1.0 | This baseline |
| Byzantine nodes | 20%, each sending its update sign-flipped and scaled by 3 | This baseline |


## Environment Setup

```bash
# Create the virtual environment
pyenv virtualenv 3.12.12 swarmsense

# Activate it
pyenv activate swarmsense

# Install the baseline
pip install -e .
```

Download the datasets into a `data/` directory next to `pyproject.toml`:

- NSL-KDD: `KDDTrain+.txt` from the [University of New Brunswick](https://www.unb.ca/cic/datasets/nsl.html).
- UNSW-NB15: `UNSW_NB15_training-set.csv` from [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

```bash
data/
├── KDDTrain+.txt
└── UNSW_NB15_training-set.csv
```


## Running the Experiments

The default configuration runs SwarmSense on NSL-KDD with 20% Byzantine nodes. FedAvg runs with the same model.

`flwr run` may start the apps outside the project directory, so pass the dataset file as an absolute path. From the directory with `pyproject.toml`:

```bash
NSL="dataset.path='$PWD/data/KDDTrain+.txt'"
UNSW="dataset.name='unsw' dataset.path='$PWD/data/UNSW_NB15_training-set.csv'"

# NSL-KDD, no attackers
flwr run . --run-config "strategy='fedavg' byzantine-fraction=0.0 $NSL"
flwr run . --run-config "byzantine-fraction=0.0 $NSL"

# NSL-KDD, 20% Byzantine nodes (repeat with dataset.seed=1 and dataset.seed=2)
flwr run . --run-config "strategy='fedavg' $NSL"
flwr run . --run-config "$NSL"

# UNSW-NB15, 20% Byzantine nodes
flwr run . --run-config "strategy='fedavg' $UNSW"
flwr run . --run-config "$UNSW"
```

Each run writes the per-round validation metrics and the final test metrics to `results/<strategy>_<dataset>_byz<fraction>_s<seed>.json`. Runs are seeded from `dataset.seed`, so the same configuration gives the same results.

### Expected results

Test-set accuracy after 15 rounds with 100 nodes:

| Dataset | Byzantine nodes | FedAvg | SwarmSense | Seeds |
| :--- | :---: | :---: | :---: | :---: |
| NSL-KDD | 0% | 98.5% | 98.7% | 1 |
| NSL-KDD | 20% | 89.0% (91.6 / 85.4 / 90.0) | **98.3%** (98.7 / 98.3 / 98.0) | 3 |
| UNSW-NB15 | 20% | 90.8% | **93.2%** | 1 |

- With no attackers, SwarmSense matches FedAvg.
- With 20% Byzantine nodes, SwarmSense keeps its accuracy while FedAvg drops, and FedAvg recovers far more slowly: on NSL-KDD (seed 0), validation accuracy after round 10 is 71.4% for FedAvg and 98.1% for SwarmSense.
- The paper reports 91.4% for SwarmSense under a 20% Byzantine attack.


## Differences from the paper

- 1 local epoch per round and 15 rounds (the paper uses 50 local epochs), to keep CPU run time short.
- The paper does not give its exact graph construction. Agreement with the cluster's coordinate-wise median update, scaled by pheromone and passed through a softmax, stands in for the graph attention weights. The median is used because the cluster mean can be pulled toward the attackers: with the mean as the reference, test accuracy on NSL-KDD with 20% Byzantine nodes (seed 0) fell to 53.7%.
- Differential privacy (Section III-D of the paper) is not included. This baseline covers the trust-weighted hierarchical aggregation and its robustness to Byzantine nodes.
- The paper's FedAvg comparison used FedAvg-AD, a different model. Here FedAvg uses the same model as SwarmSense, which is a stricter comparison.
- The paper reports results on five datasets. This baseline covers the two public ones that need no preprocessing beyond the provided CSVs; the paper's "Industrial IoT" dataset is not named and is not included.
- The task is binary (normal vs. attack); the paper does not state whether its classification was binary or multi-class.
