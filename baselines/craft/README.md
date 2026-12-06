---
title: "CRAFT: Conflict-Resolved Aggregation for Federated Training"
url: https://arxiv.org/abs/2605.21317
labels: [conflict resolution, data heterogeneity, client fairness, layer-wise aggregation]
dataset: [CIFAR-10, FEMNIST]
---
# CRAFT: Conflict-Resolved Aggregation for Federated Training

> [!NOTE]
> If you use this baseline, please cite the [original CRAFT paper](https://arxiv.org/abs/2605.21317) and the [Flower paper](https://arxiv.org/abs/2007.14390).

**Paper:** [CRAFT: Conflict-Resolved Aggregation for Federated Training](https://arxiv.org/abs/2605.21317)

**Authors:** [Ziqi Wang](https://iziqi.github.io/), [Qiang Liu](https://qiauil.github.io/), and [Nils Thuerey](https://ge.in.tum.de/about/n-thuerey/)

**Abstract:** The aggregation of conflicting client updates remains a fundamental bottleneck in federated learning (FL) under heterogeneous data distributions. Naive averaging can produce a global update that improves the global objective while conflicting with specific clients, causing degradation for those clients. In this work, we propose CRAFT (Conflict-Resolved Aggregation for Federated Training), a new aggregation framework that treats the global update as a geometric correction problem. We formulate aggregation as finding the update closest to a reference direction while satisfying conflict-free alignment constraints. We derive a closed-form expression for the constrained optimization problem, avoiding the computational overhead of iterative solvers. Furthermore, we use a layer-wise adaptation to address conflicts at varying feature granularities. We provide a theoretical analysis showing that CRAFT promotes a common-descent structure and mitigates conflicts through its projection geometry. Extensive experiments on heterogeneous benchmarks demonstrate that CRAFT improves the accuracy of the global model while reducing performance disparity across clients compared with state-of-the-art baselines. The source code for CRAFT is available at [https://github.com/tum-pbs/CRAFT](https://github.com/tum-pbs/CRAFT).

## About this baseline

**What's implemented:** The CRAFT runs from [Table 1](https://arxiv.org/html/2605.21317#S5.T1) for CIFAR-10 with ResNet-20 and FEMNIST with an MLP. CRAFT uses the run seed to sample logical client partitions and Flower delivers messages to their nodes. The model, partition protocol, and aggregation are adapted from the [authors&#39; implementation](https://github.com/tum-pbs/CRAFT/tree/ae0bccb1e3be77b0cdedf6c71a7aba9b6080b87e).

**Datasets:** CIFAR-10 and FEMNIST. [Flower Datasets](https://flower.ai/docs/datasets/) loads pinned Hugging Face revisions and applies the partitioners.

**Hardware setup:** Both 500-round Flower runs used an Apple M5 MacBook Air (10 CPU cores, 16 GB unified memory) with no GPUs allocated to simulated clients.

**Contributor:** [Ziqi Wang](https://iziqi.github.io/)

## Experimental Setup

**Task:** Federated image classification with one shared model. Evaluation weights all clients equally. The best-10% and worst-10% metrics are the mean accuracies of the top and bottom 10% of clients, respectively.

**Models and dataset partitioning:** Both experiments use 1,000 clients, each with an 80/20 split between local training and evaluation. CIFAR-10 uses ResNet-20 with one-group GroupNorm. Dirichlet partitioning (`α = 0.1`) creates non-IID client datasets with at least 20 images per client. ResNet-56, ResNet-110, and a two-convolution CNN are also available for CIFAR-10. For FEMNIST, the dataset's existing `writer_id` defines the client groups. Each selected writer has at most 500 samples and represents one client. The FEMNIST model is an MLP with two 200-unit ReLU hidden layers. See [Appendix C](https://arxiv.org/html/2605.21317#A3) of the paper for more details.

**Training hyperparameters:** The paper reports the best results from a grid search over client and server learning rates. The Flower profiles use the best-performing learning rates for the corresponding Table 1 experiments.

| Hyperparameter               | CIFAR-10 / ResNet-20 | FEMNIST / MLP |
| ---------------------------- | -------------------: | ------------: |
| Clients                      |                1,000 |         1,000 |
| Active clients per round     |                  100 |            10 |
| Training rounds              |                  500 |           500 |
| Seed                         |                   77 |            77 |
| Local epochs                 |                    1 |             1 |
| Local batch size             |                   20 |            50 |
| Client learning rate         |                0.005 |          0.01 |
| Server learning rate         |                  0.1 |           0.1 |
| Client learning rate decay   |                0.999 |         0.999 |
| Evaluation interval (rounds) |                   25 |            25 |

## Environment Setup

From the Flower repository root, enter `baselines/craft` and install the app with Python 3.12. The example uses [pyenv](https://github.com/pyenv/pyenv) and [pyenv-virtualenv](https://github.com/pyenv/pyenv-virtualenv).

```bash
cd baselines/craft
pyenv install -s 3.12.12
pyenv virtualenv 3.12.12 craft-baseline
pyenv activate craft-baseline
pip install -e .
```

### Dataset downloads

Flower Datasets loads the pinned revisions directly from Hugging Face. The first download requires network access. Hugging Face Datasets manages its standard download cache.

## Running the Experiments

### Quick start

After installing the app, run this command from `baselines/craft`:

```bash
flwr run .
```

The default configuration runs one FEMNIST/MLP round on CPU with two active clients. It uses the configured local federation size, which defaults to two SuperNodes in Flower 1.45.0. Add `--stream` to display the training and evaluation logs in the terminal.

### Paper configurations

Run the commands from `baselines/craft`. The tables compare Flower's round-500 metrics with the results reported in Table 1 of the CRAFT paper.

#### CIFAR-10 / ResNet-20

```bash
flwr run . --stream \
  --federation-config \
    "num-supernodes=1000 \
     client-resources-num-cpus=1 \
     client-resources-num-gpus=0" \
  --run-config conf/cifar10_paper.toml
```

| Source |  Mean | Best 10% | Worst 10% |   Std |
| ------ | ----: | -------: | --------: | ----: |
| Paper  | 0.806 |    1.000 |     0.479 | 0.159 |
| Flower | 0.816 |    1.000 |     0.511 | 0.148 |

Training and evaluation took 3,506.26 seconds, averaging 7.01 seconds per round across 500 rounds. The full Flower log is available in [results/cifar10.txt](results/cifar10.txt).

#### FEMNIST / MLP

```bash
flwr run . --stream \
  --federation-config \
    "num-supernodes=1000 \
     client-resources-num-cpus=1 \
     client-resources-num-gpus=0" \
  --run-config conf/femnist_paper.toml
```

| Source |  Mean | Best 10% | Worst 10% |   Std |
| ------ | ----: | -------: | --------: | ----: |
| Paper  | 0.706 |    0.878 |     0.474 | 0.115 |
| Flower | 0.701 |    0.878 |     0.452 | 0.122 |

Training and evaluation took 611.23 seconds, averaging 1.22 seconds per round across 500 rounds. The full Flower log is available in [results/femnist.txt](results/femnist.txt).
