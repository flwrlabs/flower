---
tags: [finetuning, robotics, vision]
dataset: [LIBERO]
framework: [torch, lerobot, Isaac-GR00T]
---

# Federated Fine-Tuning of Vision-Language-Action Models with Flower

A vision-language-action (VLA) policy is usually released as a checkpoint, and the demonstrations each site collects afterwards go unused. In federated fine-tuning, each site trains a shared policy on its own demonstrations and exchanges only model updates, so the policy keeps improving while the data stays local.

This example is the [Flower](https://flower.ai/) implementation of the decent-vla testbed from the paper [An Empirical Study and Open Testbed for Federated Fine-Tuning of Vision-Language-Action Models](https://arxiv.org/abs/2609.22973), for its LIBERO simulation setting. It fine-tunes [SmolVLA](https://huggingface.co/lerobot/smolvla_base) and [π0.5](https://huggingface.co/lerobot/pi05_base) through [LeRobot](https://github.com/huggingface/lerobot) and [GR00T N1.7](https://huggingface.co/nvidia/GR00T-N1.7-3B) through [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), with full fine-tuning or LoRA, using FedAvg, FedProx or FedAdam. The paper's LIBERO-PRO evaluation and real-robot experiments are not included.

![Two panels with robot arms at a home, an office and a lab. Left, Release & Forget: one pretrained VLA goes out to all three sites and their experience is discarded. Right, decent-vla: all three sites exchange updates with a shared policy, giving shared improvement with privacy.](_static/figure_1.png)

*Figure 1 from the [paper](https://arxiv.org/abs/2609.22973): a released checkpoint (left) versus federated fine-tuning (right).*

## How it uses Flower

- The `ServerApp` runs Flower's `FedAvg`, `FedProx` or `FedAdam` strategy through thin subclasses in `flowertune_vla/strategy.py`. Flower owns the round loop, node sampling, the FedProx coefficient and the FedAdam server optimizer. The subclasses only change how arrays cross the wire: the server keeps an fp32 model, broadcasts it in fp16, and adds the weighted mean of the clients' fp16 deltas, decoded one reply at a time. This halves the payload of a 3.6B-parameter policy and keeps the server's memory near one model.
- The `ClientApp` loads the policy, trains it for a fixed number of local steps on its own LIBERO tasks and replies with the change to the federated parameters. With FedProx it adds the proximal term using the `proximal-mu` that Flower's strategy sends each round.
- The strategy calls a server-side function after every round, which writes the training curve and the global checkpoint.
- A recipe composes the configuration of each policy, tuning mode and algorithm from the Flower run config, so one `flwr run` flag selects an experiment.

## Set up the project

### Clone the project

```shell
git clone --depth=1 https://github.com/flwrlabs/flower.git _tmp \
		&& mv _tmp/examples/flowertune-vla . \
		&& rm -rf _tmp && cd flowertune-vla
```

This will create a new directory called `flowertune-vla` with the following structure:

```shell
flowertune-vla
├── flowertune_vla
│   ├── client_app.py   # Defines your ClientApp
│   ├── server_app.py   # Defines your ServerApp
│   ├── strategy.py     # Flower strategies with fp16 exchange
│   ├── recipes.py      # Run configuration of each policy, tuning mode and algorithm
│   ├── config.py       # Run configuration schema and validation
│   ├── libero.py       # LIBERO checkpoint evaluation
│   ├── adapters/       # Policy-specific code: LeRobot, GR00T and a CPU mock
│   └── support/        # Partitioning, training, checkpoints and evaluation support
├── scripts/            # GR00T environments, GR00T data and LIBERO evaluation
├── tests/              # CPU unit tests
├── evaluate.py         # Evaluate a global checkpoint
├── pyproject.toml      # Project metadata like dependencies and configs
└── README.md
```

### Install dependencies and project

SmolVLA and π0.5 need Python 3.12. Install the dependencies defined in `pyproject.toml` as well as the `flowertune_vla` package:

```bash
pip install -e .
```

The LeRobot revision is pinned in `pyproject.toml`. Training data comes from [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero). For π0.5, accept the terms of the gated [PaliGemma tokenizer](https://huggingface.co/google/paligemma-3b-pt-224) and run `hf auth login`. Download the policy weights and the dataset on every site before a run.

GR00T N1.7 uses its own environments, described under [GR00T N1.7](#gr00t-n17).

## Run the project

You can run your Flower project in both _simulation_ and _deployment_ mode without making changes to the code. If you are starting with Flower, we recommend you using the _simulation_ mode as it requires fewer components to be launched manually. By default, `flwr run` will make use of the Simulation Engine.

### Run with the Simulation Engine

The default run federates a small CPU model between two clients for two rounds. It checks the installation in seconds and needs no data:

```bash
flwr run . --stream
```

To fine-tune a real policy, give each `ClientApp` a GPU and select a recipe. `smoke=true` gives every recipe a short version with 2 clients, 2 rounds and 20 local steps:

```bash
# Each of the 2 simulated SuperNodes uses one GPU and 8 CPU cores
flwr federation simulation-config --num-supernodes 2 \
    --client-resources-num-cpus 8 --client-resources-num-gpus 1

flwr run . --stream --run-config "policy='smolvla' tuning='lora' smoke=true"
```

The full recipes use the paper's settings: 8 clients, each holding 5 of LIBERO's 40 tasks. Set the number of simulated SuperNodes to the number of clients; a run waits until that many are connected.

```bash
# 8 SuperNodes; with half a GPU each, two clients train on every GPU at a time
flwr federation simulation-config --num-supernodes 8 \
    --client-resources-num-cpus 8 --client-resources-num-gpus 0.5

flwr run . --stream --run-config "policy='pi05' tuning='lora'"
flwr run . --stream --run-config "policy='smolvla' tuning='fullft' algorithm='fedprox'"
flwr run . --stream --run-config "policy='pi05' tuning='fullft' algorithm='fedadam'"
```

| Policy            | Full run               | Batch size, full / LoRA |
| ----------------- | ---------------------- | ----------------------- |
| π0.5              | 100 rounds × 250 steps | 32 / 32                 |
| SmolVLA           | 160 rounds × 250 steps | 32 / 64                 |
| GR00T action head | 140 rounds × 250 steps | 16 / 32                 |

FedProx uses `mu=0.01`. FedAdam uses server learning rate `0.001`, betas `(0.9, 0.999)` and `tau=0.001`. The GPU share per `ClientApp` sets how many clients train at once; with fewer GPU shares than clients, the others wait their turn in the same round. Each GPU must fit the policy, optimizer state and buffers of every client it runs at the same time, and the host needs memory for the server's copy of the federated parameters and every client's update.

These keys of the run config select and resize an experiment (see `pyproject.toml`):

| Key                    | Meaning                                                         |
| ---------------------- | --------------------------------------------------------------- |
| `policy`               | `mock`, `smolvla`, `pi05` or `groot`                            |
| `tuning`               | `fullft` or `lora`                                              |
| `algorithm`            | `fedavg`, `fedprox` or `fedadam`                                |
| `smoke`                | 2 clients, 2 rounds and 20 local steps                          |
| `num-clients`          | Number of clients; must equal the number of SuperNodes          |
| `num-server-rounds`    | Number of rounds                                                |
| `local-steps`          | Local training steps per round                                  |
| `batch-size`           | Batch size of each client                                       |
| `num-workers`          | Data-loading workers of each client                             |
| `output-dir`           | Folder for the run's files; default `outputs/<run name>`        |
| `config-path`          | Run YAML to use instead of a recipe                             |
| `persist-client-state` | Keep each client's optimizer and scheduler state between rounds |
| `resume`               | Continue from the newest global checkpoint in the output folder |

A run writes `run.yaml` to its output folder. To change a setting that the run config does not expose, edit a copy of that file and pass it as `config-path`.

> [!NOTE]
> `flwr run` installs the app's dependencies into a fresh environment for each run. To train with the packages of your own environment instead, for example a PyTorch build for a specific CUDA version, set `FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1` before the local SuperLink starts.

### Paths and outputs

Relative data and output paths are resolved against the folder in `FLOWERTUNE_VLA_WORKDIR`, or against the working directory of the Flower process when it is unset. The local SuperLink keeps running in the background after the first `flwr run`, so it keeps the working directory and environment variables of the shell that started it. The `ServerApp` logs the absolute output folder at the start of each run.

A completed run leaves these files in its output folder:

```shell
outputs/<run name>/
├── run.yaml                  # The run configuration, as used by evaluate.py
├── config.json
├── partition_manifest.json   # Tasks and episodes of each client
├── run_identity.json         # Settings a resume or an evaluation checks against
├── scope_manifest.json       # Federated parameters and payload sizes
├── training_curve.json       # Loss of each client in each round
├── checkpoints/              # server_round_NNNN.pt and server_round_final.pt
└── client_states/<run id>/   # Optimizer and scheduler state of each client
```

With `resume=true`, running the same experiment again continues from the newest checkpoint in `checkpoints/`. The checkpoint records the settings that define the run (seed, policy, data and federation settings, whether client state is saved, the partition of the episodes, and the contents of the held-out task list and LeRobot training YAML it names, but not the number of rounds), and a run with other settings stops and names the ones that differ. A run that asks for fewer rounds than the checkpoint has completed stops too. A run that stops this way leaves the folder's `run.yaml` and other files as they were. The check does not cover a dataset's normalization statistics: after regenerating them in place, start the run again with `resume=false` or another `output-dir`, and evaluate into a new folder, since cached suite results do not record them either. Use another `output-dir` to start again and keep the earlier run. `resume=false` starts again in the same folder: it deletes the earlier run's server checkpoints, and each client deletes its earlier client states when it first saves one. Each run keeps its client states in a folder of its own, so a client never restores an earlier run's state.

### Client state between rounds

In the paper, each client keeps its optimizer, learning-rate scheduler and data iterator for the whole run. A Flower `ClientApp` is stateless: Flower may run a client in a new process each round, always in deployment mode and whenever the simulation hands a client to another worker. With `persist-client-state=true`, the default, each client saves its trainable weights, optimizer state and scheduler state after every round and restores them in the next one. It keeps the two newest files and its newest file at or before the round the server last checkpointed, which a resumed run restores; the server reports that round to the clients each round. Personalized evaluation therefore works on the newest server checkpoint, unless `fl.client_state_keep` is set to null in a run YAML to keep every file. The data iterator and the random number generators start again with each new process.

A client state is about three times the size of the trainable parameters, so for full fine-tuning of a 3B-parameter policy it reaches tens of gigabytes per client. With `persist-client-state=false`, a client that starts in a new process uses a new optimizer, and its scheduler is moved to the current step of the run.

### Run with the Deployment Engine

Follow this [how-to guide](https://flower.ai/docs/framework/how-to-run-flower-with-deployment-engine.html) to run the same app in this example but with Flower's Deployment Engine. After that, you might be interested in setting up [secure TLS-enabled communications](https://flower.ai/docs/framework/how-to-enable-tls-connections.html) and [SuperNode authentication](https://flower.ai/docs/framework/how-to-authenticate-supernodes.html) in your federation.

Start each SuperNode with its client index, so that it trains on its own share of the tasks, and with the work folder of its site:

```bash
FLOWERTUNE_VLA_WORKDIR=/path/on/this/site flower-supernode \
    --superlink <superlink-address> \
    --node-config "partition-id=0 num-partitions=8"
```

Install the policy dependencies and download the weights and data on every site. Each site reconstructs its own share of the cached dataset, and the `ServerApp` records the partition in `partition_manifest.json`. The server sends each client the settings that define the run, without site-local paths, and a client whose run YAML, training YAML, dataset copy or held-out task list differs from the server's stops before training and names the settings that differ. A round fails if two SuperNodes reply with the same `partition-id`.

## GR00T N1.7

Isaac-GR00T requires Python 3.10 and pins its own PyTorch stack, so GR00T trains in a separate environment, `.venv-groot`, and is evaluated in a third one, `.venv-groot-eval`. Flower 1.30.0 is the newest release for Python 3.10, and the setup script installs it. The scripts need `git`, `uv`, a CUDA 12.8 driver, and `git-lfs` on aarch64. The evaluation environment is pinned for aarch64 machines: `scripts/groot_eval_requirements.txt` lists aarch64 wheels of flash-attn and torchcodec, and `scripts/setup_groot_eval.sh` stops on another architecture until those two lines name builds for it.

```bash
bash scripts/setup_groot.sh        # .venv-groot, with the pinned Isaac-GR00T revision
bash scripts/setup_groot_eval.sh   # .venv-groot-eval, with the LIBERO simulator
bash scripts/prep_groot_libero.sh  # LIBERO in GR00T's format, under data/groot-libero
hf download nvidia/GR00T-N1.7-3B
hf download nvidia/Cosmos-Reason2-2B
```

Accept the terms of the gated Cosmos backbone before downloading. Then run the GR00T recipes from `.venv-groot`:

```bash
source .venv-groot/bin/activate
# Flower 1.30 cannot start its simulation backend while gRPC's fork handlers are active
export GRPC_ENABLE_FORK_SUPPORT=0
flwr federation simulation-config --num-supernodes 2 \
    --client-resources-num-cpus 8 --client-resources-num-gpus 1
flwr run . --stream --run-config "policy='groot' tuning='lora' smoke=true"
```

Set `GRPC_ENABLE_FORK_SUPPORT=0` before the first `flwr run`, because the local SuperLink keeps the environment it starts with. Do not set `HF_HUB_OFFLINE` for GR00T: its processor queries the Hugging Face Hub when it loads.

Both GR00T recipes keep the vision-language backbone frozen: `fullft` trains the action head and `lora` trains LoRA adapters in it.

The GR00T recipes draw samples in a global shuffle, as in the paper. Isaac-GR00T stores a dataset in shards and builds a whole shard to return one sample, which makes this order slow to load. Two options in the `data.extra` block of a run YAML (see `config-path`) load faster: `lazy_episode_datapoints: true` keeps the sample order and caches raw episodes in each worker (bound it with `episode_cache_size`), and `shard_grouped_batches: true` draws each batch from one shard, which changes the order. Neither was run with this example.

## Explicit repository assignment

For LeRobot datasets already organized by site, use `explicit_repos` in a run YAML instead of splitting one dataset into tasks or episodes:

```yaml
backend:
  name: lerobot
  # Keep the generated model, optimizer and train_config_path settings.
data:
  partitioning: explicit_repos
  num_clients: 2
  client_repo_ids:
    - [org/client0-task-a, org/client0-task-b]  # c0 trains on both datasets
    - [org/client1-task-c]                      # c1 trains on this dataset
eval:
  personalized: false
  # Keep the generated LIBERO benchmark settings.
```

Use actual LeRobot dataset repository IDs in place of the example IDs, and pass the edited YAML as `config-path`. Entry `i` of `client_repo_ids` belongs to the client with `partition-id=i`. Each client trains on all eligible frames from its assigned repositories, concatenated locally, and aggregation weights use each client's frame count. This mode does not split episodes, apply a held-out task filter or detect overlap between repositories, so assign non-overlapping data yourself. A resumed run checks the repository IDs, not their contents: after changing a repository in place, start the run again with `resume=false` or another `output-dir`.

## Evaluate

SmolVLA and π0.5 checkpoints are exported to a LeRobot policy folder and evaluated with `lerobot-eval` on the LIBERO simulator, which needs the `libero` extra:

```bash
pip install -e ".[libero]"
export MUJOCO_GL=egl
bash scripts/eval_libero.sh outputs/pi05_libero_lora_flwr/run.yaml \
    outputs/pi05_libero_lora_flwr/checkpoints/server_round_0100.pt
```

GR00T checkpoints are evaluated from `.venv-groot-eval`, with Isaac-GR00T on `PYTHONPATH`:

```bash
source .venv-groot-eval/bin/activate
export PYTHONPATH=$PWD/third_party/Isaac-GR00T MUJOCO_GL=egl
python evaluate.py --config outputs/groot_libero_lora_flwr/run.yaml \
    --ckpt outputs/groot_libero_lora_flwr/checkpoints/server_round_0140.pt
```

Evaluation uses all four LIBERO suites and ten episodes per task. SmolVLA and π0.5 replan every ten steps (`N_ACTION_STEPS` in `scripts/eval_libero.sh`); GR00T executes its whole 16-step action chunk before it replans, unless `backend.extra.eval_replan_steps` in the run YAML sets a shorter interval. `SUITES` and `N_EPISODES` select smaller checks for `scripts/eval_libero.sh`. The policy's action noise is seeded per suite, task and episode from the evaluation seed. Results are written under the run's `eval/` folder.

The paper reports an overall success rate of 97.50% (π0.5), 75.25% (SmolVLA) and 91.00% (GR00T) for full fine-tuning with FedAvg, selecting the best checkpoint evaluated every 20 rounds. These numbers are from the paper; this example has not been run at full length (see [Validation performed](#validation-performed)).

## Tests

The unit tests cover the strategies' wire precision and aggregation, the recipes, the FedProx term, the normalization statistics GR00T clients and evaluation share, the checks against a training loader with no batches, the LeRobot dataset-identity check and the evaluation cache key. They run on CPU and load no policy or dataset:

```bash
pip install pytest
python -m pytest tests -q
```

## Validation performed

Short runs on the code in this folder, from `flwr run` to LIBERO evaluation. They check that each path runs end to end, not the success rate of the policies.

- **Environments:** two clients with one GPU each.
  - Workstation: two NVIDIA RTX PRO 6000 Blackwell GPUs (x86_64, driver 580.173.02). Python 3.12.12, Flower 1.45.0, Ray 2.56.0, torch 2.10.0+cu128, lerobot 0.5.2 (commit `8515d456`), transformers 5.5.4, peft 0.22.0, as installed by `flwr run`.
  - Isambard-AI: NVIDIA GH200 120GB nodes (aarch64, driver 580.196.07).
    - π0.5 full fine-tuning: Python 3.12.13, Flower 1.45.0, Ray 2.56.0, torch 2.7.1+cu128, lerobot 0.5.2 (commit `8515d456`), with `FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1`.
    - GR00T: Python 3.10.20, Flower 1.30.0, Ray 2.51.1, torch 2.7.1+cu128, Isaac-GR00T `65cc4a19` with PyAV decoding, transformers 4.57.3, peft 0.17.1.
- **Federated training, Simulation Engine:** `flwr run . --stream --run-config "policy='<policy>' tuning='<tuning>' algorithm='<algorithm>' smoke=true"`, with 2 clients, 2 rounds and 20 local steps (2 local steps for the CPU model). In every run both clients replied in both rounds, and the `ServerApp` wrote `server_round_0001.pt`, `server_round_0002.pt` and `server_round_final.pt`.

| Policy            | Tuning | Algorithm | Machine     | Wall time (s) | Mean client loss, round 1 | Mean client loss, round 2 |
| ----------------- | ------ | --------- | ----------- | ------------- | ------------------------- | ------------------------- |
| CPU model         | full   | FedAvg    | workstation | 29            | 1.1549                    | 1.1438                    |
| CPU model         | full   | FedProx   | workstation | 29            | 1.1549                    | 1.1438                    |
| CPU model         | full   | FedAdam   | workstation | 28            | 1.1549                    | 1.1511                    |
| SmolVLA           | full   | FedAvg    | workstation | 217           | 3.0374                    | 2.6782                    |
| SmolVLA           | LoRA   | FedAvg    | workstation | 150           | 3.0563                    | 2.8544                    |
| SmolVLA           | full   | FedProx   | workstation | 193           | 3.0374                    | 2.7008                    |
| SmolVLA           | full   | FedAdam   | workstation | 518           | 3.0376                    | 2.7656                    |
| π0.5              | LoRA   | FedAvg    | workstation | 681           | 0.8372                    | 0.7778                    |
| π0.5              | full   | FedAvg    | Isambard-AI | 723           | 0.8404                    | 0.8053                    |
| π0.5              | full   | FedProx   | Isambard-AI | 734           | 0.8404                    | 0.8055                    |
| π0.5              | full   | FedAdam   | Isambard-AI | 1218          | 0.8404                    | 0.8166                    |
| GR00T action head | LoRA   | FedAvg    | Isambard-AI | 1413          | 1.2636                    | 1.2603                    |
| GR00T action head | full   | FedAvg    | Isambard-AI | 1008          | 1.2588                    | 1.2429                    |

In round 1 every SmolVLA, π0.5 and GR00T loss equals that of the [NVIDIA FLARE implementation](https://github.com/NVIDIA/NVFlare/tree/main/research/decent-vla#validation-performed) of the same recipe to within 3e-4. Round 2 depends on whether Flower ran each client in the same worker process as in round 1 (see [Client state between rounds](#client-state-between-rounds)), and Flower's FedAdam is not PyTorch's Adam, so round 2 matches in some runs only (π0.5 full: 0.8053 with FedAvg and 0.8055 with FedProx in both implementations).

The host memory of the whole job peaked at 196 GB for π0.5 full fine-tuning with FedAvg, 235 GB with FedProx and 417 GB with FedAdam, whose server optimizer holds several copies of the model, and at 162 GB for GR00T LoRA and 226 GB for GR00T full.

- **Other checks:**

| Check                              | Command                                                                                                                                             | Result                                                                                                                                                    |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Deployment Engine, CPU model       | one `flower-superlink`, two `flower-supernode` with `partition-id=0` and `1`, then `flwr run` for 3 rounds                                          | completed; losses 1.1549, 1.1438 and 1.1360, equal to the simulation                                                                                      |
| Resume                             | the CPU model for 2 rounds, then the same run with `num-server-rounds=3` (FedAvg) and `4` (FedAdam)                                                 | continued at round 3 from the saved checkpoint, with FedAdam's optimizer state                                                                            |
| Start again in a used folder       | the CPU model for 3 rounds, then the same run with `resume=false` and `num-server-rounds=2`, then with `num-server-rounds=3` (Flower 1.45.0, macOS) | removed the 4 earlier checkpoints and repeated the losses 1.1549 and 1.1438 with client states of this run only; then resumed at round 3 with loss 1.1360 |
| CPU model in the GR00T environment | `flwr run . --stream` with Flower 1.30.0, on both machines                                                                                          | completed with the losses of the first row                                                                                                                |
| LIBERO evaluation, SmolVLA         | `SUITES=libero_spatial N_EPISODES=1 bash scripts/eval_libero.sh <run.yaml> <checkpoints/server_round_0002.pt>` on the LoRA smoke run                | ran end to end: 10 episodes, 0% success (187 s)                                                                                                           |
| LIBERO evaluation, GR00T           | `python evaluate.py --config <run.yaml> --ckpt <checkpoints/server_round_0002.pt>` on the LoRA smoke run                                            | ran end to end on `libero_spatial`: 10 episodes, 0% success (271 s)                                                                                       |
| Unit tests                         | `python -m pytest tests -q`                                                                                                                         | 106 passed on CPU with Flower 1.30.0 and with Flower 1.45.0                                                                                               |

- **Limitations:** the runs use 2 clients, 2 rounds and 20 local steps, in the Simulation Engine; only the CPU model ran with the Deployment Engine. The full recipes have not been run with this example; the success rates under [Evaluate](#evaluate) are from the paper. On Isambard-AI the GR00T runs used existing training and evaluation environments with the same Isaac-GR00T revision and PyAV patch, to which Flower and Ray were added, and LIBERO datasets prepared earlier; the three GR00T scripts were not run there. On the workstation `scripts/setup_groot.sh` completed, and `scripts/prep_groot_libero.sh` completed for the first suite before the Hugging Face Hub rate-limited the downloads; `scripts/setup_groot_eval.sh` was not run. All runs except π0.5 full FedProx predate one change, a garbage collection after each checkpoint write, which frees memory and does not change the arithmetic. The GPU runs also predate the handling of a run that starts again in a used folder and the check for repeated partition IDs, neither of which changes a first run in a new folder, and the FedProx runs predate adding the proximal gradient directly instead of through the loss, which a unit test compares with the gradient of the loss. The LIBERO evaluations ran before the action noise was seeded per episode. The episode list and the normalization statistics of a LeRobot dataset are read at LeRobot's default dataset revision, which for `HuggingFaceVLA/libero` is the commit that the recipes' `revision: main` trains on; a custom training YAML that pins another revision is not supported.

## License

The code in this example is released under the Apache License 2.0. The policy adapters and support code are shared with the [NVIDIA FLARE implementation](https://github.com/NVIDIA/NVFlare/tree/main/research/decent-vla) of the same testbed. The third-party code, model weights and data it uses carry their own terms:

| Component                                                                       | Used for                                                                          | License                                         |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ----------------------------------------------- |
| [lerobot](https://github.com/huggingface/lerobot)                               | SmolVLA and π0.5 policies, datasets, `lerobot-eval`                               | Apache-2.0                                      |
| [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)                            | GR00T N1.7 model code; `scripts/isaac_gr00t_pyav.patch` modifies one of its files | Apache-2.0                                      |
| [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)             | SmolVLA weights                                                                   | Apache-2.0                                      |
| [lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base)                   | π0.5 weights                                                                      | Gemma Terms of Use                              |
| [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224) | π0.5 tokenizer                                                                    | Gemma Terms of Use (gated)                      |
| [nvidia/GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B)             | GR00T N1.7 weights                                                                | NVIDIA Open Model License                       |
| [nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)     | GR00T N1.7 vision-language backbone                                               | NVIDIA Open Model License (gated)               |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)                     | simulation benchmark                                                              | MIT                                             |
| [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero)  | SmolVLA and π0.5 training data                                                    | Apache-2.0                                      |
| [IPEC-COMMUNITY LIBERO datasets](https://huggingface.co/IPEC-COMMUNITY)         | GR00T training data                                                               | not stated on Hugging Face; derived from LIBERO |

## Citation

```bibtex
@misc{duan2026decentvla,
  title         = {An Empirical Study and Open Testbed for Federated Fine-Tuning of Vision-Language-Action Models},
  author        = {Duan, Zhekai and Xie, Kevin Ziyang and Tan, Xinyu and Geng, Shikai and Zhou, Chengxu and
                   Kompella, Ramana and Liu, Gaowen and Lu, Chris Xiaoxuan},
  year          = {2026},
  eprint        = {2609.22973},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```
