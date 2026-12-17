---
tags: [medical, vision, simulation]
dataset: [OrganAMNIST]
framework: [MONAI]
---

# Final evaluation on a simulated held-out site

How can you measure performance on a fourth partition without letting it
influence FedAvg? Run only three simulated SuperNodes. Once training ends,
the ServerApp loads the final aggregated weights into a MONAI DenseNet121
and evaluates the reserved split once.

## Run locally

From this directory, use Python 3.11 in a fresh virtual environment. Download
[OrganAMNIST from MedMNIST](https://medmnist.com/) once on the simulation host.
The app checks the archive against the published checksum.

```bash
python -m pip install -e .
mkdir -p "$HOME/.cache/monai-held-out"
curl -fL 'https://zenodo.org/records/10519652/files/organamnist.npz?download=1' \
    -o "$HOME/.cache/monai-held-out/organamnist.npz"
python -m unittest test_partition
flwr federation simulation-config --num-supernodes=3 --client-resources-num-gpus=0
flwr run . --stream
```

The configuration command changes the selected simulation federation.
Use a dedicated local federation if you need to preserve existing settings.
Keep the default batch size of 16 for this small example.

## Interpret the output

Each client takes a separate block of eight training and two validation
images per class from the corresponding official splits. Each round should
return three training and three evaluation results. After two rounds look
for `Held-out accuracy` on 66 images (six per class from the test split).
Keep these test results out of model selection.

The sites are simulated. The archive has no hospital identifiers and all
processes share the same filesystem. The partition tests check routing
and disjoint indices within the training split. They cannot establish
patient independence or cross-hospital generalisation. The small balanced
subsets are intended to demonstrate the workflow.

See the [MedMNIST dataset record](https://zenodo.org/records/10519652)
for citation and usage terms.
