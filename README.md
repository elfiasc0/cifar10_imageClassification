# CIFAR-10 Image Classification

This project compares deep learning models on the 10-class CIFAR-10 image dataset. 

## Project goal and data

- **Task:** classify a 32×32 RGB image into one of the CIFAR-10 classes.
- **Metric:** classification accuracy; training and validation loss are also recorded.
- **Dataset:** CIFAR-10 from Hugging Face (`uoft-cs/cifar10`). Training uses a fixed, seeded split of 45,000 training images and 5,000 validation images. The separate 10,000-image test split is available for final evaluation.
- **Preprocessing:** random crop and horizontal flip for training; normalization for training and evaluation. Images in the demo and personal-photo set are padded to a square and resized to 32×32.

## What is implemented

| Project item | Current implementation / evidence |
|---|---|
| Classification models | MLP, small CNN, and CIFAR-10-adapted ResNet18 in [`phase2/train.py`](phase2/train.py). |
| Training setup | Cross-entropy loss and Adam optimizer; optional cosine learning-rate schedule; CUDA, Apple MPS, or CPU selection. |
| Validation and experiment tracking | Fixed seeded train/validation split, per-epoch `metrics.csv`, TensorBoard event files, and per-run `config.json`. |
| Checkpoints | `best.pt` checkpoints saved for the baseline runs; validation accuracy is recorded in the checkpoint. |
| Evaluation tools | [`phase2/evaluate.py`](phase2/evaluate.py) evaluates a checkpoint on the CIFAR-10 test set or an organized folder of personal photos, and saves JSON, CSV, and a confusion matrix. |
| Image demo | [`phase2/demo.py`](phase2/demo.py) provides a Gradio interface with the top three class predictions. A demo screenshot is in `phase2/`. |
| Personal images | `images/` contains 65 images across 9 class folders. There are currently no `frog/` images. |
| Sanity check | A successful one-batch CNN sanity run is documented in [`phase2/README.md`](phase2/README.md); it memorized the batch. Sanity output files are not included in this workspace. |

## Experiments present

Each experiment directory contains a configuration, epoch metrics, a best checkpoint, and a TensorBoard event file.

| Run | Model / settings | Best validation accuracy |
|---|---|---:|
| `mlp_baseline/` | MLP, 20 epochs | 43.52% |
| `cnn_baseline/` | CNN, 20 epochs | 80.00% |
| `resnet18_baseline/` | ResNet18, 20 epochs | 89.78% |
| `resnet18_experiment3/` | ResNet18, 50 epochs, cosine schedule | 93.30% |

The values above come from the best rows in each run's validation metrics. They are **not test-set results**. The project files include the test evaluation code, but no CIFAR-10 test result artifacts are currently present.

## Setup and usage

Use Python with the packages listed in [`phase2/requirements.txt`](phase2/requirements.txt). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r phase2/requirements.txt
```

Train a model (outputs are written under `runs/` relative to the current directory):

```bash
python phase2/train.py --model resnet18 --epochs 20 --seed 42
```

Run the one-batch sanity check:

```bash
python phase2/train.py --model cnn --sanity --sanity-steps 200
```

Evaluate a trained checkpoint on CIFAR-10's test split:

```bash
python phase2/evaluate.py --checkpoint resnet18_baseline/best.pt
```

Evaluate the labeled personal-photo folders instead:

```bash
python phase2/evaluate.py --checkpoint resnet18_baseline/best.pt --image-dir images
```

Launch the image demo with a trained checkpoint:

```bash
python phase2/demo.py resnet18_baseline/best.pt
```

For training details, model descriptions, and TensorBoard instructions, see [`phase2/README.md`](phase2/README.md). The project brief is [`DNNda project info 2026_27.pdf`](DNNda%20project%20info%202026_27.pdf).

## Current gaps

- Run `phase2/evaluate.py` on a selected checkpoint and preserve the CIFAR-10 test metrics and confusion matrix to report final test performance.
- Add labeled frog images before using `images/` for full 10-class personal-photo evaluation.
- The experiment configs list no weight decay. Regularization is present in the MLP through dropout and in the image augmentation pipeline; document any further regularization or early-stopping choices if required for the final report.
- Confirm the Gradio demo launch and image upload flow in the intended submission environment.

Downloaded datasets and generated `runs/` outputs are excluded by `.gitignore`; experiment artifacts already present in the repository are the four directories listed above.
