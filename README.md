# Privacy-Preserving Machine Learning with Homomorphic Encryption

An experimental research project exploring how neural-network inference can be performed on encrypted inputs using **Fully Homomorphic Encryption (FHE)**. The project compares conventional PyTorch inference with quantized/FHE-compatible inference using **Concrete ML** and encrypted tensor operations using **TenSEAL (CKKS)**.

The experiments cover tabular classification, handwritten-digit recognition, and histopathology image classification. The main focus is not only whether a model can be converted to an FHE-compatible representation, but also how quantization and encrypted computation affect predictive accuracy, runtime, and practical feasibility.

> **Status:** Research prototype. Results below are from the current notebooks and are not claims of production-ready performance or security.

## Research questions

- Can trained PyTorch models be converted into FHE-compatible models using post-training quantization (PTQ) or quantization-aware training (QAT)?
- How closely do quantized/FHE-simulated predictions match the original plaintext model?
- What changes when inference is performed through an encrypted client/server workflow?
- How do model size, dataset type, quantization, and batch size affect the feasibility of encrypted inference?

## Methods and libraries

### Concrete ML

Concrete ML is used to compile PyTorch models into quantized models that can be evaluated with FHE. The notebooks explore both:

- **PTQ:** compile a trained floating-point model using a representative input set and integer quantization.
- **QAT:** train a quantized model with Brevitas and compile it using `compile_brevitas_qat_model`.

The MNIST deployment notebook also uses Concrete ML's client/server workflow:

1. The client quantizes and encrypts an input.
2. The server evaluates the encrypted input with the compiled model.
3. The client decrypts and dequantizes the returned result.

### TenSEAL

TenSEAL is used for an exploratory encrypted-inference implementation with the **CKKS approximate-arithmetic scheme**. The Adult Income experiments encrypt input tensors and evaluate model operations over encrypted values. CKKS is approximate, so small numerical differences between plaintext and decrypted outputs are expected.

### Supporting stack

- Python, PyTorch, Torchvision
- Concrete ML / Concrete Python
- Brevitas for quantization-aware training
- TenSEAL for CKKS encrypted tensor operations
- NumPy, Pandas, scikit-learn, Matplotlib
- Jupyter notebooks for experiments and analysis

## Experimental Environment

All experiments were conducted in December 2026
on a CPU-only Linux environment.

| Component | Specification |
|---|---|
| OS | Linux |
| CPU | 4-core processor |
| RAM | 16 GB |
| GPU | Not available |
| Execution | CPU-based |

The experiments were conducted without GPU acceleration.
Reported accuracy metrics reflect the evaluated models
and datasets, while execution times are specific to the
hardware and software environment used.

Runtime comparisons with GPU-based implementations
should therefore be interpreted with caution.

## Experiments and results

The values below are taken from the saved notebook outputs. **FHE simulation and actual encrypted execution are reported separately** because they are different evaluation modes.

| Experiment | Evaluation set | Plaintext accuracy | Concrete ML FHE-simulated accuracy | Actual encrypted execution |
|---|---:|---:|---:|---|
| Adult Income MLP | Full test set (9,769) | **84.66%** | **84.62%** | Not run over the full test set |
| Adult Income MLP | One batch (128) | 85.94% (110/128) | — | **85.16%** (109/128); 127/128 predictions agreed with the plaintext model |
| MNIST QAT MLP | Full test set (10,000) | **94.18%** | **91.54%** | 9/10 correct in a separate 10-image encrypted client/server run |
| PathMNIST CNN | One batch (128) | **82.03%** | **39.06%** | Full encrypted execution was not completed |

Additional baseline: the separate, unquantized MNIST MLP notebook reached **97.64%** test accuracy at the end of its 10-epoch run. This is a different model configuration from the QAT experiment, so the two values should not be treated as a controlled PTQ-versus-QAT comparison.

### Adult Income

- Dataset split: 39,073 training rows and 9,769 test rows.
- Preprocessing: missing-value handling, standardisation of numeric columns, and one-hot encoding of categorical columns, producing 105 input features.
- Model: `105 → 64 → ReLU → 2` MLP.
- Concrete ML compilation: 6-bit quantization.
- On the full test set, plaintext and FHE-simulated accuracy were 84.66% and 84.62%, respectively, with 99.01% prediction agreement.
- A separate 128-row `fhe="execute"` batch produced 109/128 correct predictions and agreed with the plaintext model on 127/128 rows. The recorded wall time for that run was approximately 11 minutes 32 seconds; this is specific to the environment in which the notebook was run.
- The TenSEAL CKKS experiment was evaluated on a small batch of 8 samples: plaintext accuracy was 87.5%, TenSEAL accuracy was 75.0%, and model agreement was 87.5%. This small-sample result is exploratory, not a full-dataset benchmark.

### MNIST

Two MLP experiments are included:

- A conventional PyTorch MLP baseline trained for 10 epochs, with a 128-unit hidden representation, reached 97.64% test accuracy in its recorded run.
- A Brevitas QAT MLP uses 3-bit quantization modules and two 32-unit hidden layers. After Concrete ML compilation, full-test-set FHE simulation achieved 91.54% accuracy compared with 94.18% for the plaintext QAT model (94.87% prediction agreement).

The QAT notebook also contains a client/server encrypted-inference experiment. In the recorded 10-image run, 9 predictions were correct. The run took approximately 50.5 seconds in that environment; it is a small demonstration rather than a throughput benchmark.

### PathMNIST

- Dataset: 28 × 28 RGB histopathology patches across 9 classes.
- Model: a three-block convolutional network with ReLU, max-pooling, and a final fully connected classifier.
- The saved checkpoint achieved 81.82% plaintext accuracy on the complete 7,180-image test set; the first 128-image batch achieved 82.03%.
- On that 128-image batch, Concrete ML FHE simulation achieved 39.06%. This substantial gap is an important limitation of the current experiment and needs further investigation before the encrypted model can be considered useful.
- The notebook records that full FHE execution of a 512-image CNN batch did not complete in an earlier long-running attempt. A separate single-image encrypted execution attempt was also commented out after running out of memory on a 16 GB machine.

## Repository structure

```text
.
├── .data/
│   ├── adult.csv                 # Adult Income data used by the tabular experiment
│   ├── data.csv                  # Additional dataset file
│   └── titanic/                  # Titanic CSV files for the proof of concept
├── archived/                     # Earlier proof-of-concept implementations
├── checkpoints/                  # Saved model checkpoints
├── papers/                       # Reference paper used during the project
├── tutorials/                    # Concrete ML CNN and TenSEAL CNN tutorials
├── 0-poc_revised.ipynb           # Titanic FHE proof of concept
├── 1-AdultIncomeMLP.ipynb        # Adult Income: PyTorch, Concrete ML, and TenSEAL
├── 2-MNISTPtq.ipynb              # Conventional MNIST MLP baseline
├── 2-MNISTQat.ipynb              # Brevitas QAT and Concrete ML encrypted inference
├── 3-PathMNIST.ipynb             # PathMNIST CNN and Concrete ML PTQ exploration
├── EDA_Adult_income.ipynb       # Adult Income exploratory data analysis
├── fhe.py                        # Experimental FHE/MNIST helper implementation
└── requirements.txt              # Pinned experiment environment
```

## Setup

The experiments are notebook-based. Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/jakkakaushik/Privacy-Preserving-ML-with-Homomorphic-Encryption.git
cd Privacy-Preserving-ML-with-Homomorphic-Encryption

python -m venv .venv
```

Activate the environment and install the pinned dependencies:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter lab
```

### Dataset notes

- **Adult Income:** the main notebook expects `.data/adult.csv`.
- **Titanic:** the proof-of-concept notebook reads files from `.data/titanic/`.
- **MNIST:** Torchvision downloads MNIST to the notebook's configured data directory when `download=True` is used.
- **PathMNIST:** the notebook expects `.data/pathmnist.npz` with `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images`, and `test_labels` arrays. This file is not included in the repository archive and must be obtained separately from the PathMNIST/MedMNIST dataset source.

Some notebooks load checkpoints using relative paths. Run them from the repository root, and check the checkpoint filename referenced in the notebook before starting a training or inference cell.

## Reproducing the main experiments

A practical order is:

1. Run `EDA_Adult_income.ipynb` to inspect the tabular data.
2. Run `1-AdultIncomeMLP.ipynb` for preprocessing, plaintext training, Concrete ML compilation, FHE evaluation, and the TenSEAL CKKS experiment.
3. Run `2-MNISTPtq.ipynb` for the conventional MNIST baseline.
4. Run `2-MNISTQat.ipynb` for quantization-aware training, full-test-set FHE simulation, and the encrypted client/server demonstration.
5. Prepare the PathMNIST data file, then run `3-PathMNIST.ipynb` to examine CNN compilation and its current accuracy/runtime limitations.

For a Concrete ML experiment, pay attention to the `fhe` argument:

- `fhe="simulate"` evaluates the quantized model in the FHE simulation path. It is useful for debugging and comparing predictions, but it is **not the same as running the encrypted circuit**.
- `fhe="execute"` runs the compiled FHE circuit. The MNIST client/server notebook additionally demonstrates encryption at the client, server-side evaluation, and decryption at the client.

## Current limitations and next steps

This repository is an evolving experimental project. The saved results identify several concrete areas for improvement:

1. **PathMNIST quantization gap:** investigate why the 128-image FHE-simulated accuracy (39.06%) is much lower than the plaintext result (82.03%). Validate preprocessing, calibration data, quantization settings, and model compatibility.
2. **CNN FHE cost:** reduce model complexity, test smaller batches, and profile memory/runtime before attempting larger encrypted CNN workloads.
3. **Broader evaluation:** report accuracy, precision, recall, F1-score, prediction agreement, latency, and memory use on consistent test subsets.
4. **Reproducibility:** record hardware, operating system, library versions, random seeds, compilation settings, and exact evaluation commands alongside each benchmark.
5. **TenSEAL validation:** expand beyond the current small-batch experiment and quantify approximation error and encrypted inference cost systematically.

Do not interpret the reported accuracy values as evidence that every model is equally suitable for FHE. The experiments show that feasibility and accuracy retention depend strongly on the architecture, quantization method, and evaluation path.

## References and attribution

- [TenSEAL](https://github.com/OpenMined/TenSEAL) — encrypted tensor operations and CKKS implementation. The initial proof of concept was informed by the [TenSEAL encrypted logistic-regression tutorial](https://github.com/OpenMined/TenSEAL/blob/main/tutorials/Tutorial%201%20-%20Training%20and%20Evaluation%20of%20Logistic%20Regression%20on%20Encrypted%20Data.ipynb).
- [Concrete ML](https://github.com/zama-ai/concrete-ml) — quantization and FHE compilation for machine-learning models.
- [Brevitas](https://github.com/Xilinx/brevitas) — quantization-aware neural-network modules used in the MNIST QAT experiment.
- [Adult Income dataset](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset) — tabular classification experiment.
- [MedMNIST](https://medmnist.com/) — PathMNIST dataset family.

