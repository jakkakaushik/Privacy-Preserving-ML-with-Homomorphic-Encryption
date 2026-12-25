# Privacy-Preserving Machine Learning with Homomorphic Encryption

An experimental project exploring how neural-network inference can be performed on encrypted inputs using **Fully Homomorphic Encryption (FHE)** and **Homomorphic Encryption (HE)**-enabled machine-learning frameworks.

The project investigates two complementary approaches:

- **Concrete ML (Zama):** converts supported PyTorch models into quantized models that can be executed using FHE.
- **TenSEAL (OpenMined):** provides encrypted tensor operations using the CKKS scheme, which can be used to prototype neural-network computations over encrypted data.

The experiments cover tabular classification and image classification, with an emphasis on understanding the practical trade-offs between model accuracy, quantization, encrypted computation, and execution time.

> **Project status:** This repository is an experimental implementation and collection of notebooks, not a production-ready privacy-preserving ML system. The notebooks explore different stages of the workflow; not every model or experiment is demonstrated to complete end-to-end FHE execution.

---

## Background and credit

This project is based on coursework for 95-878 Engineering Privacy in Software at Carnegie Mellon University, with credit to Prahaladh Chandrahasan. Jakka Kaushik reran the experiments in December 2026 and recorded the results below.

## Results

Run in December 2026 on a 4-core Linux machine with 16 GB of memory and no GPU.

| Experiment | Plaintext accuracy | Encrypted or simulated accuracy | Mode |
|---|---|---|---|
| Adult Income MLP, full test set (9,769) | 84.66% | 84.62% | FHE simulation |
| Adult Income MLP, 128 samples | 85.9% (110/128) | 85.2% (109/128) | Real FHE, about 5.4 s per sample |
| MNIST QAT MLP, full test set (10,000) | 94.2% | 91.5% | FHE simulation |
| MNIST QAT MLP, 10 images | - | 9/10 | Real FHE, about 5 s per image |
| MNIST MLP before quantization, full test set | 97.6% | - | Plaintext only |
| PathMNIST CNN, 128 images | 82.0% | 39.1% | FHE simulation |

- FHE simulation reproduces the effects of quantization and rounding without encrypting the data. Only the rows marked "Real FHE" used encrypted inputs.
- The PathMNIST CNN loses much of its accuracy after quantization. A likely cause is that the notebook calibrates it on a single random input. Encrypting even one image ran out of memory on this machine.
- The TenSEAL (CKKS) version of the Adult Income model leaves out the ReLU layer. It agreed with the plaintext model on 7 of 8 samples at about 4.4 s per sample, which is too few to measure accuracy.

To rerun PathMNIST, download `pathmnist.npz` from [MedMNIST](https://zenodo.org/records/10519652) into `.data/`.

## Why this project?

In a conventional machine-learning workflow, a service provider usually needs access to plaintext input data to run inference. That can expose sensitive information when data is sent to an external server.

Homomorphic encryption offers another possibility: a client encrypts its input, a server performs supported computations on the ciphertext, and the client decrypts the result. The server can process the encrypted input without directly seeing its plaintext values.

This project studies that idea in the context of neural networks.

## What the project explores

### 1. Tabular classification — Adult Income

The Adult Income experiment uses a multilayer perceptron (MLP) to investigate privacy-preserving classification on structured data.

The notebook includes:

- Data cleaning and preprocessing, including handling missing categorical values.
- Feature encoding and scaling.
- A PyTorch baseline classifier.
- Model conversion and quantized inference with Concrete ML.
- Experiments with TenSEAL's CKKS encrypted-tensor operations.
- Comparisons between plaintext predictions and encrypted/quantized inference workflows.

Main notebook: [`1-AdultIncomeMLP.ipynb`](1-AdultIncomeMLP.ipynb)

### 2. Image classification — MNIST

The MNIST experiments investigate how quantization can make neural networks more suitable for FHE execution.

Two approaches are explored:

- **Post-Training Quantization (PTQ):** quantize a trained PyTorch model during conversion.
- **Quantization-Aware Training (QAT):** use Brevitas quantization modules during model construction/training, then compile the model with Concrete ML.

The notebooks define MLP-based classifiers for handwritten-digit recognition and explore the Concrete ML compilation and inference workflow.

Notebooks:
- [`2-MNISTPtq.ipynb`](2-MNISTPtq.ipynb)
- [`2-MNISTQat.ipynb`](2-MNISTQat.ipynb)

### 3. Image classification — PathMNIST

The PathMNIST experiment explores a convolutional neural network (CNN) for nine-class histopathology image classification.

It includes:

- PathMNIST dataset preparation.
- CNN model definitions and training/evaluation code.
- Concrete ML conversion using post-training quantization.
- Quantized inference and FHE simulation experiments.
- An attempted FHE execution workflow.

**Important:** the notebook records that a full `fhe="execute"` run was still incomplete after a very long runtime. Therefore, this repository should not be presented as having demonstrated practical, completed FHE execution for the PathMNIST CNN.

Main notebook: [`3-PathMNIST.ipynb`](3-PathMNIST.ipynb)

### 4. Initial proof of concept

[`0-poc_revised.ipynb`](0-poc_revised.ipynb) contains an early proof of concept using a small classifier. It explores model compilation with Concrete ML and encrypted computation concepts with TenSEAL.

---

## Technologies

| Technology | Role in the project |
|---|---|
| Python | Main implementation language |
| PyTorch | Neural-network construction and training |
| Concrete ML | Quantization and compilation of supported models for FHE |
| Concrete / Concrete Python | FHE execution backend used by Concrete ML |
| TenSEAL | Encrypted tensor operations using schemes such as CKKS |
| Brevitas | Quantization-aware neural-network layers |
| NumPy and pandas | Numerical operations and tabular-data handling |
| scikit-learn | Data preprocessing and evaluation utilities |
| Jupyter Notebook | Experimentation and documentation |

---

## Repository structure

```text
homomorphic project/
├── .data/
│   ├── adult.csv
│   ├── data.csv
│   └── titanic/
├── 0-poc_revised.ipynb
├── 1-AdultIncomeMLP.ipynb
├── 2-MNISTPtq.ipynb
├── 2-MNISTQat.ipynb
├── 3-PathMNIST.ipynb
├── EDA_Adult_income.ipynb
├── fhe.py
├── checkpoints/
│   ├── baseline_model.pth
│   ├── baseline_model_state_dict.pth
│   └── mnist_mlp _quantized.pth
├── archived/
│   ├── 0-poc.ipynb
│   └── prev_model.py
├── papers/
├── tutorials/
├── requirements.txt
└── README.md
```

The `tutorials/` directory contains reference notebooks for Concrete/CNN and TenSEAL/CNN workflows. The `archived/` directory stores earlier experiments. The `.data/` directory contains local datasets used by the notebooks.

---

## Getting started

### Requirements

- Python **3.10** is the version indicated by the original project setup.
- pip
- Jupyter Notebook or JupyterLab

FHE libraries can have platform- and version-specific dependencies. For the most reproducible setup, use a clean Python 3.10 environment and install the pinned dependencies from `requirements.txt`.

### 1. Clone the repository

```bash
git clone <repository-url>
cd "homomorphic project"
```

Replace `<repository-url>` with the URL of your Git repository.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch JupyterLab

```bash
jupyter lab
```

Open the notebook you want to run and execute its cells in order.

---

## Suggested experiment order

If you are new to the repository, use this order:

1. **`0-poc_revised.ipynb`** — understand the basic Concrete ML and TenSEAL workflow.
2. **`1-AdultIncomeMLP.ipynb`** — explore tabular classification, preprocessing, and the two HE approaches.
3. **`2-MNISTPtq.ipynb`** — study post-training quantization on an MLP.
4. **`2-MNISTQat.ipynb`** — compare the quantization-aware training workflow.
5. **`3-PathMNIST.ipynb`** — examine the more demanding CNN experiment.

Run `EDA_Adult_income.ipynb` when you want to inspect the Adult Income dataset and its preprocessing.

---

## Important concepts

- **Homomorphic Encryption (HE):** cryptographic techniques that allow certain computations to be performed on encrypted data.
- **Fully Homomorphic Encryption (FHE):** supports arbitrary computations in principle, subject to the scheme's supported operations and practical computational costs.
- **CKKS:** an approximate homomorphic encryption scheme commonly used for computations on encrypted real-valued data.
- **Quantization:** represents model values with reduced numerical precision, which can make supported neural-network operations more suitable for FHE.
- **PTQ:** quantization applied after a model has been trained.
- **QAT:** quantization effects are incorporated into the training process.

Concrete ML and TenSEAL are different frameworks with different APIs and execution models. Their experiments should not be assumed to be interchangeable.

---

## Limitations and considerations

1. **Performance:** encrypted computation is generally much more computationally expensive than ordinary plaintext inference. Execution time and memory use can increase substantially.
2. **Model compatibility:** not every PyTorch layer or operation can be compiled to FHE. Models may need architectural changes or quantization.
3. **Numerical precision:** quantization and approximate arithmetic can affect model outputs and accuracy.
4. **Dataset and model scope:** results from Adult Income, MNIST, and PathMNIST are specific to the tested models and configurations; they do not establish performance for all ML workloads.
5. **Execution status:** FHE simulation and actual FHE execution are distinct. A successful simulation does not, by itself, prove that the corresponding encrypted execution completed.
6. **Security configuration:** encryption parameters must be selected and reviewed carefully for a real deployment. This repository is not a security audit or production deployment guide.

For these reasons, treat the notebooks as research and learning experiments. Before reporting a result, rerun the relevant notebook and record the exact model, parameters, dataset split, accuracy, and execution mode (`disable`, `simulate`, or `execute`, as applicable).

---

## Further work

Potential directions for extending the experiments include:

- Establishing reproducible plaintext, quantized, simulated-FHE, and executed-FHE benchmarks.
- Reporting accuracy, latency, memory use, and model size under clearly documented settings.
- Studying the accuracy–precision–performance trade-off across quantization bit-widths.
- Investigating which CNN operations dominate FHE compilation and execution cost.
- Improving model compatibility and evaluating smaller architectures for encrypted inference.
- Documenting the threat model, key ownership, encryption parameters, and client/server workflow.

---

## References

- [Concrete ML documentation](https://docs.zama.ai/concrete-ml)
- [Concrete documentation](https://docs.zama.ai/concrete)
- [TenSEAL repository](https://github.com/OpenMined/TenSEAL)
- [Brevitas repository](https://github.com/Xilinx/brevitas)

The `papers/` and `tutorials/` directories also contain reference material used during the experiments.

---

## Disclaimer

This repository is intended for educational and experimental purposes. It does not constitute a production-ready encrypted inference service, and no claim of end-to-end privacy, deployment security, or production performance should be made without further implementation, testing, and security review.
