
<div align="center">

# Deep Learning Image Deblurring

### Multi-Scale Image Restoration with Adaptive Convolutional Networks

A PyTorch-based image restoration implementation exploring
multi-scale encoder-decoder architectures, dynamic filtering,
cubic attention and frequency-domain optimization for
single-image motion deblurring.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-2563EB?style=for-the-badge)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-8B5CF6?style=for-the-badge)
![Image Restoration](https://img.shields.io/badge/Image_Restoration-059669?style=for-the-badge)
![FFT](https://img.shields.io/badge/Frequency_Domain-FFT-F59E0B?style=for-the-badge)

**Convolutional Neural Networks · Adaptive Filtering ·
Residual Learning · Multi-Scale Supervision · Fourier Analysis**

[Overview](#overview) •
[Architecture](#network-architecture) •
[Loss Functions](#training-objective) •
[Evaluation](#model-evaluation) •
[Installation](#getting-started)

</div>

---

## Overview

Motion blur is a common image degradation problem caused by
camera movement, object motion and exposure duration.

Recovering a sharp image from a blurred observation is a
challenging inverse problem because fine spatial details and
high-frequency information may be significantly degraded.

This repository explores a ConvIR-based image restoration
architecture that combines hierarchical convolutional feature
extraction, adaptive filtering, multi-scale pooling and
frequency-domain learning.

Unlike conventional image classification networks, the model
performs dense image-to-image prediction, reconstructing
spatial details while preserving the original image structure.

---

## Problem Formulation

A simplified image degradation model is represented as:

$$
B = K * S + N
$$

Where:

- B represents the observed blurred image.
- S represents the underlying sharp image.
- K represents the blur kernel.
- N represents additive noise.
- * represents convolution.

The objective is to learn a nonlinear restoration function:

$$
\hat{S} = f_{\theta}(B)
$$

Where the network parameters are optimized using paired
blurred and sharp training images.

The model learns restoration directly from data rather
than explicitly estimating an individual blur kernel.

---

## Technical Highlights

| Component | Implementation |
| :--- | :--- |
| Network | ConvIR |
| Architecture | Three-level encoder-decoder CNN |
| Feature dimensions | 32, 64, 128 channels |
| Residual learning | Feature-level and image-level residual connections |
| Attention | Horizontal and vertical cubic strip attention |
| Adaptive filtering | Input-conditioned grouped dynamic filters |
| Context modeling | Multi-scale deep pooling |
| Feature fusion | SCM and FAM modules |
| Supervision | Full, half and quarter-resolution outputs |
| Loss function | Multi-scale L1 + FFT loss |
| Optimization | Adam |
| Learning rate schedule | Warmup and cosine annealing |
| Evaluation | Peak Signal-to-Noise Ratio |
| Dataset | GoPro-compatible paired image data |

---

## Network Architecture

The network follows a hierarchical encoder-decoder
architecture with multi-resolution image inputs and
skip-connected feature reconstruction.

```mermaid
flowchart TD
    A[Blurred RGB Image] --> B[Initial Convolution]

    A --> C[Half Resolution Input]
    C --> D[Quarter Resolution Input]

    B --> E[Encoder Stage 1 - 32 Channels]

    E --> F[Downsampling]
    C --> G[Shallow Feature Module]
    G --> H[Feature Aggregation]
    F --> H

    H --> I[Encoder Stage 2 - 64 Channels]

    I --> J[Downsampling]
    D --> K[Shallow Feature Module]
    K --> L[Feature Aggregation]
    J --> L

    L --> M[Encoder Stage 3 - 128 Channels]

    M --> N[Decoder Stage 1]
    N --> O[Quarter Scale Restored Image]

    N --> P[Upsampling]
    I --> Q[Skip Feature Fusion]
    P --> Q

    Q --> R[Decoder Stage 2]
    R --> S[Half Scale Restored Image]

    R --> T[Upsampling]
    E --> U[Skip Feature Fusion]
    T --> U

    U --> V[Decoder Stage 3]
    V --> W[Full Resolution Restored Image]
```

### Encoder

The encoder progressively extracts hierarchical
features at different spatial resolutions.

| Stage | Spatial Resolution | Channels |
| :--- | :--- | ---: |
| Encoder 1 | H × W | 32 |
| Encoder 2 | H/2 × W/2 | 64 |
| Encoder 3 | H/4 × W/4 | 128 |

Each encoder stage contains 16 residual blocks by default.

The final residual block in each stage incorporates
a deep pooling and adaptive filtering module.

### Decoder

The decoder progressively reconstructs spatial details
using convolutional and transposed convolutional layers.

Encoder features are concatenated with decoder features
through skip connections.

The model produces restored images at three resolutions:

- Quarter resolution.
- Half resolution.
- Full resolution.

The full-resolution prediction is used for final evaluation.

---

## Residual Learning

Residual learning allows a neural network to learn
corrections rather than reconstructing an entire
representation from scratch.

A residual block is represented as:

$$
y = x + F_{\theta}(x)
$$

The implementation also applies residual learning
at the image reconstruction level.

For each spatial scale:

$$
\hat{S}_s = B_s + R_{\theta,s}(B)
$$

Where:

- B is the blurred input.
- B_s is the blurred input at scale s.
- R is the predicted restoration residual.
- S_hat is the reconstructed sharp image.

This architecture allows the network to preserve useful
input information while learning corrective features.

---

## Core Architectural Components

### 1. Shallow Feature Module — SCM

The SCM extracts features directly from downsampled
versions of the blurred input.

It uses:

- 3×3 convolutions.
- 1×1 channel transformations.
- GELU activations.
- Instance normalization.

These features provide additional image information
to deeper encoder stages.

### 2. Feature Aggregation Module — FAM

The FAM combines encoder features with the corresponding
multi-scale input features.

The implementation concatenates both feature maps
along the channel dimension and applies a convolution.

$$
F_{\mathrm{fused}} =
\operatorname{Conv}
\left(
\operatorname{Concat}(F_1,F_2)
\right)
$$

This enables feature aggregation across different
levels of the network.

---

## Multi-Scale Deep Pooling

Blur patterns may occur across different spatial extents.

The DeepPoolLayer captures contextual information
using hierarchical average pooling and adaptive
filtering operations.

```mermaid
flowchart TD
    A[Input Feature Map] --> B[Average Pooling 8]
    A --> C[Average Pooling 4]
    A --> D[Average Pooling 2]

    B --> E[Convolution and Adaptive Kernel]
    E --> F[Upsampling]
    F --> G[Feature Addition]
    C --> G

    G --> H[Convolution and Adaptive Kernel]
    H --> I[Upsampling]
    I --> J[Feature Addition]
    D --> J

    J --> K[Convolution and Adaptive Kernel]

    E --> L[Upsampling and Aggregation]
    H --> L
    K --> L
    A --> L

    L --> M[GELU and Convolution]
    M --> N[Context-Enriched Features]
```

### Pooling Configuration

| Pooling Scale | Dilation |
| ---: | ---: |
| 8 | 7 |
| 4 | 9 |
| 2 | 11 |

The pooled features are progressively processed,
upsampled and aggregated with the input representation.

Combining pooling and dilated filtering allows the
network to incorporate information across larger
spatial regions.

---

## Dynamic Filtering

Standard convolution uses learned filters that remain
fixed after training.

Dynamic filtering generates filtering weights conditioned
on the input feature map.

Conceptually:

$$
W(x) = g_{\theta}(x)
$$

$$
y = W(x) * x
$$

The implementation uses:

- Adaptive average pooling.
- 1×1 convolution for filter generation.
- Batch normalization.
- Tanh activation.
- Grouped feature processing.
- Dilated neighborhood extraction using unfolding.
- Learnable channel-wise feature scaling.

Input-dependent filtering provides a mechanism for
adapting feature transformations to different
image degradation patterns.

---

## Cubic Strip-Based Attention

Motion blur can contain directional structures.

The cubic attention module combines horizontal and
vertical strip-based filtering operations.

```mermaid
flowchart LR
    A[Input Features] --> B[Horizontal Strip Attention]
    B --> C[Vertical Strip Attention]
    C --> D[Learnable Scaling]
    A --> E[Residual Scaling]
    D --> F[Feature Addition]
    E --> F
    F --> G[Attention Output]
```

Horizontal filtering uses a 1×k neighborhood.

Vertical filtering uses a k×1 neighborhood.

The attention output is combined with the input
through learnable channel-wise parameters:

$$
y = \gamma A(x) + \beta x
$$

The implementation initializes gamma to zero and
beta to one.

This allows the module to initially behave like an
identity transformation while learning attention-based
corrections during optimization.

---

## Multi-Shape Kernel Module

The MultiShapeKernel combines two complementary
feature-processing branches.

```mermaid
flowchart TD
    A[Input Feature Map] --> B[Square Dynamic Filtering]
    A --> C[Horizontal and Vertical Strip Attention]

    B --> D[Feature Addition]
    C --> D

    D --> E[Multi-Shape Representation]
```

The square branch processes two-dimensional neighborhoods.

The strip branch processes directional spatial neighborhoods.

The resulting representations are combined through
element-wise addition.

$$
F_{\mathrm{out}} =
F_{\mathrm{square}} + F_{\mathrm{strip}}
$$

---

## Training Objective

The network is optimized using a combination of
spatial-domain and frequency-domain reconstruction losses.

### 1. Multi-Scale Content Loss

The model produces predictions at three spatial resolutions.

The sharp ground-truth image is resized to match
the corresponding predictions.

The content loss is computed using L1 distance.

$$
\mathcal{L}_{content}
=
\sum_{s \in \{1,\frac{1}{2},\frac{1}{4}\}}
\|\hat{S}_s-S_s\|_1
$$

This provides direct reconstruction supervision
at multiple stages of the decoder.

### 2. Frequency-Domain Loss

Image blur affects the spatial frequency representation
of an image, including fine edges and texture information.

The implementation applies a two-dimensional
Fast Fourier Transform to predictions and targets.

$$
\mathcal{F}(I)
=
\operatorname{FFT2}(I)
$$

The real and imaginary Fourier components are stacked
and compared using L1 loss.

$$
\mathcal{L}_{FFT}
=
\sum_s
\|
\Phi(\hat{S}_s)-\Phi(S_s)
\|_1
$$

Where Phi represents the stacked real and imaginary
components of the two-dimensional Fourier transform.

Frequency-domain supervision provides an additional
constraint on the reconstructed image spectrum.

### 3. Combined Loss

The complete training objective is:

$$
\boxed{
\mathcal{L}_{total}
=
\mathcal{L}_{content}
+
0.1\mathcal{L}_{FFT}
}
$$

This combines pixel-level reconstruction accuracy
with frequency-domain consistency.

The actual training implementation does not include
a VGG-based perceptual loss.

---

## Dataset

The implementation supports paired blurred and
sharp image datasets using a GoPro-compatible structure.

Each blurred image must have a corresponding
sharp image with the same filename.

```text
dataset/
│
├── train/
│   ├── blur/
│   └── sharp/
│
├── valid/
│   ├── blur/
│   └── sharp/
│
└── test/
    ├── blur/
    └── sharp/
```

### Data Preprocessing

Training transformations include:

- Paired random cropping.
- 256×256 image patches.
- Paired random horizontal flipping.
- Image-to-tensor conversion.

The same spatial transformation is applied to both
the blurred input and its corresponding sharp target.

This preserves the pixel-level alignment required
for supervised image restoration.

The bundled sample directory is named `datag`.

The current test loader reads the `valid` directory.
An independent test split requires modifying this loader.

---

## Training Configuration

The following values are default configurations
defined in the source code.

| Hyperparameter | Default Value |
| :--- | :--- |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 4 |
| Training epochs | 3,000 |
| Adam beta 1 | 0.9 |
| Adam beta 2 | 0.999 |
| Weight decay | 0 |
| Warmup epochs | 3 |
| Minimum cosine learning rate | 0.000001 |
| Training crop size | 256 × 256 |
| Gradient clipping norm | 0.001 |
| Frequency loss weight | 0.1 |
| Validation interval | 100 epochs |
| Checkpoint interval | 100 epochs |

These values describe the configured training procedure,
not independently verified settings used to produce
the included checkpoint.

### Learning Rate Scheduling

The optimizer uses a warmup scheduling stage followed
by cosine annealing.

Cosine annealing progressively reduces the learning rate
according to a cosine-shaped schedule.

### Gradient Clipping

Gradient norm clipping is applied during training
to constrain the magnitude of parameter gradients.

### Experiment Logging

TensorBoard logging records:

- Iteration-level pixel loss.
- Iteration-level FFT loss.
- Validation PSNR.

### Checkpointing

The training pipeline supports:

- Saving model parameters.
- Saving optimizer state.
- Resuming from a checkpoint.
- Periodic checkpoint generation.
- Final model checkpoint generation.

---

## Model Evaluation

The implementation evaluates restoration quality using
Peak Signal-to-Noise Ratio.

### Mean Squared Error

$$
MSE =
\frac{1}{N}
\sum_{i=1}^{N}
(\hat{S}_i-S_i)^2
$$

### Peak Signal-to-Noise Ratio — PSNR

$$
PSNR =
10\log_{10}
\left(
\frac{MAX_I^2}{MSE}
\right)
$$

The implementation evaluates normalized images using
a data range of 1.

Therefore:

$$
PSNR =
10\log_{10}
\left(
\frac{1}{MSE}
\right)
$$

Higher PSNR generally indicates lower pixel-level
reconstruction error.

### Evaluation Pipeline

```mermaid
flowchart TD
    A[Blurred Image] --> B[Reflection Padding]
    B --> C[ConvIR Network]
    C --> D[Full Resolution Output]
    D --> E[Crop to Original Dimensions]
    E --> F[Clamp Values to 0-1]
    F --> G[Restored Image]
    G --> H[PSNR Calculation]
    I[Sharp Ground Truth] --> H
```

The evaluation implementation supports:

- Loading a trained checkpoint.
- Running inference without gradient computation.
- Reflection padding to compatible image dimensions.
- Cropping back to the original resolution.
- PSNR calculation for each image.
- Average PSNR reporting.
- Inference timing.
- Optional restored image export.

### Additional Evaluation Metrics

Future evaluation can include:

| Metric | Purpose |
| :--- | :--- |
| SSIM | Structural similarity |
| LPIPS | Perceptual image similarity |
| Parameter count | Model complexity |
| FLOPs | Computational complexity |
| Peak GPU memory | Resource consumption |
| Inference latency | Deployment efficiency |

These additional metrics are proposed extensions,
not currently verified evaluation outputs.

---

## Results and Reproducibility

The repository includes a GoPro-named model checkpoint
and example restoration artifacts.

| Artifact | Description |
| :--- | :--- |
| gopro.pkl | Bundled model checkpoint |
| Results/ | Example output artifacts |
| Project_Report.pdf | Supporting project documentation |

Actual benchmark values should be reproduced by running
the evaluation pipeline on a properly separated dataset.

No unverified PSNR, SSIM or state-of-the-art performance
claims are made.

Checkpoint provenance and redistribution permissions
should be confirmed before public distribution.

---

## Repository Structure

```text
Deep-Learning-Image-Deblurring/
│
├── models/
│   ├── ConvIR.py
│   └── layers.py
│
├── data/
│   ├── __init__.py
│   ├── data_augment.py
│   └── data_load.py
│
├── datag/
├── Results/
│
├── main.py
├── train.py
├── valid.py
├── eval.py
├── utils.py
├── gopro.pkl
├── Project_Report.pdf
├── .gitignore
└── README.md
```

### Module Responsibilities

| File | Responsibility |
| :--- | :--- |
| ConvIR.py | Encoder-decoder network architecture |
| layers.py | Residual blocks, attention and dynamic filtering |
| data_augment.py | Paired image transformations |
| data_load.py | Dataset and DataLoader implementation |
| train.py | Optimization and training loop |
| valid.py | Validation and PSNR calculation |
| eval.py | Checkpoint inference and image restoration |
| main.py | Command-line configuration and orchestration |
| utils.py | Training and evaluation utility functions |

---

## Getting Started

### Prerequisites

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Scikit-image
- TensorBoard
- Warmup scheduler

A CUDA-compatible GPU is recommended for model training.
CPU execution is supported by the device selection logic.

### 1. Download the Repository

```bash
git clone https://github.com/Raja-bibla/Deep-Learning-Image-Deblurring.git

cd Deep-Learning-Image-Deblurring
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install torch torchvision numpy pillow scikit-image tensorboard warmup-scheduler
```

Install a PyTorch build compatible with your
operating system and available hardware.

The dependency installation has not been independently
tested, and exact compatible versions are not pinned.

### 4. Prepare the Dataset

Obtain an authorized copy of a paired image restoration
dataset and organize it into matching blur and sharp
directories.

---

## Training the Model

```bash
python main.py \
    --mode train \
    --data_dir /path/to/GOPRO \
    --batch_size 4 \
    --learning_rate 0.0001 \
    --num_epoch 3000
```

For an initial smoke test:

```bash
python main.py \
    --mode train \
    --data_dir datag \
    --batch_size 2 \
    --num_epoch 4 \
    --num_worker 0
```

The bundled samples are not a replacement for the
full training dataset.

These commands reflect the existing argument parser.
Successful training has not been independently reproduced.

### Resume Training

```bash
python main.py \
    --mode train \
    --data_dir /path/to/GOPRO \
    --resume results/ConvIR/test/model.pkl
```

Only resume from trusted checkpoints.

### Monitor Training

```bash
tensorboard --logdir runs
```

---

## Running Evaluation

The original evaluation command is:

```bash
python3 main.py \
    --mode test \
    --data_dir datag \
    --test_model gopro.pkl \
    --save_image True
```

Restored images are written to the configured
result directory.

The default output directory is:

```text
results/ConvIR/GOPRO/
```

Note that `Results/` and `results/` may represent
different directories on case-sensitive systems.

For a valid benchmark, evaluation must use images
that were not included in model training.

PyTorch pickle-based checkpoints should only be loaded
when their source is trusted.

---

## Technology Stack

| Category | Technology |
| :--- | :--- |
| Programming | Python |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision |
| Numerical Computing | NumPy |
| Image Processing | Pillow |
| Evaluation | Scikit-image |
| Experiment Tracking | TensorBoard |
| Optimization | Adam |
| Signal Processing | Two-Dimensional FFT |
| Architecture | ConvIR |

---

## Research Extensions

Potential experiments include:

### Architecture Ablation

- Remove cubic attention.
- Remove dynamic filtering.
- Remove deep pooling.
- Compare different dilation configurations.
- Compare different numbers of residual blocks.

### Loss Function Ablation

- L1 loss only.
- L1 with frequency-domain supervision.
- Different FFT loss weights.
- Optional perceptual loss extension.

### Model Efficiency

- Compare inference latency across resolutions.
- Measure model parameter count.
- Investigate mixed-precision training.
- Explore pruning and quantization.

### Generalization

- Evaluate on unseen motion blur patterns.
- Compare synthetic and real-world blur.
- Evaluate performance across different image resolutions.

These experiments are proposed research directions,
not completed ablation studies.

---

## Known Limitations

- Independent benchmark reproduction is required.
- Training can be computationally expensive.
- The evaluation loader currently reads the validation split.
- SSIM and perceptual metrics are not implemented.
- The best-checkpoint logic does not update the stored
  best PSNR value after improvement.
- Training and inference dependency versions are not pinned.
- Checkpoint provenance requires verification.
- Generalization to unseen blur distributions is unverified.

---

## Future Roadmap

- [ ] Reproduce GoPro benchmark results.
- [ ] Create independent training, validation and test splits.
- [ ] Add PSNR and SSIM comparison tables.
- [ ] Perform architectural ablation experiments.
- [ ] Evaluate frequency-domain loss contributions.
- [ ] Compare against established restoration baselines.
- [ ] Fix best-checkpoint selection logic.
- [ ] Introduce mixed-precision training.
- [ ] Add model complexity and latency analysis.
- [ ] Create reproducible dependency specifications.
- [ ] Develop an interactive image restoration interface.
- [ ] Explore lightweight deployment using ONNX.

---

## Attribution and Research Credits

This repository contains an imported ConvIR-based
image restoration implementation.

ConvIR and its associated architectural concepts
belong to their respective original researchers
and developers.

The GoPro dataset and any included pretrained
checkpoints remain subject to their respective
licenses and distribution terms.

The original source repository, research paper,
developer attribution and applicable license must
be retained and verified before redistribution.

The bundled project report should also be consulted
for original authorship and research references.

This repository does not claim original authorship
of the imported network architecture or checkpoint.

---

<div align="center">

### Learning to Recover Visual Information from Degraded Images

**Deep Learning · Computer Vision · Image Restoration ·
Adaptive Filtering · Frequency-Domain Learning**

</div>
