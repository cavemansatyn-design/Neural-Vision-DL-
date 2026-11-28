# NeuralVision
### Visual representation learning and computational efficiency research laboratory

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-orange) ![NumPy](https://img.shields.io/badge/NumPy-numerical%20computing-blue) ![Jupyter](https://img.shields.io/badge/Jupyter-single%20notebook-orange)

## Abstract
NeuralVision investigates architectural inductive biases, manual differentiation, optimization and computational efficiency in visual recognition. It combines NumPy reference implementations with six independently constructed PyTorch architectures, controlled CIFAR experiments, hardware-aware timing and reproducible exports. The distributed repository contains verified CPU correctness tests and synthetic microbenchmarks, but no claimed CIFAR accuracy or GPU speedup. Its goal is to expose how mathematical operations translate into practical computation rather than merely maximize a leaderboard score.

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook NeuralVision.ipynb
```

Use a fresh kernel and Run All. Install a compatible PyTorch/torchvision pair for your platform using the official PyTorch installation instructions before installing other requirements if CUDA support is needed. No API credentials are necessary. Do not download datasets manually unless your network requires a prepopulated torchvision cache.

**Colab:** upload the notebook, select a GPU runtime, enable internet, and run all cells. Existing compatible torch packages need not be reinstalled. **Kaggle:** import the notebook, enable internet and GPU acceleration in Settings, then run all cells. Store outputs in the working directory and download them after the run. **Local:** launch Jupyter from this repository; CPU and MPS are detected automatically. MPS support is best effort and has not been tested here.

### Execution modes
| Mode | Data | Epochs | Seeds | Purpose |
|---|---|---:|---|---|
| SMOKE | stratified 1,000 train / 500 validation CIFAR-10 | 1 | 42 | pipeline check |
| STANDARD | full CIFAR-10 training split | 25 | 42 | baseline and selected ablations |
| RESEARCH | CIFAR-10 and CIFAR-100 | 50 | 42, 123, 2026 | repeated baseline comparisons |

Set `NEURALVISION_MODE` before opening the kernel or edit the central configuration cell. Set `NEURALVISION_OFFLINE=1` for mathematical checks and synthetic timing without any downloads. Full research mode is computationally demanding. GPU timing, model accuracy and data download success depend on the execution environment.

## Research questions and design

| Research axis | Hypothesis / intervention | Measurement |
|---|---|---|
| Architectural bias | spatial weight sharing and residual learning may improve recognition relative to flattened inputs | validation and held-out accuracy |
| Optimization | optimizer update rules affect convergence | validation curves, wall time |
| Efficiency | vectorized operations may reduce interpreter overhead | median latency, throughput, numerical discrepancy |
| Data efficiency | architecture rankings may change with sample budget | stratified fractions, validation accuracy |
| Gradient propagation | identity paths may alter gradient magnitude | layerwise norms under shared initialization |
| Representations | learned embeddings may show class structure | PCA, silhouette |
| Robustness | increasing noise may degrade accuracy | shared deterministic perturbations |
| Trade-offs | no single architecture need dominate all objectives | accuracy–latency Pareto frontier |
| Attention | smaller patches increase sequence length | token count, timing, validation accuracy |
| Deployment | batching and inference contexts affect throughput | compute-only latency and throughput |

## Architecture and workflow

```mermaid
flowchart TD
 A[Official datasets] --> B[Stratified train and validation split]
 B --> C[Train-only normalization]
 C --> D[Six custom architectures]
 D --> E[Validation and checkpoint selection]
 E --> F[Predeclared held-out test evaluation]
 E --> G[Robustness and representation analysis]
 H[NumPy references] --> I[Correctness tests and microbenchmarks]
 F --> J[CSV JSON figures]
 G --> J
 I --> J
```

| Architecture | Building blocks | Research role |
|---|---|---|
| MLP | dense, GELU, dropout | non-spatial baseline |
| CNN | convolution, batch normalization, pooling | local spatial features |
| ResNet | 9 residual blocks, projection shortcuts | gradient flow |
| ViT | patch projection, class token, positional embedding, QKV, SDPA | global token interactions |
| MLP-Mixer | token MLP and channel MLP | attention-free mixing |
| Efficient CNN | depthwise, pointwise, inverted residual | lightweight computation |

```mermaid
flowchart LR
 X[Image] --> P[Patch projection] --> T[Tokens plus class and position] --> A[LayerNorm and attention] --> M[Residual MLP blocks] --> H[Class token head]
```

```mermaid
flowchart LR
 X[Input] --> C[Conv BN ReLU] --> B[Conv BN] --> S[Add] --> R[ReLU]
 X --> I[Identity or projection] --> S
```

```mermaid
flowchart LR
 X[Image] --> C[Conv blocks] --> P[Pooling] --> G[Global average pooling] --> H[Linear classifier]
```

```mermaid
flowchart LR
 X[Patch tokens] --> T[Token mixing plus residual] --> C[Channel mixing plus residual] --> G[Mean pooling] --> H[Classifier]
```

```mermaid
flowchart LR
 X[Input] --> E[Pointwise expansion] --> D[Depthwise spatial convolution] --> P[Pointwise projection] --> S[Optional identity addition]
```

## Mathematical foundations
- Cross-correlation: each output is the inner product of a kernel and a local input window. Convolution additionally flips the kernel. Output size is `floor((I + 2P - D(K-1) - 1)/S + 1)`.
- Dense backpropagation: for `Z = XW + b`, the weight gradient is `X.T @ dZ`; the input gradient is `dZ @ W.T`. Stable softmax subtracts the largest logit. Finite differences approximate derivatives by symmetric perturbations.
- Residual learning: `y = F(x) + x` adds a direct derivative path to the transformed path. Projection shortcuts handle dimensional changes.
- Attention: `softmax(QK.T / sqrt(d_k)) @ V`. With T tokens, explicit attention materializes a T-by-T matrix per head. Patch size changes T quadratically with image side length, but whole-network timing is not necessarily quadratic.
- AdamW: the adaptive gradient update uses bias-corrected first and second moments; weight decay acts directly on the parameters rather than being folded into those moments.
- Speedup: baseline median time divided by candidate median time. Throughput is processed images divided by elapsed time. MAC estimates count convolution and linear operations only, not complete model FLOPs.

## Data protocol
CIFAR-10 has 50,000 official training and 10,000 test RGB images, ten classes, and 32×32 resolution. CIFAR-100 has the same partition sizes and 100 classes. Fashion-MNIST provides 60,000 training and 10,000 test grayscale images of size 28×28; a subset of training images is used for educational NumPy training only. Torchvision automatically downloads and caches these datasets. The CIFAR training partition is split 90/10 with stratification; smoke mode further subsamples each partition. Channel normalization is fitted only to training samples. Training uses random crop and horizontal flip, while validation and test are deterministic. Split indices and normalization are exported. The official test set is never used to select checkpoints or tune hyperparameters. Dataset rights remain with their respective owners; consult [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) for source and terms.

## Performance methodology

```mermaid
flowchart LR
 A[Fixed inputs and weights] --> B[Warmup] --> C[Synchronized repeated timing] --> D[Median and P95] --> E[Numerical agreement and speedup]
```

| Technique | Mechanism | Limitation |
|---|---|---|
| Explicit loops | reference local dot products | interpreter overhead |
| Sliding windows and einsum | vectorized contractions | backend and stride dependent |
| im2col | matrix multiplication | larger temporary allocation |
| PyTorch conv2d | optimized backend | hardware and kernel dependent |
| SDPA | optimized attention dispatch | selected backend is not asserted |
| AMP | BF16 or scaled FP16 on CUDA | accuracy and speed must be measured |
| Channels-last | alternative physical memory layout | layout conversion costs |
| Fused AdamW | combines optimizer operations | CUDA and version support dependent |
| Accumulation | larger effective batch | not inherently faster |
| Warmup and cosine schedule | controlled learning-rate evolution | tuning budget matters |
| Inference mode | avoids autograd bookkeeping | inference only |

Timing uses high-resolution wall-clock measurements with warmups and device synchronization. Compute-only benchmarks exclude transfer of inputs. Reported GPU peak allocated and reserved memory refer to PyTorch's allocator. The im2col memory column is an estimate of its matrix storage, not process peak memory. Synthetic timing does not imply a measured training speedup. Deterministic execution may reduce maximum performance.

## Verified results included
# Measured research findings

Execution device: cpu. Mode: SMOKE. Offline: True.
Correctness tests: 14/14 passed.

## Convolution microbenchmark (synthetic inputs)
Largest observed speedup: 260.43× (torch_cpu, batch 2, channels 3, image 32, kernel 3); max absolute error 0. Timing is hardware- and shape-specific.
Real-data accuracy, training speedups, calibration and robustness remain unmeasured in this execution.
Advanced deployment, explainability and full statistical studies remain incomplete.
![Convolution scaling](figures/convolution_scaling.png)
![Attention scaling](figures/attention_scaling.png)
![Optimizer trajectories](figures/optimizer_trajectories.png)
![Gradient flow](figures/gradient_flow.png)

The convolution comparison measures equivalent cross-correlation outputs on synthetic arrays. The largest speedup is shape-specific and compares an optimized native CPU implementation with Python loops; it is not a claim about end-to-end neural network training. The optimizer figure is an ill-conditioned quadratic experiment. The gradient plot uses randomly initialized networks and synthetic inputs, not trained CIFAR models.

## Reproducibility and testing
All 14 offline tests passed in the included run. They cover stable softmax, manual dense gradients against finite differences and autograd, convolution backward gradients, max and average pooling, six optimizer update rules, attention equivalence and normalization, tiny synthetic overfitting, checkpoint round trip, and six architecture forward/backward checks. The notebook validates numerical equivalence in the convolution benchmark separately. Full real-data integration, training resume equivalence and CUDA execution have not been verified. Seed Python, NumPy, PyTorch and loader generators; epoch-specific seeds support boundary-level checkpoint resume. Config hashes distinguish experiment settings. Only load trusted local checkpoints. Hardware and configuration JSON files record the included run. Bitwise equality across devices and software versions is not guaranteed.

## Scope and remaining experiments
This is a functioning foundation and selected research experiments, not a complete implementation of every item in the original specification. Real-data runs, accuracy results and training ablation results remain pending. The notebook implements Gaussian-noise robustness, PCA/silhouette, basic calibration metrics, fixed-recipe comparisons, partial MAC estimates and selected training ablations. Not implemented: full corruption suite, Grad-CAM, occlusion and attention maps, t-SNE/linear probes, strong augmentation and MixUp/CutMix, parameter-matched comparisons, formal confidence intervals and paired tests, full error grids, reliability plots, full profiler traces, isolated/cumulative training speedup dashboard, compile experiments, activation checkpointing, TF32 experiments, quantization, ONNX, distillation, FFT convolution, and several expanded mathematical or ablation studies. The `profile`, `compile` and `quantize` configuration switches are reserved and currently do not execute those studies. The educational NumPy CNN uses one convolution block. CPU benchmarks and basic checks have been executed; no full dataset download was attempted because the delivery environment has no internet. Small images, limited training seeds, and hardware-dependent timing limit generalization.

## Repository structure

```text
NeuralVision-Deep-Learning-Research-Lab/
├── NeuralVision.ipynb   # all executable research code
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── results/            # measured CSVs, metadata, test report
├── figures/            # measured plots
└── checkpoints/        # locally generated; ignored by Git
```

## References
- LeCun et al., Gradient-Based Learning Applied to Document Recognition (1998).
- He et al., Deep Residual Learning for Image Recognition, CVPR 2016.
- Vaswani et al., Attention Is All You Need, NeurIPS 2017.
- Dosovitskiy et al., An Image Is Worth 16x16 Words, ICLR 2021.
- Tolstikhin et al., MLP-Mixer: An All-MLP Architecture for Vision, NeurIPS 2021.
- Howard et al., MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications (2017).
- Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks, CVPR 2018.
- Kingma and Ba, Adam: A Method for Stochastic Optimization, ICLR 2015.
- Loshchilov and Hutter, Decoupled Weight Decay Regularization, ICLR 2019; SGDR, ICLR 2017.
- Micikevicius et al., Mixed Precision Training, ICLR 2018.
- Dao et al., FlashAttention, NeurIPS 2022.
- Guo et al., On Calibration of Modern Neural Networks, ICML 2017.
- Krizhevsky, Learning Multiple Layers of Features from Tiny Images (2009).

Bibliographic entries are supplied as foundational reading; live link verification was unavailable during packaging.

## License
MIT for original project code. Third-party libraries and datasets retain their own licenses. No organizational affiliation is implied.
