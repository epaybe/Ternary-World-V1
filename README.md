# Ternary-World-V1: Native 1.58-bit Causal Transformer World Model

[![Framework](https://img.shields.io/badge/Framework-PyTorch-ee4c2c?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![GPU Accelerated](https://img.shields.io/badge/Hardware-Nvidia%20A100%20%7C%20L4%20%7C%20T4-green?style=flat-square&logo=nvidia)](https://colab.research.google.com/)
[![Telemetry](https://img.shields.io/badge/Telemetry-Weights%20%26%20Biases-ffbe00?style=flat-square&logo=weightsandbiases)](https://wandb.ai/)

Ternary-World-V1 is an experimental machine learning project exploring the training of a **native 1.58-bit (ternary) world model from scratch**, without relying on floating-point (FP16/BF16) pre-training scaffolding. 

The architecture is a ~30M parameter causal Transformer optimized to autoregressively predict spatial physics and toroidal boundary wrapping on an infinite, synthetic Conway's Game of Life grid-world.

---

## 🧠 Philosophy: Why Native Ternary?

Standard neural networks rely on continuous, high-precision floating-point weights (like 16-bit or 32-bit sliders) to adjust connection strengths. This approach is energy-intensive, dense, and conceptually brittle.

Ternary models restrict all operational weights strictly to three states:

$$\mathbf{W} \in \{-1, 0, +1\}$$

This restricts connection information density to approximately $\log_2(3) \approx 1.58$ bits per parameter, driving two major breakthroughs:

1. **Topological Routing over Brittle Magnitude:** A ternary model cannot store knowledge in fragile, precise decimals. It is forced to learn **structural routing**—abstracting concepts into robust, highly redundant voting blocks of active ($+1$), inverted ($-1$), and dormant ($0$) pathways.
2. **Biological Convergence:** The human brain operates on under 20 watts because of hyper-sparsity (less than 10% of neurons active at once) and tri-state synapses. Ternary networks closely align with this biological paradigm.
3. **Connectionist-Symbolic Hybridization:** By locking weights into discrete integers, the continuous matrix operations translate into massive self-organizing Boolean logic circuits, bridging deep pattern-recognition with symbolic reasoning.

---

## 🛠️ Architecture Specification

The baseline control model (`baseline_model.py`) is structured using a "Precision Sandwich" design: the input projections and output heads operate at high precision (FP32/FP16) to process raw spatial representations, while the deep routing blocks utilize causal multi-head self-attention and Pre-LN normalization.

* **Grid Dimensions:** $16 \times 16$ (flattened to $256$ dimensions)
* **Model Dimension ($d_{\text{model}}$):** $512$
* **Attention Heads ($n_{\text{heads}}$):** $8$
* **Feedforward Dimension ($d_{\text{ff}}$):** $2048$
* **Transformer Layers:** $10$
* **Max Sequence Length ($T_{\text{max}}$):** $10$ consecutive frames
* **Total Parameters:** **31,736,064**

---

## ⚡ Infinite VRAM Toroidal Simulator

To prevent CPU data transfer bottlenecks, the training pipeline uses an optimized, GPU-resident cellular automata generator (`game_of_life.py`).

* **Vectorized Rules:** Evolves Conway's rules in parallel across batch streams using branchless PyTorch operators.
* **Toroidal Wraparound:** Applies circular 2D padding (`F.pad(..., mode='circular')`) coupled with a custom $3 \times 3$ center-zeroed neighbor kernel to calculate infinite wrapping dynamics seamlessly.
* **Performance:** Generates over **81,000+ sequences/second** (810,000+ frames/sec) directly in VRAM.

---

## 🚀 Google Colab Integration & Telemetry

The training loop (`train.py`) is built specifically for lightning-fast cloud execution on enterprise GPUs:

1. **High-Speed SSD Checkpoint Caching:**
   Google Drive mount paths (`/content/drive/MyDrive/...`) suffer from severe network latency. `train.py` automatically detects Colab and caches model checkpoints to the local `/content/checkpoints/` SSD first, copying them asynchronously to Google Drive at the end of each epoch to maximize GPU utilization.
2. **AMP (Automatic Mixed Precision):**
   Utilizes standard PyTorch autocasting (`torch.amp.autocast`) and dynamic scaling (`torch.amp.GradScaler`) to exploit Tensor Cores to their maximum potential.
3. **Scientific Vital Metrics:**
   Integrates `wandb` to monitor training loss, learning rate curves, and independent pixel accuracy. It tracks **overall accuracy, alive accuracy, and dead accuracy** separately to ensure the model doesn't cheat by predicting dead pixels everywhere.

---

## 💻 How to Run in Google Colab

An interactive notebook **`Ternary_World_Training.ipynb`** is pre-configured and saved inside this workspace. 

1. Double-click the file inside your synced Google Drive.
2. Select **"Open with Google Colab"** at the top.
3. Switch your runtime to **GPU (A100 or L4)**.
4. Execute the connection cells:
   ```python
   # Mount Google Drive
   from google.colab import drive
   drive.mount('/content/drive')

   # Navigate to workspace
   %cd "/content/drive/MyDrive/AI Projects/Ternary-World-V1"
   ```
5. Run the training script:
   ```python
   !python train.py --epochs 10 --steps_per_epoch 500 --batch_size 128 --buffer_size 4096 --use_wandb
   ```

---

## 🗺️ Project Roadmap

- [x] **Phase 1: Toroidal VRAM Data Generator** (Verified & Completed)
- [x] **Phase 2: FP16 Causal Transformer Baseline** (Verified & Completed)
- [x] **Phase 3: High-Speed AMP & Telemetry Training Loop** (Verified & Completed)
- [ ] **Phase 4: The Ternary Core Swap** (Implement Straight-Through Estimators (STE), Bimodal/Uniform Latent Weight Initializations, Dynamic threshold tracking, and weight clipping).
- [ ] **Phase 5: Evaluation & Quantization Comparison** (Track perplexities, alignment, and routing density).
