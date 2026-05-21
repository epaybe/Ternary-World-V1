# Google Colab Execution Guide: Ternary-World-V1

This guide explains how to connect your Google Colab Pro environment to this directory on your Google Drive and execute the high-speed GPU-resident training scripts with zero copy-pasting.

---

## Step 1: Set Up Your Google Colab Runtime
1. Open a new Google Colab notebook ([colab.research.google.com](https://colab.research.google.com)).
2. Go to **Runtime > Change runtime type** in the top menu.
3. Select **GPU** as the hardware accelerator (Choose **A100 GPU** or **L4 GPU** for optimal speed, though a standard **T4 GPU** will work).
4. Click **Save**.

---

## Step 2: Run the Initialization Cell
Copy and run the following cell in your Colab notebook to mount your Google Drive and navigate directly to your synced workspace:

```python
# 1. Mount your Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. Navigate directly to your synced Ternary-World-V1 project directory
%cd "/content/drive/MyDrive/AI Projects/Ternary-World-V1"

# 3. Verify files are present and sync is successful
!ls -la

# 4. Check active GPU acceleration
!nvidia-smi
```

---

## Step 3: Install Dependencies (Optional)
If you wish to log your training runs visually via **Weights & Biases (wandb)**, install it in Colab:

```python
!pip install wandb
```

---

## Step 4: Execute the Training Run
Run the high-speed GPU training script. Because we subclassed PyTorch's `IterableDataset` and vectorized Conway's Game of Life on-device via 2D convolutions, the training pipeline runs entirely in VRAM with **zero I/O bottlenecks**:

### Option A: Run with Weights & Biases Telemetry (Recommended)
This logs real-time graphs for training loss, pixel accuracy, alive-cell vs. dead-cell accuracy, learning rate curves, and hardware epoch times:

```python
!python train.py --epochs 10 --steps_per_epoch 500 --batch_size 128 --buffer_size 4096 --use_wandb --drive_dir "/content/drive/MyDrive/AI Projects/Ternary-World-V1"
```
*(When prompted, copy-paste your Weights & Biases API key into Colab to log).*

### Option B: Standard Local Logging (No WandB Account Needed)
If you want to train and save checkpoints immediately without setting up a logging account:

```python
!python train.py --epochs 10 --steps_per_epoch 500 --batch_size 128 --buffer_size 4096 --drive_dir "/content/drive/MyDrive/AI Projects/Ternary-World-V1"
```

---

## Premium Architecture Features Built-In
Our `train.py` contains custom engineering built specifically for high-speed Google Colab execution:

1. **High-Speed SSD Checkpoint Caching:**
   * Writing massive model checkpoints directly to a mounted Google Drive (`/content/drive/MyDrive/...`) introduces severe network latency that stalls GPU computation.
   * `train.py` automatically detects Colab, saves the checkpoints to the high-speed local disk `/content/checkpoints/` first, and then copies them to your Google Drive asynchronously at the end of each epoch using `shutil.copy2`.
2. **Scientific Vital Metrics:**
   * Tracks **Val Acc** (overall pixel accuracy).
   * Tracks **Alive Accuracy** and **Dead Accuracy** independently. Because sparse grids are mostly dead, models can "cheat" and get 80% accuracy by predicting 0 everywhere. Independent tracking guarantees we prove the model is actually learning the physics of Conway's rules.
3. **Automatic AMP (Automatic Mixed Precision):**
   * Uses PyTorch's `torch.cuda.amp` to accelerate linear algebra ops while preserving gradient scaling dynamics.
