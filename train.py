import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

# Import our custom components
try:
    from game_of_life import get_dataloader
    from baseline_model import get_baseline_model
except ImportError:
    # If executed from outside the directory, add current path to system path
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from game_of_life import get_dataloader
    from baseline_model import get_baseline_model

# Try importing wandb for telemetry tracking
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

def detect_google_colab():
    """
    Detects if the script is running inside a Google Colab environment.
    """
    try:
        import google.colab
        return True
    except ImportError:
        return False

def setup_directories(args):
    """
    Sets up fast local directories for checkpoints and logs during Colab execution
    to prevent slow Google Drive I/O operations from bottlenecking training.
    """
    is_colab = detect_google_colab()
    
    if is_colab:
        print("[System] Google Colab Environment Detected.")
        # Auto-mount Google Drive if the target path is on GDrive
        if "MyDrive" in args.drive_dir:
            print("[System] Mounting Google Drive...")
            try:
                from google.colab import drive
                drive.mount('/content/drive')
            except Exception as e:
                print(f"[Warning] Failed to mount Google Drive: {e}")
        
        # Use fast local /content directory for active checkpoint saving
        args.save_dir = "/content/checkpoints"
        args.log_dir = "/content/logs"
        print(f"[System] Direct high-speed VRAM/SSD caching: {args.save_dir}")
    else:
        print("[System] Local/Standard Environment Detected.")
        args.save_dir = os.path.join(args.drive_dir, "checkpoints")
        args.log_dir = os.path.join(args.drive_dir, "logs")
        print(f"[System] Local saving paths configured: {args.save_dir}")
        
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

def train_epoch(model, dataloader, optimizer, loss_fn, device, steps_per_epoch, scaler=None, use_amp=False):
    """
    Trains the model for one epoch (a fixed number of steps) using AMP if enabled.
    """
    model.train()
    total_loss = 0.0
    correct_pixels = 0
    total_pixels = 0
    
    start_time = time.perf_counter()
    iterator = iter(dataloader)
    
    for step in range(steps_per_epoch):
        # 1. Fetch batch
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)
            
        # Ensure batch is on the correct device (our generator handles GPU natively, but safe check)
        batch = batch.to(device)
        
        # 2. Slice sequence for autoregressive Next-Frame Prediction
        # Inputs: frames 0 to T-2 (indices 0 to 8) -> shape (B, 9, 256)
        # Targets: frames 1 to T-1 (indices 1 to 9) -> shape (B, 9, 256)
        inputs = batch[:, :-1, :]
        targets = batch[:, 1:, :]
        
        # 3. Forward Pass under AMP autocast if enabled
        optimizer.zero_grad()
        
        if use_amp:
            autocast_ctx = torch.amp.autocast(device_type='cuda', dtype=torch.float16)
        else:
            class NullContext:
                def __enter__(self): pass
                def __exit__(self, *args): pass
            autocast_ctx = NullContext()
            
        with autocast_ctx:
            logits = model(inputs)
            # 4. Calculate BCE loss with logits (safe & stable for binary grid cells)
            loss = loss_fn(logits, targets)
            
        # 5. Backward Pass + Optimization Step using dynamic scaler
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # 6. Telemetry calculations
        total_loss += loss.item()
        
        # Calculate pixel accuracy (sigmoided predictions thresholded at 0.5)
        with torch.no_grad():
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct_pixels += (preds == targets).sum().item()
            total_pixels += targets.numel()
            
    avg_loss = total_loss / steps_per_epoch
    accuracy = correct_pixels / total_pixels
    elapsed = time.perf_counter() - start_time
    
    return avg_loss, accuracy, elapsed

def validate_one_step(model, dataloader, loss_fn, device):
    """
    Performs a simple validation check to evaluate predictive performance.
    """
    model.eval()
    iterator = iter(dataloader)
    batch = next(iterator).to(device)
    
    inputs = batch[:, :-1, :]
    targets = batch[:, 1:, :]
    
    with torch.no_grad():
        logits = model(inputs)
        loss = loss_fn(logits, targets)
        preds = (torch.sigmoid(logits) > 0.5).float()
        
        # Multi-metrics
        pixel_acc = (preds == targets).float().mean().item()
        
        # Active (alive) pixel accuracy specifically
        alive_mask = (targets == 1.0)
        if alive_mask.sum() > 0:
            alive_acc = (preds[alive_mask] == targets[alive_mask]).float().mean().item()
        else:
            alive_acc = 1.0
            
        # Dead pixel accuracy specifically
        dead_mask = (targets == 0.0)
        if dead_mask.sum() > 0:
            dead_acc = (preds[dead_mask] == targets[dead_mask]).float().mean().item()
        else:
            dead_acc = 1.0
            
    return loss.item(), pixel_acc, alive_acc, dead_acc

def main():
    parser = argparse.ArgumentParser(description="Ternary-World-V1: FP16 Baseline Training & Telemetry Pipeline")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--steps_per_epoch", type=int, default=500, help="Number of gradient steps per epoch")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Target device")
    parser.add_argument("--buffer_size", type=int, default=4096, help="On-device VRAM synthetic data generator buffer size")
    parser.add_argument("--drive_dir", type=str, default=".", help="Base Google Drive or workspace sync directory")
    parser.add_argument("--use_wandb", action="store_true", default=False, help="Enable Weights & Biases logging")
    parser.add_argument("--project_name", type=str, default="Ternary-World-V1-Baseline", help="Wandb project name")
    
    args = parser.parse_args()
    
    # 1. Setup save locations and Colab specific path configurations
    setup_directories(args)
    device = torch.device(args.device)
    print(f"[Config] Running on target device: {device}")
    
    # 2. Initialize Telemetry Tracker (WandB)
    wandb_enabled = args.use_wandb and WANDB_AVAILABLE
    if wandb_enabled:
        wandb.init(
            project=args.project_name,
            config={
                "epochs": args.epochs,
                "steps_per_epoch": args.steps_per_epoch,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "device": str(device),
                "model_parameters": 31700000, # Approximate baseline size
                "is_colab": detect_google_colab()
            }
        )
        print("[Telemetry] Weights & Biases initialized.")
    else:
        if args.use_wandb and not WANDB_AVAILABLE:
            print("[Warning] wandb package not installed. Continuing with local logging.")
        else:
            print("[Telemetry] WandB logging disabled. Using standard terminal logging.")

    # 3. Instantiate GPU-resident Infinite Data Generator
    print("[Pipeline] Launching VRAM-resident Conway's Game of Life synthetic generator...")
    dataloader = get_dataloader(
        batch_size=args.batch_size,
        sequence_length=10,
        grid_size=16,
        buffer_size=args.buffer_size,
        device=args.device,
        num_workers=0
    )
    
    # 4. Instantiate FP16 Baseline World Model
    print("[Model] Constructing ~30M Parameter Causal Transformer Model...")
    model = get_baseline_model().to(device)
    
    # Check if half-precision (FP16) training is requested
    # We keep weights in FP32 for accumulation stability and use standard PyTorch autocast in CUDA
    use_amp = (device.type == 'cuda')
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    # 5. Optimizer and Loss Function
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    
    # Cosine learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    print("-" * 60)
    print(f"Beginning FP16 Baseline training cycle ({args.epochs} epochs)...")
    print("-" * 60)
    
    best_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # Epoch training pass
        epoch_loss, epoch_acc, duration = train_epoch(
            model, dataloader, optimizer, loss_fn, device, args.steps_per_epoch,
            scaler=scaler, use_amp=use_amp
        )
        
        # Validation evaluation pass
        val_loss, val_acc, val_alive_acc, val_dead_acc = validate_one_step(
            model, dataloader, loss_fn, device
        )
        
        # Step learning rate schedule
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        
        # Log to stdout
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Loss: {epoch_loss:.5f} | Val Loss: {val_loss:.5f} | "
            f"Val Acc: {val_acc:.2%} (Alive: {val_alive_acc:.2%}, Dead: {val_dead_acc:.2%}) | "
            f"LR: {current_lr:.1e} | Epoch Time: {duration:.2f}s"
        )
        
        # Log to wandb
        if wandb_enabled:
            wandb.log({
                "epoch": epoch,
                "train_loss": epoch_loss,
                "train_accuracy": epoch_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_alive_accuracy": val_alive_acc,
                "val_dead_accuracy": val_dead_acc,
                "learning_rate": current_lr,
                "epoch_duration_seconds": duration
            })
            
        # Checkpoint Saving Logic
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'val_accuracy': val_acc
        }
        
        # Always save the latest model
        latest_path = os.path.join(args.save_dir, "baseline_latest.pt")
        torch.save(checkpoint, latest_path)
        
        # Save the best model
        if val_loss < best_loss:
            best_loss = val_loss
            best_path = os.path.join(args.save_dir, "baseline_best.pt")
            torch.save(checkpoint, best_path)
            print(f" --> New best model checkpoint saved! Val Loss improved to: {best_loss:.5f}")
            
        # Fast Google Colab I/O Synchronization
        # If in Colab, backup checkpoints to mounted Google Drive at the end of every epoch
        if detect_google_colab() and "MyDrive" in args.drive_dir:
            gdrive_checkpoint_dir = os.path.join(args.drive_dir, "checkpoints")
            os.makedirs(gdrive_checkpoint_dir, exist_ok=True)
            
            import shutil
            try:
                # Copy fast local /content/checkpoints to mounted Google Drive
                shutil.copy2(latest_path, os.path.join(gdrive_checkpoint_dir, "baseline_latest.pt"))
                if val_loss == best_loss:
                    shutil.copy2(best_path, os.path.join(gdrive_checkpoint_dir, "baseline_best.pt"))
                print(f" --> Sync complete: Checkpoints copied to Google Drive successfully.")
            except Exception as e:
                print(f"[Warning] Failed syncing checkpoints to Google Drive: {e}")
                
    if wandb_enabled:
        wandb.finish()
        
    print("=" * 60)
    print("Baseline Training Run Complete!")
    print("=" * 60)

if __name__ == '__main__':
    main()
