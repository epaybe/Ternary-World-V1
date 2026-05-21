import time
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

class GameOfLifeDataset(IterableDataset):
    """
    A highly optimized, infinite synthetic data generator for Conway's Game of Life.
    Subclasses torch.utils.data.IterableDataset and generates all data entirely on the GPU
    (or fallbacks to CPU) using 2D convolutions to simulate toroidal dynamics in parallel.
    
    To avoid CUDA kernel launch overhead and Python iteration bottlenecks, this dataset
    generates a large batch of sequences in parallel, caches them in an on-device VRAM buffer,
    and yields from this buffer.
    """
    def __init__(self, sequence_length=10, grid_size=16, buffer_size=1024, device='cuda'):
        super().__init__()
        self.sequence_length = sequence_length
        self.grid_size = grid_size
        self.buffer_size = buffer_size
        
        # Safe device selection: fallback to CPU if CUDA is not available
        if device == 'cuda' and not torch.cuda.is_available():
            print("[Warning] CUDA is requested but not available. Falling back to CPU.")
            self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
            
        # Static kernel to sum neighbors (3x3 with center 0, edges 1)
        # Shape: (1, 1, 3, 3) for F.conv2d on single-channel grids
        self.kernel = torch.tensor([[[
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0]
        ]]], dtype=torch.float32, device=self.device)

    def _generate_buffer(self):
        """
        Generates a buffer of Game of Life sequences of shape:
        (buffer_size, sequence_length, grid_size * grid_size)
        completely vectorized on the target device.
        """
        # Randomize target live cell probabilities between 20% and 30% for each sequence
        # to ensure dynamic and diverse Game of Life patterns.
        # Shape: (buffer_size, 1, 1, 1)
        probs = torch.rand(self.buffer_size, 1, 1, 1, device=self.device) * 0.1 + 0.2
        
        # Initialize binary grid state
        # Shape: (buffer_size, 1, grid_size, grid_size)
        x = (torch.rand(self.buffer_size, 1, self.grid_size, self.grid_size, device=self.device) < probs).float()
        
        # Pre-allocate contiguous state history buffer tensor
        # Shape: (sequence_length, buffer_size, grid_size, grid_size)
        history = torch.empty(
            (self.sequence_length, self.buffer_size, self.grid_size, self.grid_size),
            dtype=torch.float32,
            device=self.device
        )
        
        # Record initial frame
        history[0] = x.squeeze(1)
        
        # Evolve the Conway's Game of Life rule for (sequence_length - 1) steps
        for t in range(1, self.sequence_length):
            # 1. Circular padding to handle toroidal (wraparound) boundary conditions
            padded = F.pad(x, (1, 1, 1, 1), mode='circular')
            
            # 2. Count neighbors in parallel using F.conv2d
            neighbors = F.conv2d(padded, self.kernel, padding=0)
            
            # 3. Apply Conway's Game of Life update rules:
            # - Survives if cell is currently alive and has exactly 2 or 3 neighbors
            # - Born if cell is currently dead and has exactly 3 neighbors
            # Optimized boolean expression: next_state = (neighbors == 3) or (x == 1 and neighbors == 2)
            x = ((neighbors == 3.0) | ((x == 1.0) & (neighbors == 2.0))).float()
            
            # Record state
            history[t] = x.squeeze(1)
            
        # Reshape and return buffer: (buffer_size, sequence_length, grid_size * grid_size)
        # Permute (sequence_length, buffer_size, grid_size, grid_size) -> (buffer_size, sequence_length, grid_size, grid_size)
        # then flatten grid dimensions to 256.
        buffer = history.permute(1, 0, 2, 3).reshape(self.buffer_size, self.sequence_length, -1)
        return buffer

    def __iter__(self):
        """
        Infinite generator yielding individual sequences of shape (sequence_length, grid_size * grid_size)
        """
        while True:
            # Generate the next block of sequences in parallel on the GPU
            buffer = self._generate_buffer()
            # Yield from our on-device VRAM buffer
            for i in range(self.buffer_size):
                yield buffer[i]

def get_dataloader(batch_size=64, sequence_length=10, grid_size=16, buffer_size=1024, device='cuda', num_workers=0):
    """
    Returns a functional PyTorch DataLoader wrapping the GameOfLifeDataset.
    
    NOTE: Because data generation runs entirely on the GPU, setting num_workers=0 is optimal.
    Multi-process workers (num_workers > 0) are not compatible with CUDA tensors and incur
    needless CPU serialization penalties.
    """
    if num_workers > 0 and device == 'cuda':
        print("[Warning] num_workers > 0 is not recommended when device='cuda'. "
              "Defaulting to num_workers=0 to avoid CUDA multiprocessing exceptions.")
        num_workers = 0
        
    dataset = GameOfLifeDataset(
        sequence_length=sequence_length,
        grid_size=grid_size,
        buffer_size=buffer_size,
        device=device
    )
    
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

if __name__ == '__main__':
    print("=" * 60)
    print("Conway's Game of Life Synthetic Data Generator Benchmarking")
    print("=" * 60)
    
    # Configure hyper-parameters
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 128
    sequence_length = 10
    grid_size = 16
    buffer_size = 4096  # Pre-generate 4,096 sequences in a single CUDA batch pass
    
    print(f"Device:            {device}")
    print(f"Batch size:        {batch_size}")
    print(f"Sequence length:   {sequence_length}")
    print(f"Grid size:         {grid_size}x{grid_size} (flattened to {grid_size * grid_size})")
    print(f"VRAM Buffer size:  {buffer_size} sequences")
    print("-" * 60)
    
    # Instantiate dataset and dataloader
    dataloader = get_dataloader(
        batch_size=batch_size,
        sequence_length=sequence_length,
        grid_size=grid_size,
        buffer_size=buffer_size,
        device=device
    )
    
    # 1. Warm-up step to compile/initialize PyTorch CUDA kernels
    print("Warming up CUDA kernel caches...")
    iterator = iter(dataloader)
    warmup_batch = next(iterator)
    if device == 'cuda':
        torch.cuda.synchronize()
    print(f"Warm-up complete. Batch shape: {warmup_batch.shape} on {warmup_batch.device}")
    
    # Assert correctness
    assert warmup_batch.shape == (batch_size, sequence_length, grid_size * grid_size), \
        f"Unexpected batch shape: {warmup_batch.shape}"
    
    assert torch.all((warmup_batch == 0.0) | (warmup_batch == 1.0)), \
        "Values must be purely binary (0.0 or 1.0)."
        
    # Calculate density on initial frame (index 0)
    initial_density = warmup_batch[:, 0, :].mean().item()
    print(f"Initial frame density check: {initial_density:.2%} (Target: 20.0% to 30.0%)")
    assert 0.18 <= initial_density <= 0.32, \
        f"Initial density {initial_density:.2%} deviates too far from 20-30%."
    print("Correctness checks: PASS")
    print("-" * 60)
    
    # 2. Benchmark throughput over multiple batches
    num_batches_to_test = 500
    print(f"Benchmarking throughput over {num_batches_to_test} batches...")
    
    start_time = time.perf_counter()
    
    # Generate batches
    for _ in range(num_batches_to_test):
        batch = next(iterator)
        
    if device == 'cuda':
        torch.cuda.synchronize()
        
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    
    total_sequences = batch_size * num_batches_to_test
    total_frames = total_sequences * sequence_length
    throughput_seq = total_sequences / elapsed_time
    throughput_frames = total_frames / elapsed_time
    avg_batch_time_ms = (elapsed_time / num_batches_to_test) * 1000
    
    print(f"Completed in:      {elapsed_time:.4f} seconds")
    print(f"Avg Batch Time:    {avg_batch_time_ms:.3f} ms")
    print(f"Throughput:        {throughput_seq:.2f} sequences / sec")
    print(f"Throughput:        {throughput_frames:.2f} grid-frames / sec")
    print("=" * 60)
