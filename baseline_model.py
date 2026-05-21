import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm) - LLaMA-style.
    Applies Sub-Layer Normalization (SubLN) routing directly ahead of layers
    to protect weight variance and prevent representation collapse.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class CausalSelfAttention(nn.Module):
    """
    Custom Causal Multi-Head Self-Attention.
    Implemented from scratch without opaque black-box PyTorch modules to ensure 
    transparent weight routing, preparing for direct TernaryLinear swap-ins.
    """
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Q, K, V linear projections (standard precision, no bias)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Out projection
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Causal mask register buffer (tril mask)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        
        # Project and split heads: (B, T, C) -> (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / (self.head_dim ** 0.5))
        
        # Causal masking (prevent attending to future frames)
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax and attention head aggregation
        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, v) # (B, n_heads, T, head_dim)
        
        # Re-assemble heads: (B, n_heads, T, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        return self.out_proj(out)

class FeedForward(nn.Module):
    """
    Standard Feed-Forward Network (FFN) block.
    Maps d_model -> d_ff -> d_model using a non-linear GELU activation.
    """
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.act(self.w1(x)))

class TransformerBlock(nn.Module):
    """
    Single Transformer Layer.
    Uses Pre-LN RMSNorm routing combining Causal Self-Attention and FFN blocks.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal Self-Attention + Residual connection
        x = x + self.attn(self.attn_norm(x))
        # Feed-Forward Network + Residual connection
        x = x + self.ffn(self.ffn_norm(x))
        return x

class BaselineWorldModel(nn.Module):
    """
    ~30M Parameter FP16 Causal GPT-style World Model Baseline.
    
    Adheres strictly to the 'Precision Sandwich' design:
    - Input Embedding Projection: Standard precision FP32/FP16 nn.Linear projection.
    - Deep Blocks: Standard causal Attention and Feed-Forward layers using Pre-LN RMSNorm.
    - Output Head Projection: Standard precision FP32/FP16 nn.Linear prediction head.
    
    Predicts the next grid state (flattened 256) auto-regressively.
    """
    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 10,
        n_heads: int = 8,
        d_ff: int = 2048,
        max_seq_len: int = 10,
        grid_dim: int = 256
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        
        # 1. Input sandwich boundary layer (Standard Linear)
        self.input_projection = nn.Linear(grid_dim, d_model)
        
        # Learned positional embeddings
        self.pos_embedding = nn.Parameter(torch.zeros(max_seq_len, d_model))
        
        # 2. Deep Transformer Blocks (to be swapped with Ternary blocks in Phase 4)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, max_seq_len)
            for _ in range(n_layers)
        ])
        
        # Final block norm
        self.ln_f = RMSNorm(d_model)
        
        # 3. Output sandwich boundary layer (Standard Linear output head)
        self.output_projection = nn.Linear(d_model, grid_dim)
        
        self._init_weights()

    def _init_weights(self):
        # Positional embedding and linear layer initialization
        nn.init.normal_(self.pos_embedding, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (B, T, grid_dim)
        B, T, D = x.shape
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds maximum supported {self.max_seq_len}"
        
        # Boundary Projection
        h = self.input_projection(x) # (B, T, d_model)
        
        # Add Positional Embeddings
        h = h + self.pos_embedding[:T, :]
        
        # Core deep layers pass
        for block in self.blocks:
            h = block(h)
            
        # Final normalization and output head projection
        h = self.ln_f(h)
        logits = self.output_projection(h) # (B, T, grid_dim)
        
        return logits

def get_baseline_model() -> BaselineWorldModel:
    """
    Helper function to instantiate the exact ~30M parameter baseline model configurations.
    """
    return BaselineWorldModel(
        d_model=512,
        n_layers=10,
        n_heads=8,
        d_ff=2048,
        max_seq_len=10,
        grid_dim=256
    )

if __name__ == "__main__":
    print("=" * 60)
    print("Phase 2: FP16 Baseline Model Architectural Validation")
    print("=" * 60)
    
    # 1. Instantiate the Baseline model
    model = get_baseline_model()
    print("Model successfully instantiated!")
    
    # 2. Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters:      {total_params:,} (~{total_params/1e6:.2f}M)")
    print(f"Trainable Parameters:  {trainable_params:,}")
    
    # Validate parameter size matches ~30M boundary (+/- 10%)
    assert 27_000_000 <= total_params <= 33_000_000, \
        f"Parameter size {total_params:,} is outside the ~30M (+/-10%) target range!"
    print("Parameter target size check: PASS")
    print("-" * 60)
    
    # 3. Shape and Forward propagation test
    batch_size = 16
    sequence_length = 10
    grid_dim = 256
    
    # Generate dummy input sequence (B, T, 256)
    dummy_input = torch.randn(batch_size, sequence_length, grid_dim)
    print(f"Input Shape:  {dummy_input.shape}")
    
    # Run forward pass
    start_time = time.perf_counter()
    output = model(dummy_input)
    elapsed = time.perf_counter() - start_time
    print(f"Output Shape: {output.shape}")
    print(f"Forward Pass latency: {elapsed * 1000:.2f} ms")
    
    # Validate dimensions
    assert output.shape == (batch_size, sequence_length, grid_dim), \
        f"Unexpected output shape: {output.shape}"
    print("Forward pass shape preservation: PASS")
    print("-" * 60)
    
    # 4. Backward propagation and gradient flow test
    print("Running backpropagation validation...")
    loss_fn = nn.MSELoss()
    target = torch.randn(batch_size, sequence_length, grid_dim)
    
    # Forward pass + Loss
    preds = model(dummy_input)
    loss = loss_fn(preds, target)
    
    # Zero gradients, backward pass
    model.zero_grad()
    loss.backward()
    
    # Verify gradient flow to crucial layers
    grad_ok = True
    # Check input projection
    if model.input_projection.weight.grad is None or torch.all(model.input_projection.weight.grad == 0):
        print("[Error] Input projection layer did not receive gradients!")
        grad_ok = False
        
    # Check deep layer (block 5 attention query weight)
    middle_block = model.blocks[5].attn.q_proj.weight
    if middle_block.grad is None or torch.all(middle_block.grad == 0):
        print("[Error] Middle TransformerBlock (block 5) did not receive gradients!")
        grad_ok = False
        
    # Check output projection
    if model.output_projection.weight.grad is None or torch.all(model.output_projection.weight.grad == 0):
        print("[Error] Output projection head did not receive gradients!")
        grad_ok = False
        
    assert grad_ok, "Backward pass failed: gradients collapsed or failed to propagate!"
    print("Backward pass & Gradient Flow check: PASS")
    print("=" * 60)
