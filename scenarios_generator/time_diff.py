"""
Time Diff model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from einops import rearrange
from dataclasses import dataclass
from tqdm import trange, tqdm
from torch.utils.data import DataLoader, TensorDataset


class NoiseScheduler:
    def __init__(
        self,
        num_steps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "cosine",
        device: str = "cuda",
    ):
        self.num_steps = num_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.device = torch.device(device)
        self.schedule = schedule

        # Validate schedule
        if schedule not in ["linear", "cosine"]:
            raise ValueError(
                f"Unknown schedule: {schedule}. Choose 'linear' or 'cosine'"
            )

        # Initialize beta schedule
        if schedule == "linear":
            self.betas = torch.linspace(
                beta_start, beta_end, num_steps, device=self.device
            )
        else:  # cosine
            self.betas = self._cosine_beta_schedule(num_steps, s=0.008)

        # Precompute diffusion parameters
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def _cosine_beta_schedule(self, num_steps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule as proposed in https://arxiv.org/abs/2102.09672"""
        steps = num_steps + 1
        x = torch.linspace(0, num_steps, steps, device=self.device)
        alphas_cumprod = torch.cos(((x / num_steps) + s) / (1 + s) * (np.pi / 2)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]  # Normalize to start at 1
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 1e-6, 0.999)  # Ensure numerical stability

    def add_noise(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion process: q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x_0, device=self.device)

        # Move tensors to correct device if needed
        x_0 = x_0.to(self.device)
        t = t.to(self.device)
        noise = noise.to(self.device)

        # Get the right shape for broadcasting
        sqrt_alpha_bar = self._gather(self.sqrt_alpha_bars, t, x_0.shape)
        sqrt_one_minus_alpha_bar = self._gather(
            self.sqrt_one_minus_alpha_bars, t, x_0.shape
        )

        # Combine with noise
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
        return x_t, noise

    def step(
        self, model_output: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Reverse diffusion step: p(x_{t-1} | x_t)"""
        # Ensure tensors are on correct device
        model_output = model_output.to(self.device)
        x_t = x_t.to(self.device)
        t = t.to(self.device)

        # Gather parameters for the current timestep
        alpha_t = self._gather(self.alphas, t, x_t.shape)
        alpha_bar_t = self._gather(self.alpha_bars, t, x_t.shape)
        beta_t = self._gather(self.betas, t, x_t.shape)

        # Predict x_0 and add noise if not last step
        pred_noise = model_output
        eps = 1e-6
        x_0_pred = (
            x_t - torch.sqrt(1.0 - alpha_bar_t + eps) * pred_noise
        ) / torch.sqrt(alpha_bar_t + eps)

        # Clamp predicted x_0 to avoid extreme values
        x_0_pred = torch.clamp(x_0_pred, -10.0, 10.0)  # Adjust bounds as needed
        if t.min() > 0:  # Add noise if not last step
            noise = torch.randn_like(x_t, device=self.device)
            x_prev = torch.sqrt(alpha_t) * x_0_pred + torch.sqrt(beta_t) * noise
        else:
            x_prev = x_0_pred  # No noise for final step

        return x_prev

    def _gather(
        self, values: torch.Tensor, t: torch.Tensor, broadcast_shape: tuple
    ) -> torch.Tensor:
        """Utility to gather and reshape diffusion parameters for broadcasting"""
        # Gather values at timestep t
        values = values.to(self.device)[t]

        # Reshape for broadcasting (adds dummy dimensions for channels and spatial dims)
        while len(values.shape) < len(broadcast_shape):
            values = values.unsqueeze(-1)

        return values


class TransformerTimeDiff(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.seq_len = config.seq_len
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim)
        )

        # Positional embeddings (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, self.seq_len, self.hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)  # Initialize with small values

        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
            activation=nn.GELU(),  # Better than default ReLU
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=config.num_layers
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.input_dim),
            nn.Hardtanh(min_val=-1.0, max_val=1.0),  # Ensures outputs are in [-1, 1]
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, channels, seq_len)
            t: Timestep tensor of shape (batch_size,)
        Returns:
            Output tensor of same shape as input
        """
        batch_size, channels, seq_len = x.shape

        # Rearrange and project input
        x = rearrange(x, "b c l -> b l c")
        x = self.input_proj(x)

        # Add positional embeddings
        x = x + self.pos_embed

        # Add time embeddings (broadcasted across sequence)
        t_embed = self.time_embed(t.unsqueeze(-1).float())  # (batch_size, hidden_dim)
        x = x + t_embed.unsqueeze(1)  # Add to each position

        # Transformer processing
        x = self.transformer(x)

        # Project back to input dimension
        x = self.out_proj(x)

        return rearrange(x, "b l c -> b c l")


def train(model, dataloader, scheduler, config, device="cuda"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), fused=True, lr=config.lr)

    for epoch in trange(config.epochs, desc="Training epochs"):
        for batch in dataloader:
            x_0 = batch[0].float().to(device)
            B = x_0.shape[0]

            # Normalize input (critical!)
            x_0 = (x_0 - x_0.min()) / (x_0.max() - x_0.min() + 1e-6)
            x_0 = 2 * x_0 - 1  # [-1, 1]

            t = torch.randint(0, config.num_steps, (B,), device=device)
            x_t, noise = scheduler.add_noise(x_0, t)

            pred_noise = model(x_t, t)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Debug logging
            if torch.isnan(loss).any():
                print("NaN detected in loss! Terminating.")
                break

        print(f"\nEpoch {epoch}, Loss: {loss.item():.4f}")

def create_sequences(data, seq_length):
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i:i+seq_length])
    return np.array(sequences)

@torch.no_grad()
def sample(model, scheduler, config, num_samples=1, device="cuda"):
    model.eval()
    x_t = torch.randn((num_samples, config.input_dim, config.seq_len), device=device)

    for t in reversed(range(config.num_steps)):
        t_tensor = torch.full((num_samples,), t, device=device)
        pred_noise = model(x_t, t_tensor)
        x_t = scheduler.step(pred_noise, x_t, t_tensor)

    return x_t
