from dataclasses import dataclass, field

import torch


@dataclass
class Config:
    dataset: str = "nroggendorff/picorpus"
    num_examples: int = 80000
    val_fraction: float = 0.05
    vocabulary_examples: int = 20000
    minimum_word_count: int = 5

    dim: int = 256
    num_heads: int = 8
    num_blocks: int = 8
    num_cluster_blocks: int = 4
    num_fine_blocks: int = 8
    num_prior_blocks: int = 20
    prior_dim: int = 384
    latent_dim: int = 64
    level_lens: list[int] = field(default_factory=lambda: [128, 32, 8])
    decode_len: int = 192
    alignment: str = "fixed"
    ordering_tau: float | None = None
    value_free: bool = False

    seed: int = 0
    batch_size: int = 32
    ae_epochs: int = 24
    prior_epochs: int = 24
    warmup_steps: int = 500
    ae_lr: float = 6e-4
    prior_lr: float = 3e-4
    weight_decay: float = 1e-2
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    min_lr_ratio: float = 0.1

    kl_weight: float = 1e-1
    kl_warmup: float = 0.3
    free_bits: float = 0.05
    decoder_noise: float = 0.6
    noise_warmup: float = 0.33
    ctc_warmup: float = 0.15
    context_dropout: float = 0.1

    sampler_steps: int = 24
    guidance: float = 1.5
    temperature: float = 0.0

    ae_checkpoint: str = "ae.pt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype: torch.dtype = torch.bfloat16

    @property
    def hidden(self) -> int:
        return self.dim * 4

    @property
    def max_len(self) -> int:
        return self.level_lens[0]

    @property
    def decoder_len(self) -> int:
        return self.decode_len if self.alignment == "ctc" else self.level_lens[0]

    @property
    def use_amp(self) -> bool:
        return self.device == "cuda"
