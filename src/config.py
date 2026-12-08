import argparse
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import shutil
from dataclasses import dataclass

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
    num_cluster_blocks: int = 8
    num_decoder_blocks: int = 12
    num_prior_blocks: int = 20
    num_head_blocks: int = 4
    num_teacher_blocks: int = 8
    num_value_blocks: int = 4
    num_rank_blocks: int = 4
    value_windows: int = 4
    prior_dim: int = 384
    head_dim: int = 512
    prior_block: int = 4
    memory_slots: int = 16
    prior_chunks: int = 8
    latent_dim: int = 64
    max_len: int = 128
    max_concepts: int = 64
    decode_len: int = 192
    alignment: str = "tree"
    value_free: bool = False

    seed: int = 0
    batch_size: int = 32
    teacher_epochs: int = 8
    cluster_epochs: int = 4
    ae_epochs: int = 24
    prior_epochs: int = 3
    warmup_steps: int = 500
    teacher_lr: float = 6e-4
    cluster_lr: float = 6e-4
    cluster_freeze: float = 0.3
    cluster_ramp: float = 0.3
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

    patch_size: float = 4.0
    cluster_metric: str = "cosine"
    cluster_threshold: float = 0.5
    cluster_temperature: float = 0.1
    grouping_weight: float = 1.0
    cluster_lr_scale: float = 0.25
    fork_temperature: float = 0.1
    concept_cost: float = 1.5

    sampler_steps: int = 48
    prior_emit: int = 4
    guidance: float = 1.5
    churn: float = 1.0
    sampler_warp: float = 0.9
    temperature: float = 0.0
    bank_windows: int = 4096

    value_dataset: str = "stanfordnlp/SHP"
    value_examples: int = 400000
    value_val_examples: int = 4096
    value_epochs: int = 1
    value_lr: float = 3e-4

    search_iterations: int = 200
    search_roots: int = 16
    search_branches: int = 4
    search_depth: int = 3
    search_simulations: int = 8
    search_exploration: float = 1.25
    search_steps: int = 24
    search_lr: float = 5e-5
    search_anchor: float = 1.0
    search_beta: float = 500.0
    search_dpo_weight: float = 0.04
    search_pairs: int = 64
    value_sync: int = 25

    teacher_checkpoint: str = "teacher.safetensors"
    cluster_checkpoint: str = "clusters.safetensors"
    ae_checkpoint: str = "ae.safetensors"
    prior_checkpoint: str = "prior.safetensors"
    value_checkpoint: str = "value.safetensors"
    rank_checkpoint: str = "rank.safetensors"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype: torch.dtype = torch.bfloat16

    @property
    def hidden(self) -> int:
        return self.dim * 4

    @property
    def decoder_len(self) -> int:
        return self.decode_len if self.alignment == "ctc" else self.max_len

    @property
    def use_amp(self) -> bool:
        return self.device == "cuda"


FLAG_TYPES = {
    bool: lambda text: bool(int(text)),
    torch.dtype: lambda text: getattr(torch, text),
}


def parse_config(argv: list[str]) -> Config:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for field in dataclasses.fields(Config):
        items = getattr(field.type, "__args__", ())
        kind = items[0] if items else field.type
        parser.add_argument(
            f"--{field.name}",
            type=FLAG_TYPES.get(kind, kind),
            nargs=len(items) or None,
            default=argparse.SUPPRESS,
        )
    return Config(
        **{
            name: tuple(value) if isinstance(value, list) else value
            for name, value in vars(parser.parse_args(argv)).items()
        }
    )


def record(config: Config, argv: list[str]):
    sources = sorted(pathlib.Path(__file__).parent.glob("*.py"))
    digest = hashlib.sha256(
        b"".join(path.name.encode() + path.read_bytes() for path in sources)
    ).hexdigest()[:12]
    snapshot = pathlib.Path("source", digest)
    snapshot.mkdir(parents=True, exist_ok=True)
    for path in sources:
        shutil.copy(path, snapshot)
    with open("config.jsonl", "a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {
                    "time": datetime.datetime.now(datetime.timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    "argv": argv,
                    "source": digest,
                    "versions": {
                        name: importlib.metadata.version(name)
                        for name in ("torch", "datasets", "transformers", "tokenizers")
                    },
                    "config": dataclasses.asdict(config),
                },
                default=str,
            )
            + "\n"
        )
