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
    extra_examples: int = 0
    val_fraction: float = 0.05
    vocabulary_examples: int = 20000
    minimum_word_count: int = 5

    dim: int = 256
    num_heads: int = 8
    num_baseline_blocks: int = 8
    num_trunk_blocks: int = 8
    num_decoder_blocks: int = 2
    decoder_dim: int = 256
    refine_blocks: int = 0
    char_dim: int = 32
    concept_len: int = 12
    max_len: int = 128
    value_free: bool = False

    seed: int = 0
    batch_size: int = 64
    train_steps: int = 20000
    warmup_steps: int = 500
    lr: float = 6e-4
    weight_decay: float = 1e-2
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    min_lr_ratio: float = 0.1
    eval_every: int = 500
    val_windows: int = 2048

    prompt_len: int = 64
    sample_len: int = 64
    samples: int = 256
    temperature: float = 0.8

    baseline: bool = True
    baseline_checkpoint: str = "baseline.safetensors"
    checkpoint: str = "concept.safetensors"
    curves: str = "curves.json"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype: torch.dtype = torch.bfloat16

    @property
    def hidden(self) -> int:
        return self.dim * 4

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
