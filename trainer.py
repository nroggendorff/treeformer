import itertools
import math
import os
import random

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from config import Config
from dataset import Corpus
from model import Diffuser


def edit_distance(a, b) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left != right),
                )
            )
        previous = current
    return previous[-1]


def format_metric(value) -> str:
    return (
        f"{value:.4f}"
        if isinstance(value, (int, float))
        else "/".join(f"{v:.1f}" for v in value)
    )


class Trainer:
    def __init__(self, config: Config, model: Diffuser, corpus: Corpus):
        self.config, self.model, self.corpus = config, model, corpus
        random.seed(config.seed)
        torch.manual_seed(config.seed)

        self.steps_per_epoch = math.ceil(len(corpus.train_tokens) / config.batch_size)
        self.ae_steps = self.steps_per_epoch * config.ae_epochs
        self.prior_steps = self.steps_per_epoch * config.prior_epochs

    def schedule(self, total_steps):
        return lambda step: (
            (step + 1) / self.config.warmup_steps
            if step < self.config.warmup_steps
            else self.config.min_lr_ratio
            + (1 - self.config.min_lr_ratio)
            * 0.5
            * (
                1
                + math.cos(
                    math.pi
                    * (step - self.config.warmup_steps)
                    / max(total_steps - self.config.warmup_steps, 1)
                )
            )
        )

    def batches(self):
        order = list(range(len(self.corpus.train_tokens)))
        while True:
            random.shuffle(order)
            for start in range(0, len(order), self.config.batch_size):
                if batch := [
                    self.corpus.train_tokens[i]
                    for i in order[start : start + self.config.batch_size]
                ]:
                    yield batch

    def autocast(self):
        return torch.amp.autocast(
            self.config.device,
            dtype=self.config.autocast_dtype,
            enabled=self.config.use_amp,
        )

    def run_phase(self, name, compute_loss, params, total_steps, lr, on_step=None):
        optimizer = AdamW(
            [
                {
                    "params": [p for p in params if p.ndim >= 2],
                    "weight_decay": self.config.weight_decay,
                },
                {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
            ],
            lr=lr,
            betas=self.config.betas,
        )
        scheduler = LambdaLR(optimizer, self.schedule(total_steps))

        self.model.train()
        bar = tqdm(
            enumerate(itertools.islice(self.batches(), total_steps)),
            total=total_steps,
            desc=name,
        )
        for step, batch in bar:
            if on_step is not None:
                on_step(step, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                loss, metrics = compute_loss(batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
            optimizer.step()
            scheduler.step()
            bar.set_postfix({k: format_metric(v) for k, v in metrics.items()})

    def anneal(self, step, total):
        self.model.ctc_weight = min(1.0, step / (self.config.ctc_warmup * total))
        self.model.kl_weight = self.config.kl_weight * min(
            1.0, step / (self.config.kl_warmup * total)
        )
        self.model.decoder_noise = min(
            self.config.decoder_noise,
            self.config.decoder_noise * step / (self.config.noise_warmup * total),
        )

    @torch.no_grad()
    def validate(self, compute_loss) -> float:
        self.model.eval()
        with self.autocast():
            losses = [
                compute_loss(
                    self.corpus.val_tokens[start : start + self.config.batch_size]
                )[0].item()
                for start in range(
                    0, len(self.corpus.val_tokens), self.config.batch_size
                )
            ]
        self.model.train()
        return sum(losses) / max(len(losses), 1)

    @torch.no_grad()
    def alignment_report(self, n=64) -> dict:
        self.model.eval()
        input_ids = self.model._prepare_batch(self.corpus.val_tokens[:n])
        reconstruction = self.model.readout(self.model.encode(input_ids)[0])
        self.model.train()
        return {
            name: measure / (n * self.model.max_len)
            for name, measure in (
                (
                    "hamming",
                    sum(
                        sum(
                            x != y
                            for x, y in itertools.zip_longest(original, predicted)
                        )
                        for original, predicted in zip(
                            input_ids.tolist(), reconstruction
                        )
                    ),
                ),
                (
                    "edit",
                    sum(
                        edit_distance(original, predicted)
                        for original, predicted in zip(
                            input_ids.tolist(), reconstruction
                        )
                    ),
                ),
            )
        }

    @torch.no_grad()
    def word_rates(self, n=256, sampled=True) -> dict:
        self.model.eval()
        keep = self.model.max_len // 2
        context_ids, target_ids = self.model.split_batch(
            self.corpus.val_tokens[:n], keep
        )
        prefix_lengths = [len(self.model.strip(row)) for row in context_ids.tolist()]
        sources = [
            ("original", [self.model.strip(row) for row in target_ids.tolist()]),
            ("reconstructed", self.model.readout(self.model.encode(target_ids)[0])),
        ] + (
            [
                (
                    "generated",
                    self.model.readout(
                        self.model.continue_slots(
                            context_ids, self.config.sampler_steps, self.config.guidance
                        )
                    ),
                )
            ]
            if sampled
            else []
        )
        rates = {
            name: self.corpus.word_rate(
                [
                    self.corpus.decode_text(row[length:])
                    for row, length in zip(rows, prefix_lengths)
                ]
            )
            for name, rows in sources
        }
        self.model.train()
        return rates

    @torch.no_grad()
    def latent_report(self, n=512) -> dict:
        self.model.eval()
        keep = self.model.max_len // 2
        n = min(n, len(self.corpus.val_tokens))
        real, generated = (
            torch.cat(
                [
                    collect(
                        self.corpus.val_tokens[start : start + self.config.batch_size]
                    )
                    for start in tqdm(
                        range(0, n, self.config.batch_size),
                        desc=description,
                        leave=False,
                    )
                ]
            )[:n]
            for collect, description in (
                (
                    lambda batch: self.model.encode(self.model._prepare_batch(batch))[
                        0
                    ],
                    "Encoding",
                ),
                (
                    lambda batch: self.model.continue_slots(
                        self.model.split_batch(batch, keep)[0],
                        self.config.sampler_steps,
                        self.config.guidance,
                    ),
                    "Sampling",
                ),
            )
        )
        centered = real.flatten(1) - real.flatten(1).mean(dim=0, keepdim=True)
        similarity = torch.nn.functional.normalize(centered, dim=-1)
        similarity = similarity @ similarity.T
        singular = torch.pca_lowrank(centered, q=min(centered.shape) - 1)[1]
        explained = (singular**2 / (singular**2).sum()).cumsum(0)
        self.model.train()

        return {
            "real_std": real.std(dim=0).mean().item(),
            "generated_std": generated.std(dim=0).mean().item(),
            "slot_std": [round(s, 3) for s in real.std(dim=0).mean(dim=-1).tolist()],
            "dims_for_99pct": int((explained >= 0.99).nonzero()[0]) + 1,
            "achievable_rank": centered.shape[0] - 1,
            "mean_cosine": similarity[
                ~torch.eye(len(similarity), dtype=torch.bool, device=similarity.device)
            ]
            .mean()
            .item(),
        }

    def preview_reconstructions(self, n=2, label=""):
        self.model.eval()
        input_ids = self.model._prepare_batch(self.corpus.val_tokens[:n])
        with torch.no_grad():
            reconstruction = self.model.readout(self.model.encode(input_ids)[0])
        self.model.train()
        for original, predicted in zip(input_ids.tolist(), reconstruction):
            print(f"[{label}] orig:  {self.corpus.decode_text(original)!r}")
            print(f"[{label}] recon: {self.corpus.decode_text(predicted)!r}")

    def preview_samples(self, n=2, label=""):
        keep = self.model.max_len // 2
        self.model.eval()
        with torch.no_grad():
            windows = self.model.readout(
                self.model.continue_slots(
                    self.model._prepare_batch(
                        [t[:keep] for t in self.corpus.val_tokens[:n]], add_eos=False
                    ),
                    self.config.sampler_steps,
                    self.config.guidance,
                )
            )
        self.model.train()
        for tokens, ids in zip(self.corpus.val_tokens[:n], windows):
            print(f"[{label}] given: {self.corpus.decode_text(tokens[:keep])!r}")
            print(f"[{label}] copy:  {self.corpus.decode_text(ids[:keep])!r}")
            print(f"[{label}] new:   {self.corpus.decode_text(ids[keep:])!r}")

    def train_autoencoder(self):
        if os.path.exists(self.config.ae_checkpoint):
            print(
                f"loading {self.config.ae_checkpoint} "
                "(delete it to retrain the autoencoder)"
            )
            self.model.load_state_dict(
                torch.load(self.config.ae_checkpoint, map_location=self.config.device),
                strict=False,
            )
        else:
            self.run_phase(
                "AE",
                lambda batch: self.model.compute_ae_loss(
                    self.model.random_crops(batch)
                ),
                self.model.phase_parameters("ae"),
                self.ae_steps,
                self.config.ae_lr,
                on_step=self.anneal,
            )
            self.model.fit_latent_stats(
                self.corpus.train_tokens, self.config.batch_size
            )
            torch.save(self.model.state_dict(), self.config.ae_checkpoint)

        print(f"AE val loss: {self.validate(self.model.compute_ae_loss):.4f}")
        print(
            f"tolerance: {self.model.tolerance_curve(self.corpus.val_tokens[:self.config.batch_size])}"
        )
        print(f"word rate: {self.word_rates(sampled=False)}")
        print(f"alignment: {self.alignment_report()}")
        self.preview_reconstructions(label="after AE phase")

    def train_prior(self):
        self.run_phase(
            "Prior",
            self.model.compute_prior_loss,
            self.model.phase_parameters("prior"),
            self.prior_steps,
            self.config.prior_lr,
        )
        print(f"Prior val loss: {self.validate(self.model.compute_prior_loss):.4f}")
        print(
            "continuation: "
            f"{self.model.continuation_report(self.corpus.val_tokens[:self.config.batch_size], self.config.sampler_steps, self.config.guidance)}"
        )
        print(f"word rate: {self.word_rates()}")
        self.preview_samples(label="after prior phase")

    def train(self):
        self.train_autoencoder()
        self.train_prior()

    def report(self):
        print(f"latent: {self.latent_report()}")

        print("continuation by sampler steps:")
        for steps in (1, 4, 8, 16, 24, 48):
            print(
                f"  steps={steps:3d}  "
                f"{self.model.continuation_report(self.corpus.val_tokens[:self.config.batch_size], steps, self.config.guidance)}"
            )

        print("continuation by guidance scale:")
        for guidance in (0.0, 1.0, 1.5, 2.0, 3.0):
            print(
                f"  guidance={guidance:.1f}  "
                f"{self.model.continuation_report(self.corpus.val_tokens[:self.config.batch_size], self.config.sampler_steps, guidance)}"
            )

        keep = self.model.max_len // 2
        prefixes = [tokens[:keep] for tokens in self.corpus.val_tokens[:4]]
        print("generate() writes the unknown half of the window:")
        for i, (prefix, ids) in enumerate(
            zip(
                prefixes,
                self.model.generate(
                    prefixes,
                    self.config.temperature,
                    self.config.sampler_steps,
                    self.config.guidance,
                ),
            ),
            1,
        ):
            print(
                f"{i}. {self.corpus.decode_text(prefix)!r} -> {self.corpus.decode_text(ids)}"
            )

        print("extend() rolls the window forward:")
        for i, tokens in enumerate(
            self.model.extend(
                prefixes[:2],
                3,
                self.config.temperature,
                self.config.sampler_steps,
                self.config.guidance,
            ),
            1,
        ):
            print(f"{i}. {self.corpus.decode_text(tokens)}")
