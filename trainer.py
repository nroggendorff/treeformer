import copy
import itertools
import math
import os
import random

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from config import Config
from dataset import Corpus
from model import CharLM, Diffuser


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
    def __init__(
        self,
        config: Config,
        model: Diffuser,
        teacher: CharLM,
        corpus: Corpus,
        preferences: tuple[list, list],
    ):
        self.config, self.model, self.teacher, self.corpus, self.preferences = (
            config,
            model,
            teacher,
            corpus,
            preferences,
        )
        random.seed(config.seed)
        torch.manual_seed(config.seed)

        self.steps_per_epoch = math.ceil(len(corpus.train_tokens) / config.batch_size)
        self.teacher_steps, self.cluster_steps, self.ae_steps, self.prior_steps = (
            self.steps_per_epoch * epochs
            for epochs in (
                config.teacher_epochs,
                config.cluster_epochs,
                config.ae_epochs,
                config.prior_epochs,
            )
        )
        self.value_steps = (
            math.ceil(len(preferences[0]) / config.batch_size) * config.value_epochs
        )

    def schedule(self, total_steps, warmup=None):
        warmup = (
            min(self.config.warmup_steps, total_steps // 10)
            if warmup is None
            else warmup
        )
        return lambda step: (
            (step + 1) / warmup
            if step < warmup
            else self.config.min_lr_ratio
            + (1 - self.config.min_lr_ratio)
            * 0.5
            * (1 + math.cos(math.pi * (step - warmup) / max(total_steps - warmup, 1)))
        )

    def batches(self, data=None, size=None):
        data = self.corpus.train_tokens if data is None else data
        size = size or self.config.batch_size
        order = list(range(len(data)))
        while True:
            random.shuffle(order)
            for start in range(0, len(order), size):
                if batch := [data[i] for i in order[start : start + size]]:
                    yield batch

    def autocast(self):
        return torch.amp.autocast(
            self.config.device,
            dtype=self.config.autocast_dtype,
            enabled=self.config.use_amp,
        )

    def run_phase(
        self,
        name,
        compute_loss,
        params,
        total_steps,
        lr,
        on_step=None,
        ramped=frozenset(),
        ramp=0.0,
        delay=0.0,
        ramp_scale=1.0,
        keep_best=None,
        keep_after=0.0,
        data=None,
        batch_size=None,
        warmup=None,
    ):
        schedule = self.schedule(total_steps, warmup)
        ramped_schedule = lambda step: (
            schedule(step)
            * ramp_scale
            * min(
                1.0, max(0.0, step - delay * total_steps) / max(ramp * total_steps, 1)
            )
        )
        best = math.inf, None
        groups = [
            (
                {
                    "params": selected,
                    "weight_decay": self.config.weight_decay if decay else 0.0,
                },
                ramped_schedule if slow else schedule,
            )
            for decay in (True, False)
            for slow in (False, True)
            if (
                selected := [
                    p
                    for p in params
                    if (p.ndim >= 2) == decay and (id(p) in ramped) == slow
                ]
            )
        ]
        optimizer = AdamW(
            [group for group, _ in groups], lr=lr, betas=self.config.betas
        )
        scheduler = LambdaLR(optimizer, [factor for _, factor in groups])

        self.model.train()
        bar = tqdm(
            enumerate(itertools.islice(self.batches(data, batch_size), total_steps)),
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
            if (
                keep_best is not None
                and (step + 1) % self.steps_per_epoch == 0
                and step >= keep_after * total_steps
            ):
                score = keep_best()
                bar.write(f"{name} step {step + 1}: val {score:.4f}")
                if score < best[0]:
                    best = score, {
                        k: v.detach().clone()
                        for k, v in self.model.state_dict().items()
                    }

        if best[1] is not None:
            self.model.load_state_dict(best[1])
            print(f"keeping {name} state with val {best[0]:.4f}")

    def anneal(self, step, total):
        self.model.grouping_weight = (
            self.config.grouping_weight
            if step >= self.config.cluster_freeze * total
            else 0.0
        )
        self.model.ctc_weight = min(1.0, step / (self.config.ctc_warmup * total))
        self.model.kl_weight = self.config.kl_weight * min(
            1.0, step / (self.config.kl_warmup * total)
        )
        self.model.decoder_noise = min(
            self.config.decoder_noise,
            self.config.decoder_noise * step / (self.config.noise_warmup * total),
        )

    @torch.no_grad()
    def validate(self, compute_loss, data=None) -> float:
        data = self.corpus.val_tokens if data is None else data
        self.model.eval()
        with self.autocast():
            losses = [
                compute_loss(data[start : start + self.config.batch_size])[0].item()
                for start in range(0, len(data), self.config.batch_size)
            ]
        self.model.train()
        return sum(losses) / max(len(losses), 1)

    @torch.no_grad()
    def alignment_report(self, n=256) -> dict:
        self.model.eval()
        input_ids = self.model._prepare_batch(self.corpus.val_tokens[:n])
        mu, _, mask, spans = self.model.encode(input_ids)
        originals = [self.model.strip(row) for row in input_ids.tolist()]
        report = {
            f"{prefix}{name}": sum(
                measure(original, predicted)
                for original, predicted in zip(originals, reconstruction)
            )
            / max(sum(map(len, originals)), 1)
            for prefix, reconstruction in (
                ("", self.model.readout(mu, mask)),
                ("forced_", self.model.readout(mu, mask, spans)),
            )
            for name, measure in (
                (
                    "hamming",
                    lambda a, b: sum(x != y for x, y in itertools.zip_longest(a, b)),
                ),
                ("edit", edit_distance),
            )
        } | {
            "span": (self.model.predict_spans(mu, mask) == spans)[mask]
            .float()
            .mean()
            .item()
        }
        self.model.train()
        return report

    @torch.no_grad()
    def word_rates(self, n=256, sampled=True) -> dict:
        self.model.eval()
        keep = self.model.max_len // 2
        context_ids, target_ids = self.model.split_batch(
            self.corpus.val_tokens[:n], keep
        )
        prefixes = [self.model.strip(row) for row in context_ids.tolist()]
        continuations = {
            name: [row[len(prefix) :] for row, prefix in zip(rows, prefixes)]
            for name, rows in (
                ("original", [self.model.strip(row) for row in target_ids.tolist()]),
                ("reconstructed", self.model.readout(*self.model.latents(target_ids))),
            )
        } | (
            {
                name: self.model.generate(
                    prefixes,
                    self.config.temperature,
                    self.config.sampler_steps,
                    self.config.guidance,
                    snap=snap,
                )
                for name, snap in (("generated", True), ("unsnapped", False))
            }
            if sampled
            else {}
        )
        self.model.train()
        return {
            name: {
                "word": self.corpus.word_rate(texts),
                "order": self.corpus.word_order(texts),
            }
            for name, rows in continuations.items()
            for texts in [[self.corpus.decode_text(row) for row in rows]]
        }

    @torch.no_grad()
    def latent_report(self, n=512) -> dict:
        self.model.eval()
        keep = self.model.max_len // 2
        n = min(n, len(self.corpus.val_tokens))
        real, generated = (
            torch.cat(
                [
                    latents[mask]
                    for latents, mask in (
                        collect(
                            self.corpus.val_tokens[
                                start : start + self.config.batch_size
                            ]
                        )
                        for start in tqdm(
                            range(0, n, self.config.batch_size),
                            desc=description,
                            leave=False,
                        )
                    )
                ]
            )
            for collect, description in (
                (
                    lambda batch: self.model.latents(self.model._prepare_batch(batch)),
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
        centered = real - real.mean(dim=0, keepdim=True)
        direction = torch.nn.functional.normalize(centered, dim=-1).sum(dim=0)
        singular = torch.linalg.svdvals(centered)
        explained = (singular**2 / (singular**2).sum()).cumsum(0)
        self.model.train()

        return {
            "real_std": real.std(dim=0).mean().item(),
            "generated_std": generated.std(dim=0).mean().item(),
            "concepts": len(real) / n,
            "generated_concepts": len(generated) / n,
            "dims_for_99pct": int((explained >= 0.99).nonzero()[0]) + 1,
            "latent_dim": real.shape[1],
            "mean_cosine": (
                (direction @ direction - len(real)) / (len(real) * (len(real) - 1))
            ).item(),
        }

    @torch.no_grad()
    def manifold_report(self, n=1024, bank=4096) -> dict:
        self.model.eval()
        keep = self.model.max_len // 2

        def normalized(latents, mask):
            return ((latents.float() - self.model.latent_mean) / self.model.latent_std)[
                mask
            ]

        def new(latents, mask, context_ids):
            return normalized(
                latents,
                mask
                & (
                    torch.arange(mask.shape[1], device=mask.device)
                    >= self.model.latents(context_ids)[1].sum(dim=1, keepdim=True)
                ),
            )

        with self.autocast():
            reference = torch.cat(
                [
                    normalized(
                        *self.model.latents(
                            self.model._prepare_batch(
                                self.corpus.train_tokens[
                                    start : start + self.config.batch_size
                                ]
                            )
                        )
                    )
                    for start in range(
                        0,
                        min(bank, len(self.corpus.train_tokens)),
                        self.config.batch_size,
                    )
                ]
            )
            splits = [
                self.model.split_batch(
                    self.corpus.val_tokens[start : start + self.config.batch_size], keep
                )
                for start in range(
                    0, min(n, len(self.corpus.val_tokens)), self.config.batch_size
                )
            ]
            real = torch.cat(
                [
                    new(*self.model.latents(target_ids), context_ids)
                    for context_ids, target_ids in splits
                ]
            )
            sampled = torch.cat(
                [
                    new(
                        *self.model.continue_slots(
                            context_ids, self.config.sampler_steps, self.config.guidance
                        ),
                        context_ids,
                    )
                    for context_ids, _ in splits
                ]
            )
        self.model.train()
        return {
            name: torch.cat(
                [
                    torch.cdist(chunk, reference).amin(dim=1)
                    for chunk in points.split(1024)
                ]
            )
            .pow(2)
            .div(reference.shape[1])
            .median()
            .item()
            for name, points in (("real", real), ("sampled", sampled))
        }

    @torch.no_grad()
    def memory_report(self, n=512) -> dict:
        self.model.eval()
        dropout, self.model.context_dropout = self.model.context_dropout, 0.0
        count = self.model.prior_chunks
        with torch.random.fork_rng(), self.autocast():
            torch.manual_seed(0)
            rows = [
                chunks
                for tokens in self.corpus.val_tokens[:n]
                if len(chunks := self.model.chunks(tokens)) == count
            ]
            histories = {
                "full": rows,
                "previous": [row[-2:] for row in rows],
                "none": [row[-1:] for row in rows],
                "other": [
                    other[:-1] + row[-1:]
                    for row, other in zip(rows, rows[1:] + rows[:1])
                ],
            }
            totals = {
                name: [
                    self.model.flow_errors(
                        batch, [len(chunks) - 1 for chunks in batch]
                    )[:2]
                    for start in range(0, len(chunk_lists), self.config.batch_size)
                    for batch in [chunk_lists[start : start + self.config.batch_size]]
                ]
                for name, chunk_lists in histories.items()
            }
        self.model.context_dropout = dropout
        self.model.train()
        return {
            name: (
                sum(errors.sum() for errors, _ in parts)
                / sum(weights.sum() for _, weights in parts)
            ).item()
            for name, parts in totals.items()
        } | {"windows": len(rows)}

    @torch.no_grad()
    def preference_report(self, head=None, joint=False) -> dict:
        self.model.eval()
        with self.autocast():
            margins, swapped = (
                (
                    torch.cat(
                        [
                            self.model.preference_margins(
                                pairs[start : start + self.config.batch_size],
                                head,
                                joint,
                            )
                            for start in range(0, len(pairs), self.config.batch_size)
                        ]
                    )
                    if pairs
                    else None
                )
                for pairs in (
                    self.preferences[1],
                    [pair[::-1] for pair in self.preferences[1]] if joint else [],
                )
            )
        self.model.train()
        return {
            "acc": (margins > 0).float().mean().item(),
            "bt": F.softplus(-margins).mean().item(),
            "margin_std": margins.std().item(),
        } | ({"order_gap": (margins + swapped).abs().mean().item()} if joint else {})

    @torch.no_grad()
    def sample_report(self, heads, n=512) -> dict:
        self.model.eval()
        keep = self.model.max_len // 2
        documents = self.corpus.val_tokens[:n]
        prompts = [tokens[:keep] for tokens in documents]
        with self.autocast():
            written = self.model.generate(
                prompts,
                self.config.temperature,
                self.config.sampler_steps,
                self.config.guidance,
            )
            report = {
                f"{name}_{source}": self.model.value(rows, head).mean().item()
                for name, head in heads.items()
                for source, rows in (
                    ("original", [tokens[: 2 * keep] for tokens in documents]),
                    (
                        "generated",
                        [
                            self.model.trim(prompt) + new
                            for prompt, new in zip(prompts, written)
                        ],
                    ),
                )
            }
        self.model.train()
        texts = [self.corpus.decode_text(new) for new in written]
        return report | {
            "word_rate": self.corpus.word_rate(texts),
            "word_order": self.corpus.word_order(texts),
            "repeat": self.corpus.repetition(texts),
            "length": sum(map(len, written)) / len(written),
        }

    def preview_reconstructions(self, n=2, label=""):
        self.model.eval()
        input_ids = self.model._prepare_batch(self.corpus.val_tokens[:n])
        with torch.no_grad():
            reconstruction = self.model.readout(*self.model.latents(input_ids))
        self.model.train()
        for original, predicted in zip(input_ids.tolist(), reconstruction):
            print(f"[{label}] orig:  {self.corpus.decode_text(original)!r}")
            print(f"[{label}] recon: {self.corpus.decode_text(predicted)!r}")

    def preview_samples(self, n=2, label=""):
        keep = self.model.max_len // 2
        prompts = [tokens[:keep] for tokens in self.corpus.val_tokens[:n]]
        with self.autocast():
            written = self.model.generate(
                prompts,
                self.config.temperature,
                self.config.sampler_steps,
                self.config.guidance,
            )
        for prompt, new in zip(prompts, written):
            print(
                f"[{label}] given: {self.corpus.decode_text(self.model.trim(prompt))!r}"
            )
            print(f"[{label}] new:   {self.corpus.decode_text(new)!r}")

    def print_groups(self, label, input_ids, groups):
        for ids, labels in zip(input_ids.tolist(), groups.tolist()):
            members = [
                (token, group)
                for token, group in zip(ids, labels)
                if token != self.model.pad_id
            ]
            print(
                f"[{label}] "
                + "|".join(
                    self.corpus.decode_text(
                        [token for token, other in members if other == group]
                    )
                    for group in dict.fromkeys(group for _, group in members)
                )
            )

    @torch.no_grad()
    def preview_patches(self, n=2):
        input_ids = self.model._prepare_batch(self.corpus.val_tokens[:n])
        self.print_groups("patches", input_ids, self.teacher.patches(input_ids))

    @torch.no_grad()
    def preview_concepts(self, n=2, label="concepts"):
        self.model.eval()
        input_ids = self.model._prepare_batch(self.corpus.val_tokens[:n])
        self.print_groups(label, input_ids, self.model.concept_index(input_ids))
        self.model.train()

    def teacher_loss(self, token_lists):
        return self.teacher.compute_loss(self.model._prepare_batch(token_lists))

    def cluster_loss(self, token_lists):
        input_ids = self.model._prepare_batch(token_lists)
        return self.model.compute_cluster_loss(
            input_ids, self.teacher.patches(input_ids)
        )

    def train_teacher(self):
        if os.path.exists(self.config.teacher_checkpoint):
            print(
                f"loading {self.config.teacher_checkpoint} "
                "(delete it to retrain the teacher)"
            )
            self.teacher.load_state_dict(
                torch.load(
                    self.config.teacher_checkpoint, map_location=self.config.device
                )
            )
        else:
            self.run_phase(
                "Teacher",
                lambda batch: self.teacher_loss(self.model.random_crops(batch)),
                list(self.teacher.parameters()),
                self.teacher_steps,
                self.config.teacher_lr,
            )
            torch.save(self.teacher.state_dict(), self.config.teacher_checkpoint)

        self.teacher.fit_threshold(
            (
                self.model._prepare_batch(
                    self.corpus.train_tokens[start : start + self.config.batch_size]
                )
                for start in range(
                    0, min(8192, len(self.corpus.train_tokens)), self.config.batch_size
                )
            ),
            self.config.patch_size,
        )
        print(f"Teacher val loss: {self.validate(self.teacher_loss):.4f}")
        print(f"entropy threshold: {self.teacher.entropy_threshold:.4f}")
        self.preview_patches()

    def restore(self, path, redo, phase=None) -> bool:
        if not os.path.exists(path):
            return False
        print(f"loading {path} (delete it to {redo})")
        missing = set(
            self.model.load_state_dict(
                torch.load(path, map_location=self.config.device), strict=False
            ).missing_keys
        )
        selected = (
            {id(p) for p in self.model.phase_parameters(phase)} if phase else set()
        )
        stale = [
            name
            for name, p in self.model.named_parameters()
            if id(p) in selected and name in missing
        ]
        assert not stale, f"{path} lacks {phase} parameters such as {stale[0]}"
        return True

    def save_phase(self, phase, path):
        selected = {id(p) for p in self.model.phase_parameters(phase)}
        torch.save(
            {
                name: p.detach()
                for name, p in self.model.named_parameters()
                if id(p) in selected
            },
            path,
        )

    def pretrain_clusters(self):
        if not self.restore(
            self.config.cluster_checkpoint, "redo cluster pretraining", "clusters"
        ):
            self.train_teacher()
            for name in ("embed_tokens", "pos_embed"):
                getattr(self.model, name).load_state_dict(
                    getattr(self.teacher, name).state_dict()
                )
            self.run_phase(
                "Clusters",
                lambda batch: self.cluster_loss(self.model.random_crops(batch)),
                self.model.phase_parameters("clusters"),
                self.cluster_steps,
                self.config.cluster_lr,
            )
            self.save_phase("clusters", self.config.cluster_checkpoint)
            print(f"Cluster val loss: {self.validate(self.cluster_loss):.4f}")
            self.preview_concepts(label="after cluster pretraining")

    def train_autoencoder(self):
        if not self.restore(self.config.ae_checkpoint, "retrain the autoencoder"):
            self.pretrain_clusters()
            self.run_phase(
                "AE",
                lambda batch: self.model.compute_ae_loss(
                    self.model.random_crops(batch)
                ),
                self.model.phase_parameters("ae"),
                self.ae_steps,
                self.config.ae_lr,
                on_step=self.anneal,
                ramped={id(p) for p in self.model.phase_parameters("clusters")},
                ramp=self.config.cluster_ramp,
                delay=self.config.cluster_freeze,
                ramp_scale=self.config.cluster_lr_scale,
                keep_best=lambda: self.validate(self.model.compute_ae_loss),
                keep_after=max(self.config.kl_warmup, self.config.cluster_freeze),
            )
            self.model.fit_latent_stats(
                self.corpus.train_tokens, self.config.batch_size
            )
            torch.save(self.model.state_dict(), self.config.ae_checkpoint)
        self.model.fit_bank(
            self.corpus.train_tokens, self.config.batch_size, self.config.bank_windows
        )

        print(f"AE val loss: {self.validate(self.model.compute_ae_loss):.4f}")
        print(f"tolerance: {self.model.tolerance_curve(self.corpus.val_tokens[:256])}")
        print(f"words: {self.word_rates(sampled=False)}")
        print(f"alignment: {self.alignment_report()}")
        self.preview_concepts(label="after AE phase")
        self.preview_reconstructions(label="after AE phase")

    def train_prior(self):
        if not self.restore(self.config.prior_checkpoint, "retrain the prior", "prior"):
            self.run_phase(
                "Prior",
                self.model.compute_prior_loss,
                self.model.phase_parameters("prior"),
                self.prior_steps,
                self.config.prior_lr,
            )
            self.save_phase("prior", self.config.prior_checkpoint)
        print(f"Prior val loss: {self.validate(self.model.compute_prior_loss):.4f}")
        print(
            "continuation: "
            f"{self.model.continuation_report(self.corpus.val_tokens[:self.config.batch_size], self.config.sampler_steps, self.config.guidance)}"
        )
        print(f"memory: {self.memory_report()}")
        print(f"words: {self.word_rates()}")
        print(f"manifold: {self.manifold_report()}")
        self.preview_samples(label="after prior phase")

    def train_value(self):
        if not self.restore(
            self.config.value_checkpoint, "retrain the value head", "value"
        ):
            self.run_phase(
                "Value",
                self.model.compute_value_loss,
                self.model.phase_parameters("value"),
                self.value_steps,
                self.config.value_lr,
                keep_best=lambda: self.validate(
                    self.model.compute_value_loss, self.preferences[1]
                ),
                data=self.preferences[0],
            )
            self.save_phase("value", self.config.value_checkpoint)
        print(f"preferences: {self.preference_report()}")
        print(f"value: {self.sample_report({'value': self.model.value_head})}")

    def train_ranker(self):
        if not self.restore(
            self.config.rank_checkpoint, "retrain the rank head", "rank"
        ):
            self.run_phase(
                "Rank",
                self.model.compute_rank_loss,
                self.model.phase_parameters("rank"),
                self.value_steps,
                self.config.value_lr,
                keep_best=lambda: self.validate(
                    self.model.compute_rank_loss, self.preferences[1]
                ),
                data=self.preferences[0],
            )
            self.save_phase("rank", self.config.rank_checkpoint)
        print(f"ranked preferences: {self.preference_report(joint=True)}")

    def search_loss(self, prompts, batch, predecessor, reference, pairs):
        comparisons, targets, stats, chosen = self.model.search(
            prompts,
            predecessor,
            self.config.search_branches,
            self.config.search_depth,
            self.config.search_simulations,
            self.config.search_exploration,
            self.config.search_steps,
            self.config.guidance,
        )
        contexts, better, worse = zip(
            *random.sample(comparisons, min(len(comparisons), self.config.search_pairs))
        )
        errors, weights, _, fixed = self.model.flow_errors(
            [
                list(context) + [new]
                for context, new in zip(contexts * 2, better + worse)
            ],
            [len(context) for context in contexts] * 2,
            reference,
            paired=True,
            recompute=True,
        )
        gap = (errors - fixed) / weights.clamp_min(1)
        logits = -self.config.search_beta * (
            gap[: len(contexts)] - gap[len(contexts) :]
        )
        choice = F.softplus(-logits).mean()
        texts, values = zip(*targets)
        fit = (
            (self.model.value(texts) - torch.tensor(values, device=errors.device))
            .pow(2)
            .mean()
        )
        anchor, _ = self.model.compute_prior_loss(batch)
        preference, metrics = self.model.compute_value_loss(next(pairs))
        return (
            self.config.search_dpo_weight * choice
            + fit
            + self.config.search_anchor * (anchor + preference),
            stats
            | {
                "dpo": choice.item(),
                "won": (logits > 0).float().mean().item(),
                "gap_b": gap[: len(contexts)].mean().item(),
                "gap_w": gap[len(contexts) :].mean().item(),
                "anchor": anchor.item(),
                "fit": fit.item(),
                "acc": metrics["acc"],
            },
            chosen,
        )

    def run_search(
        self,
        name,
        compute_loss,
        phases,
        total_steps,
        data=None,
        batch_size=None,
        warmup=None,
    ):
        predecessor = copy.deepcopy(self.model.value_head).requires_grad_(False)
        reference = copy.deepcopy(self.model).requires_grad_(False)
        pairs = self.batches(self.preferences[0])

        def sync(step, _):
            if step % self.config.value_sync == 0:
                predecessor.load_state_dict(self.model.value_head.state_dict())

        self.run_phase(
            name,
            lambda batch: compute_loss(batch, predecessor, reference, pairs),
            [p for phase in phases for p in self.model.phase_parameters(phase)],
            total_steps,
            self.config.search_lr,
            on_step=sync,
            ramped={id(p) for p in self.model.phase_parameters("value")},
            ramp_scale=self.config.value_lr / self.config.search_lr,
            data=data,
            batch_size=batch_size,
            warmup=warmup,
        )

    def infer(self, prompts, rounds: int = 1) -> list:
        texts = [list(prompt) for prompt in prompts]
        width = self.model.max_len - 1
        windows = [
            [
                text[start : start + width]
                for start in range(0, max(len(text), 1), width)
            ]
            for text in texts
        ]
        documents = self.batches()

        def step(indices, predecessor, reference, pairs):
            loss, metrics, chosen = self.search_loss(
                [texts[i] for i in indices],
                next(documents),
                predecessor,
                reference,
                pairs,
            )
            given = [window for i in indices for window in windows[i]]
            reconstruction, fit = self.model.compute_reconstruction_loss(
                random.sample(given, min(len(given), self.config.batch_size))
            )
            for i, text in zip(indices, chosen):
                texts[i] = text
            return loss + reconstruction, metrics | {"recon": fit["ce"]}

        steps = rounds * math.ceil(len(texts) / self.config.search_roots)
        self.run_search(
            "Inference",
            step,
            ("decoder", "prior", "value"),
            steps,
            list(range(len(texts))),
            self.config.search_roots,
            steps // 2,
        )
        return texts

    def train_search(self):
        reward = copy.deepcopy(self.model.value_head).requires_grad_(False)
        print(f"before search: {self.sample_report({'reward': reward})}")
        print(f"manifold: {self.manifold_report(n=256)}")
        self.run_search(
            "Search",
            lambda batch, predecessor, reference, pairs: self.search_loss(
                [
                    self.model.strip(row)
                    for row in self.model.split_batch(
                        batch[: self.config.search_roots], self.model.max_len // 2
                    )[0].tolist()
                ],
                batch,
                predecessor,
                reference,
                pairs,
            )[:2],
            ("prior", "value"),
            self.config.search_iterations,
        )
        print(
            "after search: "
            f"{self.sample_report({'reward': reward, 'value': self.model.value_head})}"
        )
        print(f"manifold: {self.manifold_report(n=256)}")
        print(f"preferences: {self.preference_report()}")
        self.preview_samples(label="after search")

    def train(self):
        self.train_autoencoder()
        self.train_prior()
        self.train_value()
        self.train_ranker()
        self.train_search()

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

        print("sampler churn:")
        for churn in (0.0, 0.5, 1.0):
            self.model.churn = churn
            print(
                f"  churn={churn:.1f}  manifold {self.manifold_report(n=256)}  "
                f"words {self.word_rates()}"
            )
        self.model.churn = self.config.churn

        print("concepts per trunk pass:")
        for emit in range(1, self.model.prior_block + 1):
            self.model.prior_emit = emit
            print(f"  emit={emit}  words {self.word_rates()}")
        self.model.prior_emit = self.config.prior_emit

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
                f"{i}. {self.corpus.decode_text(self.model.trim(prefix))!r} -> "
                f"{self.corpus.decode_text(ids)}"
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

        print("infer() searches, learns from the search and the prompt, and rolls:")
        for i, tokens in enumerate(self.infer(prefixes[:2], 3), 1):
            print(f"{i}. {self.corpus.decode_text(tokens)}")
