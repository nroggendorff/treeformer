import json
import math
import os

import torch
from safetensors import safe_open
from safetensors.torch import load_model, save_model
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from config import Config
from dataset import Corpus
from model import CharLM, ConceptLM


class Trainer:
    def __init__(
        self, config: Config, model: ConceptLM, baseline: CharLM, corpus: Corpus
    ):
        self.config, self.model, self.baseline, self.corpus = (
            config,
            model,
            baseline,
            corpus,
        )
        torch.manual_seed(config.seed)
        self.val = torch.stack(
            [
                corpus.val_stream[start : start + config.max_len]
                for start in torch.linspace(
                    0, len(corpus.val_stream) - config.max_len - 1, config.val_windows
                )
                .long()
                .tolist()
            ]
        ).long()
        ends = (
            torch.nonzero(
                torch.isin(
                    corpus.val_stream[config.prompt_len - 1 : -1].long(),
                    torch.tensor(sorted(model.boundary_ids)),
                )
            ).squeeze(1)
            + config.prompt_len
        )
        self.prompts = torch.stack(
            [
                corpus.val_stream[end - config.prompt_len : end]
                for end in ends[
                    torch.linspace(0, len(ends) - 1, config.samples).long()
                ].tolist()
            ]
        ).long()
        self.curves = {}

    def schedule(self, step):
        warmup, total = self.config.warmup_steps, self.config.train_steps
        return (
            (step + 1) / warmup
            if step < warmup
            else self.config.min_lr_ratio
            + (1 - self.config.min_lr_ratio)
            * 0.5
            * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))
        )

    def windows(self, generator):
        stream = self.corpus.train_stream
        while True:
            yield torch.stack(
                [
                    stream[start : start + self.config.max_len]
                    for start in torch.randint(
                        len(stream) - self.config.max_len,
                        (self.config.batch_size,),
                        generator=generator,
                    ).tolist()
                ]
            ).long()

    def autocast(self):
        return torch.amp.autocast(
            self.config.device,
            dtype=self.config.autocast_dtype,
            enabled=self.config.use_amp,
        )

    @torch.no_grad()
    def evaluate(self, model) -> dict:
        model.eval()
        with self.autocast():
            parts = [
                model.compute_loss(batch.to(self.config.device))[1]
                for batch in self.val.split(self.config.batch_size)
            ]
        model.train()
        return {key: sum(part[key] for part in parts) / len(parts) for key in parts[0]}

    def run_phase(self, name, model, path):
        if os.path.exists(path):
            print(f"loading {path} (delete it to retrain the {name} model)")
            load_model(model, path, device=self.config.device)
            with safe_open(path, "pt") as file:
                return json.loads(file.metadata()["curve"])

        decay, rest = (
            [p for p in model.parameters() if (p.ndim >= 2) == flag]
            for flag in (True, False)
        )
        optimizer = AdamW(
            [
                {"params": decay, "weight_decay": self.config.weight_decay},
                {"params": rest, "weight_decay": 0.0},
            ],
            lr=self.config.lr,
            betas=self.config.betas,
        )
        scheduler = LambdaLR(optimizer, self.schedule)
        curve, recent = [], []
        model.train()
        bar = tqdm(
            zip(
                range(self.config.train_steps),
                self.windows(torch.Generator().manual_seed(self.config.seed)),
            ),
            total=self.config.train_steps,
            desc=name,
        )
        for step, batch in bar:
            optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                loss, metrics = model.compute_loss(batch.to(self.config.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
            optimizer.step()
            scheduler.step()
            recent.append(metrics["nll"])
            bar.set_postfix(
                {key: f"{value:.4f}" for key, value in metrics.items()}, refresh=False
            )
            if (
                step + 1
            ) % self.config.eval_every == 0 or step + 1 == self.config.train_steps:
                curve.append(
                    {
                        "step": step + 1,
                        "train_nll": sum(recent) / len(recent),
                        "val": self.evaluate(model),
                    }
                )
                recent = []
                bar.write(
                    f"{name} step {step + 1}: "
                    + " ".join(f"{k} {v:.4f}" for k, v in curve[-1]["val"].items())
                )
        save_model(model, path, metadata={"curve": json.dumps(curve)})
        return curve

    def train(self):
        for name, model, path in (
            ("baseline", self.baseline, self.config.baseline_checkpoint),
            ("concept", self.model, self.config.checkpoint),
        )[not self.config.baseline :]:
            print(f"{name} parameters: {sum(p.numel() for p in model.parameters()):,}")
            self.curves[name] = self.run_phase(name, model, path)
        with open(self.config.curves, "w", encoding="utf-8") as file:
            json.dump(self.curves, file, indent=1)

    @torch.no_grad()
    def generations(self, model) -> tuple[list, dict]:
        model.eval()
        with self.autocast():
            written, stats = zip(
                *(
                    model.generate(
                        prompts.to(self.config.device),
                        self.config.sample_len,
                        self.config.temperature,
                    )
                    for prompts in self.prompts.split(self.config.batch_size)
                )
            )
        model.train()
        texts = [self.corpus.decode_text(row) for part in written for row in part]
        return texts, {
            key: sum(part[key] for part in stats) / len(stats) for key in stats[0]
        } | {
            "word_rate": self.corpus.word_rate(texts),
            "word_order": self.corpus.word_order(texts),
            "repeat": self.corpus.repetition(texts),
        }

    def report(self):
        print("validation (nats/char, next-char accuracy):")
        for name, curve in self.curves.items():
            final = curve[-1]["val"]
            print(
                f"  {name:9s} nll {final['nll']:.4f}  bits/char {final['nll'] / math.log(2):.4f}"
                f"  acc {final['acc']:.4f}"
            )

        paired = len(self.curves) == 2
        print("loss curves (val nll):")
        print(
            "   step"
            + "".join(f"{name:>10s}" for name in self.curves)
            + ("       gap" if paired else "")
        )
        for points in zip(*self.curves.values()):
            losses = [point["val"]["nll"] for point in points]
            print(
                f"  {points[0]['step']:5d}"
                + "".join(f"  {loss:8.4f}" for loss in losses)
                + (f"  {losses[1] - losses[0]:+8.4f}" if paired else "")
            )

        torch.manual_seed(self.config.seed)
        samples = {
            name: self.generations(model)
            for name, model in (("baseline", self.baseline), ("concept", self.model))
            if name in self.curves
        }
        print(
            f"generation ({self.config.sample_len} chars after a {self.config.prompt_len}-char prompt):"
        )
        for name, (_, stats) in samples.items():
            print(f"  {name:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in stats.items()))
        for i, prompt in enumerate(self.prompts[:4].tolist()):
            print(f"{i + 1}. {self.corpus.decode_text(prompt)!r}")
            for name, (texts, _) in samples.items():
                print(f"   {name:9s} {texts[i]!r}")
