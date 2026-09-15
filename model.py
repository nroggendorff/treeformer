import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def zero_init_modulation(dim, num_chunks):
    linear = nn.Linear(dim, num_chunks * dim, bias=True)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    return nn.Sequential(nn.SiLU(), linear)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def reparameterize(mu, logvar):
    return mu + torch.randn_like(mu) * (0.5 * logvar).exp()


def feed_forward(dim, hidden):
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))


def timestep_embedding(t, dim):
    return torch.cat(
        [
            fn(
                t.float().unsqueeze(-1)
                * (
                    -math.log(10000.0)
                    * torch.arange(dim // 2, device=t.device, dtype=torch.float32)
                    / (dim // 2)
                ).exp()
            )
            for fn in (torch.sin, torch.cos)
        ],
        dim=-1,
    )


_rope_cache: dict = {}


def rope_tables(seq_len, head_dim, device, dtype):
    if (key := (seq_len, head_dim, device, dtype)) not in _rope_cache:
        _rope_cache[key] = tuple(
            fn(
                torch.outer(
                    torch.arange(seq_len, device=device, dtype=torch.float32),
                    10000.0
                    ** (
                        -torch.arange(head_dim // 2, device=device, dtype=torch.float32)
                        / (head_dim // 2)
                    ),
                )
            ).to(dtype)
            for fn in (torch.cos, torch.sin)
        )
    return _rope_cache[key]


def rotate(x, cos, sin):
    left, right = x.chunk(2, -1)
    return torch.cat([left * cos - right * sin, left * sin + right * cos], dim=-1)


class ValueFreeAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, bind: bool = True):
        super().__init__()
        assert (dim // num_heads) % 2 == 0
        self.num_heads, self.head_dim, self.bind = num_heads, dim // num_heads, bind
        self.q, self.k = (nn.Linear(dim, dim, bias=False) for _ in range(2))
        self.alpha = nn.Parameter(torch.ones(dim))
        self.gamma = nn.Parameter(torch.zeros(num_heads, 1, 1))

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        cos, sin = rope_tables(seq_len, self.head_dim, x.device, x.dtype)
        q, k, v = (
            rotate(
                t.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(
                    1, 2
                ),
                cos,
                sin,
            )
            for t in (self.q(x), self.k(x), x)
        )
        attention = F.scaled_dot_product_attention(
            q, k, torch.cat([v, k], dim=-1) if self.bind else v, attn_mask=attn_mask
        )
        attention = (
            rotate(attention[..., : self.head_dim], cos, -sin)
            + self.gamma * q * attention[..., self.head_dim :]
            if self.bind
            else rotate(attention, cos, -sin)
        )
        return self.alpha * attention.transpose(1, 2).reshape(batch_size, seq_len, dim)


class StandardAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        cos, sin = rope_tables(seq_len, self.head_dim, x.device, x.dtype)
        q, k, v = (
            self.qkv(x)
            .reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        return self.proj(
            F.scaled_dot_product_attention(
                rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=attn_mask
            )
            .transpose(1, 2)
            .reshape(batch_size, seq_len, dim)
        )


class QuadraticGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, group: int = 8):
        super().__init__()
        self.group = group
        self.up, self.gate = (nn.Linear(dim, hidden, bias=False) for _ in range(2))
        self.square = nn.Linear(dim, hidden // group, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.norm = nn.RMSNorm(hidden)
        nn.init.zeros_(self.square.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(
            self.norm(
                self.up(x) * self.gate(x)
                + self.square(x * x).repeat_interleave(self.group, dim=-1)
            )
        )


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden: int,
        num_heads: int,
        conditional: bool = False,
        value_free: bool = False,
        quadratic: bool = True,
        group: int = 8,
    ):
        super().__init__()
        self.modulation = zero_init_modulation(dim, 6) if conditional else None
        self.attn = (
            ValueFreeAttention(dim, num_heads)
            if value_free
            else StandardAttention(dim, num_heads)
        )
        self.mlp = (
            QuadraticGLU(dim, round(2 * hidden / 3 / group) * group, group)
            if quadratic
            else feed_forward(dim, hidden)
        )
        self.ln1, self.ln2 = (
            nn.LayerNorm(dim, elementwise_affine=not conditional) for _ in range(2)
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.modulation is None:
            x = x + self.attn(self.ln1(x), attn_mask)
            return x + self.mlp(self.ln2(x))

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(c).chunk(6, dim=1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.ln1(x), shift_msa, scale_msa), attn_mask
        )
        return x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.ln2(x), shift_mlp, scale_mlp)
        )


class OrderingHead(nn.Module):
    def __init__(self, dim: int, tau: float = 1.0):
        super().__init__()
        self.tau = tau
        self.score = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        scores = -self.score(x).squeeze(-1)
        scores = scores / scores.std(dim=-1, keepdim=True).clamp_min(1e-4)

        soft = (
            (
                (
                    seq_len
                    + 1
                    - 2 * torch.arange(1, seq_len + 1, device=x.device, dtype=x.dtype)
                ).unsqueeze(-1)
                * scores.unsqueeze(1)
                - (scores.unsqueeze(-1) - scores.unsqueeze(-2))
                .abs()
                .sum(dim=-1)
                .unsqueeze(1)
            )
            / self.tau
        ).softmax(dim=-1)
        hard = F.one_hot(scores.argsort(dim=-1, descending=True), seq_len).to(x.dtype)

        return (hard + soft - soft.detach()) @ x


class Downsample(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.stride = stride
        self.norm = nn.LayerNorm(stride * dim)
        self.proj = nn.Linear(stride * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(
            self.norm(x.reshape(x.shape[0], x.shape[1] // self.stride, -1))
        )


class Upsample(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.stride = stride
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, stride * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x)).reshape(x.shape[0], x.shape[1] * self.stride, -1)


class Diffuser(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        hidden: int,
        num_heads: int,
        num_layers: int,
        num_cluster_layers: int,
        num_fine_layers: int,
        ordering_tau: float | None,
        level_lens: list[int],
        decode_len: int,
        alignment: str,
        latent_dim: int,
        prior_dim: int,
        num_prior_layers: int,
        pad_id: int,
        eos_id: int,
        value_free: bool = False,
    ):
        super().__init__()
        self.dim, self.latent_dim, self.level_lens = dim, latent_dim, level_lens
        self.prior_dim = prior_dim
        self.max_len, self.num_slots = level_lens[0], level_lens[-1]
        self.decode_len, self.alignment = decode_len, alignment
        assert alignment in ("fixed", "ctc")
        assert alignment == "ctc" or decode_len == self.max_len
        self.pad_id, self.eos_id = pad_id, eos_id

        self.kl_weight = 0.0
        self.ctc_weight = 1.0
        self.free_bits = 0.05
        self.decoder_noise = 0.2

        self.embed_tokens = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed_tokens.weight, std=dim**-0.5)
        self.pos_embed = nn.Embedding(self.max_len, dim)
        nn.init.normal_(self.pos_embed.weight, std=1.0)

        depths = [num_cluster_layers] + [num_layers] * (len(level_lens) - 1)
        decoder_depths = depths[:0:-1] + [num_fine_layers]
        strides = [a // b for a, b in zip(level_lens, level_lens[1:])]
        assert all(a % b == 0 for a, b in zip(level_lens, level_lens[1:]))

        self.encoder_blocks, self.decoder_blocks = (
            nn.ModuleList(
                nn.ModuleList(
                    TransformerBlock(dim, hidden, num_heads, value_free=value_free)
                    for _ in range(depth)
                )
                for depth in depth_list
            )
            for depth_list in (depths, decoder_depths)
        )
        self.downsamples = nn.ModuleList(Downsample(dim, s) for s in strides)
        decode_lens = level_lens[::-1][:-1] + [decode_len]
        assert all(b % a == 0 for a, b in zip(decode_lens, decode_lens[1:]))
        self.upsamples = nn.ModuleList(
            Upsample(dim, b // a) for a, b in zip(decode_lens, decode_lens[1:])
        )

        self.ordering = (
            None if ordering_tau is None else OrderingHead(dim, ordering_tau)
        )
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        self.to_mu, self.to_logvar = (nn.Linear(dim, latent_dim) for _ in range(2))
        self.from_latent = nn.Linear(latent_dim, dim)
        nn.init.zeros_(self.to_logvar.weight)
        nn.init.constant_(self.to_logvar.bias, -4.0)

        self.prior_time = nn.Sequential(
            nn.Linear(prior_dim, prior_dim), nn.SiLU(), nn.Linear(prior_dim, prior_dim)
        )
        self.context_type, self.target_type = (
            nn.Parameter(torch.zeros(1, 1, prior_dim)) for _ in range(2)
        )
        self.null_context = nn.Parameter(torch.zeros(1, 1, latent_dim))
        self.context_proj, self.target_proj = (
            nn.Linear(latent_dim, prior_dim) for _ in range(2)
        )
        self.context_dropout = 0.1
        self.prior_blocks = nn.ModuleList(
            TransformerBlock(
                prior_dim,
                prior_dim * 4,
                num_heads,
                conditional=True,
                value_free=value_free,
            )
            for _ in range(num_prior_layers)
        )
        self.prior_final_norm = nn.LayerNorm(prior_dim, elementwise_affine=False)
        self.prior_final_modulation = zero_init_modulation(prior_dim, 2)
        self.prior_final_linear = nn.Linear(prior_dim, latent_dim)
        nn.init.zeros_(self.prior_final_linear.weight)
        nn.init.zeros_(self.prior_final_linear.bias)

        self.register_buffer("latent_mean", torch.zeros(self.num_slots, latent_dim))
        self.register_buffer("latent_std", torch.ones(self.num_slots, latent_dim))

    def phase_parameters(self, phase: str) -> list[nn.Parameter]:
        prior_ids = {
            id(p)
            for module in (
                self.prior_time,
                self.prior_blocks,
                self.context_proj,
                self.target_proj,
                self.prior_final_modulation,
                self.prior_final_linear,
            )
            for p in module.parameters()
        } | {id(self.context_type), id(self.target_type), id(self.null_context)}
        return [
            p for p in self.parameters() if (id(p) in prior_ids) == (phase == "prior")
        ]

    def encode(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.normalize(self.embed_tokens(input_ids), dim=-1) * self.dim**0.5
        x = x + self.pos_embed(
            torch.arange(input_ids.shape[1], device=input_ids.device)
        ).unsqueeze(0)

        mask = input_ids != self.pad_id
        mask[:, 0] = True
        for blocks, down in zip(self.encoder_blocks, self.downsamples):
            for block in blocks:
                x = block(x, attn_mask=mask[:, None, None, :])
            x, mask = down(x), mask.view(mask.shape[0], -1, down.stride).any(-1)
        for block in self.encoder_blocks[-1]:
            x = block(x, attn_mask=mask[:, None, None, :])

        return self.to_mu(x), self.to_logvar(x).clamp(-8, 2)

    def decode(self, slots: torch.Tensor) -> torch.Tensor:
        x = self.from_latent(slots)
        for blocks, up in zip(self.decoder_blocks, self.upsamples):
            for block in blocks:
                x = block(x)
            x = up(x)
        for block in self.decoder_blocks[-1]:
            x = block(x)
        return self.lm_head(
            self.final_norm(x if self.ordering is None else self.ordering(x))
        )

    def prior_velocity(
        self, latents: torch.Tensor, t: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        c = self.prior_time(timestep_embedding(t, self.prior_dim)).to(latents.dtype)
        x = torch.cat(
            [
                self.context_proj(context) + self.context_type,
                self.target_proj(latents) + self.target_type,
            ],
            dim=1,
        )
        for block in self.prior_blocks:
            x = block(x, c)
        shift, scale = self.prior_final_modulation(c).chunk(2, dim=1)
        return self.prior_final_linear(
            modulate(self.prior_final_norm(x[:, self.num_slots :]), shift, scale)
        )

    def _normalized_latents(self, input_ids: torch.Tensor) -> torch.Tensor:
        return (self.encode(input_ids)[0] - self.latent_mean) / self.latent_std

    @torch.no_grad()
    def continue_slots(
        self, prefix_ids: torch.Tensor, steps: int = 24, guidance: float = 1.5
    ) -> torch.Tensor:
        context = torch.cat(
            [
                self._normalized_latents(prefix_ids),
                self.null_context.expand(
                    prefix_ids.shape[0], self.num_slots, self.latent_dim
                ),
            ]
        )
        latents = torch.randn(
            prefix_ids.shape[0],
            self.num_slots,
            self.latent_dim,
            device=prefix_ids.device,
        )
        for step in range(steps):
            conditional, unconditional = self.prior_velocity(
                latents.repeat(2, 1, 1),
                torch.full(context.shape[:1], step / steps, device=context.device),
                context,
            ).chunk(2)
            latents = (
                latents
                + (unconditional + guidance * (conditional - unconditional)) / steps
            )
        return latents * self.latent_std + self.latent_mean

    def _prepare_batch(self, token_lists, add_eos: bool = True) -> torch.Tensor:
        input_ids = torch.full(
            (len(token_lists), self.max_len),
            self.pad_id,
            dtype=torch.long,
            device=self.embed_tokens.weight.device,
        )
        for i, tokens in enumerate(token_lists):
            tokens = list(tokens)[: self.max_len - 1] + (
                [self.eos_id] if add_eos else []
            )
            input_ids[i, : len(tokens)] = torch.tensor(
                tokens, dtype=torch.long, device=input_ids.device
            )
        return input_ids

    def random_crops(self, token_lists):
        return [
            tokens[start : start + length]
            for tokens, start, length in zip(
                token_lists,
                (
                    torch.rand(len(token_lists))
                    * torch.tensor([max(1, len(t) - 8) for t in token_lists])
                )
                .long()
                .tolist(),
                torch.where(
                    torch.rand(len(token_lists)) < 0.25,
                    torch.randint(8, self.max_len, (len(token_lists),)),
                    self.max_len,
                ).tolist(),
            )
        ]

    def forced_alignment(self, input_ids, lengths):
        return torch.full(
            (input_ids.shape[0], self.decode_len),
            self.pad_id,
            dtype=torch.long,
            device=input_ids.device,
        ).scatter(
            1,
            (
                torch.arange(self.max_len, device=input_ids.device)
                * self.decode_len
                // lengths.unsqueeze(1)
            ).clamp(max=self.decode_len - 1),
            input_ids,
        )

    def reconstruction_loss(self, logits, input_ids):
        if self.alignment == "fixed":
            return F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), input_ids.reshape(-1)
            )

        lengths = (input_ids != self.pad_id).sum(dim=1)
        loss = self.ctc_weight * F.ctc_loss(
            F.log_softmax(logits.float(), dim=-1).transpose(0, 1),
            input_ids[input_ids != self.pad_id],
            torch.full_like(lengths, logits.shape[1]),
            lengths,
            blank=self.pad_id,
            zero_infinity=True,
        )
        return (
            loss
            if self.ctc_weight >= 1
            else loss
            + (1 - self.ctc_weight)
            * F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                self.forced_alignment(input_ids, lengths).reshape(-1),
            )
            * self.decode_len
            / lengths.float().mean()
        )

    def strip(self, ids):
        return (
            ids[: ids.index(self.eos_id)]
            if self.eos_id in ids
            else [token for token in ids if token != self.pad_id]
        )

    def collapse(self, ids):
        return self.strip(
            [
                token
                for position, token in enumerate(ids)
                if token != self.pad_id
                and (
                    position == 0
                    or token != ids[position - 1]
                    or self.alignment == "fixed"
                )
            ]
        )

    @torch.no_grad()
    def readout(self, slots):
        return [
            self.collapse(row) for row in self.decode(slots).argmax(dim=-1).tolist()
        ]

    def compute_ae_loss(self, token_lists):
        input_ids = self._prepare_batch(token_lists)
        mu, logvar = self.encode(input_ids)

        z = reparameterize(mu, logvar) if self.training else mu
        if self.training and self.decoder_noise > 0:
            z = z + self.decoder_noise * mu.std(
                dim=0, keepdim=True
            ).detach() * torch.randn_like(z)

        logits = self.decode(z)
        predictions = logits.argmax(dim=-1)
        ce = self.reconstruction_loss(logits, input_ids)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)

        return ce + self.kl_weight * kl.clamp_min(self.free_bits).sum() / self.max_len, {
            "ce": ce.item(),
            "kl": kl.sum().item(),
            "len": (
                (
                    (predictions != self.pad_id)
                    & F.pad(
                        predictions[:, 1:] != predictions[:, :-1], (0, 1), value=True
                    )
                ).sum(dim=1)
                / (input_ids != self.pad_id).sum(dim=1)
            )
            .mean()
            .item(),
        }

    @torch.no_grad()
    def fit_latent_stats(self, token_lists, batch_size: int, limit: int = 8192) -> None:
        was_training = self.training
        self.eval()
        mus = torch.cat(
            [
                self.encode(
                    self._prepare_batch(token_lists[start : start + batch_size])
                )[0]
                for start in range(0, min(limit, len(token_lists)), batch_size)
            ]
        )
        self.latent_mean.copy_(mus.mean(dim=0))
        self.latent_std.copy_(mus.std(dim=0).clamp_min(1e-3))
        self.train(was_training)

    def split_batch(self, token_lists, keep: int | None = None):
        windows = [
            tokens[start : start + self.max_len]
            for tokens, start in zip(
                token_lists,
                (
                    torch.rand(len(token_lists))
                    * torch.tensor([max(1, len(t) - self.max_len) for t in token_lists])
                )
                .long()
                .tolist(),
            )
        ]
        keeps = [
            keep if keep is not None else max(1, int(len(window) * fraction))
            for window, fraction in zip(
                windows, (0.25 + 0.5 * torch.rand(len(windows))).tolist()
            )
        ]
        return (
            self._prepare_batch(
                [window[:k] for window, k in zip(windows, keeps)], add_eos=False
            ),
            self._prepare_batch(windows),
        )

    def compute_prior_loss(self, token_lists) -> tuple[torch.Tensor, dict]:
        prefix_ids, continuation_ids = self.split_batch(token_lists)
        with torch.no_grad():
            target = self._normalized_latents(continuation_ids)
            context = self._normalized_latents(prefix_ids)

        context = torch.where(
            torch.rand(context.shape[0], 1, 1, device=context.device)
            < self.context_dropout,
            self.null_context.to(context.dtype),
            context,
        )
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        loss = F.mse_loss(
            self.prior_velocity(
                noise + t.view(-1, 1, 1) * (target - noise), t, context
            ),
            target - noise,
        )
        return loss, {"mse": loss.item(), "var": target.var().item()}

    @torch.no_grad()
    def tolerance_curve(
        self, token_lists, epsilons=(0.0, 0.1, 0.2, 0.4, 0.6, 1.0)
    ) -> dict:
        was_training = self.training
        self.eval()
        input_ids = self._prepare_batch(token_lists)
        mu = self.encode(input_ids)[0]
        curve = {
            eps: self.reconstruction_loss(
                self.decode(mu + eps * self.latent_std * torch.randn_like(mu)),
                input_ids,
            ).item()
            for eps in epsilons
        }
        self.train(was_training)
        return curve

    @torch.no_grad()
    def continuation_report(
        self, token_lists, steps: int = 24, guidance: float = 1.5
    ) -> dict:
        def accuracy(slots):
            readouts = self.readout(slots)
            return {
                "copy_rate": sum(
                    sum(a == b for a, b in zip(written, prefix)) / max(len(prefix), 1)
                    for written, prefix in zip(readouts, prefixes)
                )
                / len(readouts),
                "length": sum(len(written) for written in readouts) / len(readouts),
                "gap": (
                    (self.encode(self._prepare_batch(readouts))[0] - slots)
                    / self.latent_std
                )
                .pow(2)
                .mean()
                .item(),
            }

        was_training = self.training
        self.eval()
        keep = self.max_len // 2
        context_ids, target_ids = self.split_batch(token_lists, keep)
        prefixes = [self.strip(row) for row in context_ids.tolist()]
        target = self.encode(target_ids)[0]
        sampled = self.continue_slots(context_ids, steps, guidance)

        report = {
            "oracle": accuracy(target),
            "sampled": accuracy(sampled),
            "latent_mse": ((sampled - target) / self.latent_std).pow(2).mean().item(),
            "mismatched_mse": ((sampled - target.roll(1, 0)) / self.latent_std)
            .pow(2)
            .mean()
            .item(),
        }
        self.train(was_training)
        return report

    @torch.no_grad()
    def extend(
        self,
        prefixes,
        rounds: int = 1,
        temperature: float = 0.0,
        steps: int = 24,
        guidance: float = 1.5,
        keep: int | None = None,
    ):
        for _ in range(rounds):
            prefixes = [
                list(prefix) + written
                for prefix, written in zip(
                    prefixes,
                    self.generate(prefixes, temperature, steps, guidance, keep),
                )
            ]
        return prefixes

    @torch.no_grad()
    def generate(
        self,
        prefixes,
        temperature: float = 0.0,
        steps: int = 24,
        guidance: float = 1.5,
        keep: int | None = None,
    ):
        was_training = self.training
        self.eval()
        kept = [list(prefix)[-(keep or self.max_len // 2) :] for prefix in prefixes]
        logits = self.decode(
            self.continue_slots(
                self._prepare_batch(kept, add_eos=False), steps, guidance
            )
        )

        token_ids = (
            torch.multinomial(
                F.softmax(logits / temperature, dim=-1).view(-1, logits.size(-1)), 1
            )
            .view(logits.shape[:2])
            .tolist()
            if temperature > 0
            else logits.argmax(dim=-1).tolist()
        )

        self.train(was_training)
        return [
            self.collapse(ids)[len(prefix) :] for prefix, ids in zip(kept, token_ids)
        ]


def build_model(config, tokenizer) -> Diffuser:
    model = Diffuser(
        vocab_size=len(tokenizer),
        dim=config.dim,
        hidden=config.hidden,
        num_heads=config.num_heads,
        num_layers=config.num_blocks,
        num_cluster_layers=config.num_cluster_blocks,
        num_fine_layers=config.num_fine_blocks,
        ordering_tau=config.ordering_tau,
        level_lens=config.level_lens,
        decode_len=config.decoder_len,
        alignment=config.alignment,
        latent_dim=config.latent_dim,
        prior_dim=config.prior_dim,
        num_prior_layers=config.num_prior_blocks,
        pad_id=tokenizer.pad_token_id,
        eos_id=tokenizer.eos_token_id,
        value_free=config.value_free,
    ).to(config.device)

    model.free_bits = config.free_bits
    model.context_dropout = config.context_dropout
    return model
