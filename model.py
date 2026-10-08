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


def char_embeddings(vocab_size, dim, max_len):
    tokens, positions = nn.Embedding(vocab_size, dim), nn.Embedding(max_len, dim)
    nn.init.normal_(tokens.weight, std=dim**-0.5)
    nn.init.normal_(positions.weight, std=1.0)
    return tokens, positions


def embed(tokens, positions, input_ids):
    x = F.normalize(tokens(input_ids), dim=-1) * tokens.embedding_dim**0.5
    return x + positions(
        torch.arange(input_ids.shape[1], device=input_ids.device)
    ).unsqueeze(0)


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


class Diffuser(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        hidden: int,
        num_heads: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        ordering_tau: float | None,
        max_len: int,
        max_concepts: int,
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
        self.latent_dim, self.prior_dim = latent_dim, prior_dim
        self.max_len, self.max_concepts = max_len, max_concepts
        self.decode_len, self.alignment = decode_len, alignment
        assert alignment in ("fixed", "ctc")
        assert alignment == "ctc" or decode_len == max_len
        self.pad_id, self.eos_id = pad_id, eos_id

        self.kl_weight = 0.0
        self.ctc_weight = 1.0
        self.free_bits = 0.05
        self.decoder_noise = 0.2
        self.cluster_metric = "cosine"
        self.cluster_threshold = 0.5
        self.cluster_temperature = 0.1

        self.embed_tokens, self.pos_embed = char_embeddings(vocab_size, dim, max_len)
        self.query_embed = nn.Embedding(decode_len, dim)
        self.encoder_blocks, self.decoder_blocks = (
            nn.ModuleList(
                TransformerBlock(dim, hidden, num_heads, value_free=value_free)
                for _ in range(depth)
            )
            for depth in (num_encoder_layers, num_decoder_layers)
        )
        self.cluster_norm = nn.LayerNorm(dim)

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
            nn.Linear(width, prior_dim) for width in (latent_dim, latent_dim + 1)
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
        self.prior_final_linear = nn.Linear(prior_dim, latent_dim + 1)
        nn.init.zeros_(self.prior_final_linear.weight)
        nn.init.zeros_(self.prior_final_linear.bias)

        self.register_buffer("latent_mean", torch.zeros(latent_dim))
        self.register_buffer("latent_std", torch.ones(latent_dim))

    def phase_parameters(self, phase: str) -> list[nn.Parameter]:
        prior_ids, cluster_ids = (
            {id(p) for module in modules for p in module.parameters()}
            for modules in (
                (
                    self.prior_time,
                    self.prior_blocks,
                    self.context_proj,
                    self.target_proj,
                    self.prior_final_modulation,
                    self.prior_final_linear,
                ),
                (
                    self.embed_tokens,
                    self.pos_embed,
                    self.encoder_blocks,
                    self.cluster_norm,
                ),
            )
        )
        prior_ids |= {
            id(self.context_type),
            id(self.target_type),
            id(self.null_context),
        }
        selected = {
            "prior": prior_ids,
            "clusters": cluster_ids,
            "ae": {id(p) for p in self.parameters()} - prior_ids,
        }[phase]
        return [p for p in self.parameters() if id(p) in selected]

    def embed_clusters(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = embed(self.embed_tokens, self.pos_embed, input_ids)
        mask = input_ids != self.pad_id
        mask[:, 0] = True
        for block in self.encoder_blocks:
            x = block(x, attn_mask=mask[:, None, None, :])
        return self.cluster_norm(x)

    def distance(self, e: torch.Tensor) -> torch.Tensor:
        with torch.autocast(e.device.type, enabled=False):
            if self.cluster_metric == "cosine":
                e = F.normalize(e.float(), dim=-1)
                return 1 - e @ e.mT
            e = e.float() / e.shape[-1] ** 0.5
            norms = e.pow(2).sum(dim=-1)
            squared = norms.unsqueeze(2) + norms.unsqueeze(1) - 2 * e @ e.mT
            return squared.clamp_min(1e-8).sqrt()

    @torch.no_grad()
    def assign(self, e: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(real.shape[1], device=real.device)
        distance = self.distance(e).masked_fill(
            ~(real.unsqueeze(2) & real.unsqueeze(1)), math.inf
        )
        threshold = torch.full(
            (real.shape[0], 1, 1), self.cluster_threshold, device=real.device
        )
        while True:
            linked = (distance <= threshold).float()
            for _ in range(math.ceil(math.log2(real.shape[1]))):
                linked = (linked @ linked > 0).float()
            roots = torch.where(real, linked.argmax(dim=-1), 0)
            first = (roots == positions) & real
            crowded = first.sum(dim=1) > self.max_concepts
            if not crowded.any():
                return torch.where(
                    real, (first.cumsum(dim=1) - 1).gather(1, roots), self.max_concepts
                )
            threshold = torch.where(crowded.view(-1, 1, 1), threshold * 1.5, threshold)

    def pool(
        self, e: torch.Tensor, index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = e.float()
        sums = e.new_zeros(e.shape[0], self.max_concepts + 1, e.shape[-1]).scatter_add(
            1, index.unsqueeze(-1).expand_as(e), e
        )
        counts = e.new_zeros(sums.shape[:2]).scatter_add(
            1, index, torch.ones_like(index, dtype=e.dtype)
        )
        return sums[:, :-1] / counts[:, :-1, None].clamp_min(1), counts[:, :-1] > 0

    def encode(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.embed_clusters(input_ids)
        concepts, mask = self.pool(e, self.assign(e, input_ids != self.pad_id))
        return self.to_mu(concepts), self.to_logvar(concepts).clamp(-8, 2), mask

    def latents(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, _, mask = self.encode(input_ids)
        return mu, mask

    @torch.no_grad()
    def concept_index(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.assign(self.embed_clusters(input_ids), input_ids != self.pad_id)

    def compute_cluster_loss(
        self, input_ids: torch.Tensor, patches: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        real = input_ids != self.pad_id
        e = self.embed_clusters(input_ids)
        distance = self.distance(e)
        pairs = (
            real.unsqueeze(2)
            & real.unsqueeze(1)
            & ~torch.eye(real.shape[1], dtype=torch.bool, device=real.device)
        )
        same = patches.unsqueeze(2) == patches.unsqueeze(1)
        positive, negative = pairs & same, pairs & ~same
        losses = F.binary_cross_entropy_with_logits(
            (self.cluster_threshold - distance) / self.cluster_temperature,
            same.float(),
            reduction="none",
        )
        linked = distance <= self.cluster_threshold
        index = self.assign(e, real)
        return sum(
            (losses * group).sum() / group.sum().clamp_min(1)
            for group in (positive, negative)
        ) / 2, {
            "pos": ((linked & positive).sum() / positive.sum().clamp_min(1)).item(),
            "neg": ((~linked & negative).sum() / negative.sum().clamp_min(1)).item(),
            "concepts": (index.masked_fill(~real, -1).amax(dim=1) + 1)
            .float()
            .mean()
            .item(),
            "patches": (patches.masked_fill(~real, -1).amax(dim=1) + 1)
            .float()
            .mean()
            .item(),
        }

    def decode(self, latents: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.from_latent(latents)
        x = torch.cat(
            [x, self.query_embed.weight.to(x.dtype).expand(x.shape[0], -1, -1)], dim=1
        )
        keys = F.pad(mask, (0, self.decode_len), value=True)[:, None, None, :]
        for block in self.decoder_blocks:
            x = block(x, attn_mask=keys)
        x = x[:, mask.shape[1] :]
        return self.lm_head(
            self.final_norm(x if self.ordering is None else self.ordering(x))
        )

    def prior_velocity(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        c = self.prior_time(timestep_embedding(t, self.prior_dim)).to(latents.dtype)
        x = torch.cat(
            [
                self.context_proj(context) + self.context_type,
                self.target_proj(latents) + self.target_type,
            ],
            dim=1,
        )
        keys = F.pad(context_mask, (0, latents.shape[1]), value=True)[:, None, None, :]
        for block in self.prior_blocks:
            x = block(x, c, keys)
        shift, scale = self.prior_final_modulation(c).chunk(2, dim=1)
        return self.prior_final_linear(
            modulate(self.prior_final_norm(x[:, context.shape[1] :]), shift, scale)
        )

    def _normalized_latents(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mu, mask = self.latents(input_ids)
        return (mu - self.latent_mean) / self.latent_std * mask.unsqueeze(-1), mask

    @torch.no_grad()
    def continue_slots(
        self, prefix_ids: torch.Tensor, steps: int = 24, guidance: float = 1.5
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context, context_mask = self._normalized_latents(prefix_ids)
        context = torch.cat([context, self.null_context.expand_as(context)])
        context_mask = torch.cat([context_mask, torch.ones_like(context_mask)])
        latents = torch.randn(
            prefix_ids.shape[0],
            self.max_concepts,
            self.latent_dim + 1,
            device=prefix_ids.device,
        )
        for step in range(steps):
            conditional, unconditional = self.prior_velocity(
                latents.repeat(2, 1, 1),
                torch.full(context.shape[:1], step / steps, device=context.device),
                context,
                context_mask,
            ).chunk(2)
            latents = (
                latents
                + (unconditional + guidance * (conditional - unconditional)) / steps
            )
        return (
            latents[..., :-1] * self.latent_std + self.latent_mean,
            latents[..., -1] > 0,
        )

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
    def readout(self, latents, mask):
        return [
            self.collapse(row)
            for row in self.decode(latents, mask).argmax(dim=-1).tolist()
        ]

    def compute_ae_loss(self, token_lists):
        input_ids = self._prepare_batch(token_lists)
        mu, logvar, mask = self.encode(input_ids)

        z = reparameterize(mu, logvar) if self.training else mu
        if self.training and self.decoder_noise > 0:
            z = z + self.decoder_noise * mu[mask].std(
                dim=0
            ).detach() * torch.randn_like(z)

        logits = self.decode(z, mask)
        predictions = logits.argmax(dim=-1)
        ce = self.reconstruction_loss(logits, input_ids)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())[mask].mean(dim=0)
        concepts = mask.sum(dim=1).float().mean()

        return ce + self.kl_weight * kl.clamp_min(
            self.free_bits
        ).sum() * concepts / self.max_len, {
            "ce": ce.item(),
            "kl": (kl.sum() * concepts).item(),
            "concepts": concepts.item(),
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
                mu[mask]
                for mu, mask in (
                    self.latents(
                        self._prepare_batch(token_lists[start : start + batch_size])
                    )
                    for start in range(0, min(limit, len(token_lists)), batch_size)
                )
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
        prefix_ids, window_ids = self.split_batch(token_lists)
        with torch.no_grad():
            latents, mask = self._normalized_latents(window_ids)
            target = torch.cat(
                [latents, mask.unsqueeze(-1).to(latents.dtype) * 2 - 1], dim=-1
            )
            context, context_mask = self._normalized_latents(prefix_ids)

        dropped = (
            torch.rand(context.shape[0], 1, device=context.device)
            < self.context_dropout
        )
        context = torch.where(
            dropped.unsqueeze(-1), self.null_context.to(context.dtype), context
        )
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        loss = F.mse_loss(
            self.prior_velocity(
                noise + t.view(-1, 1, 1) * (target - noise),
                t,
                context,
                context_mask | dropped,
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
        mu, mask = self.latents(input_ids)
        curve = {
            eps: self.reconstruction_loss(
                self.decode(mu + eps * self.latent_std * torch.randn_like(mu), mask),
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
        def gap(latents, mask, other, other_mask):
            return (
                ((latents - other) / self.latent_std)
                .pow(2)
                .mean(dim=-1)[mask & other_mask]
                .mean()
                .item()
            )

        def accuracy(latents, mask):
            readouts = self.readout(latents, mask)
            return {
                "copy_rate": sum(
                    sum(a == b for a, b in zip(written, prefix)) / max(len(prefix), 1)
                    for written, prefix in zip(readouts, prefixes)
                )
                / len(readouts),
                "length": sum(len(written) for written in readouts) / len(readouts),
                "gap": gap(*self.latents(self._prepare_batch(readouts)), latents, mask),
            }

        was_training = self.training
        self.eval()
        keep = self.max_len // 2
        context_ids, target_ids = self.split_batch(token_lists, keep)
        prefixes = [self.strip(row) for row in context_ids.tolist()]
        target, target_mask = self.latents(target_ids)
        sampled, sampled_mask = self.continue_slots(context_ids, steps, guidance)

        report = {
            "oracle": accuracy(target, target_mask),
            "sampled": accuracy(sampled, sampled_mask),
            "latent_mse": gap(sampled, sampled_mask, target, target_mask),
            "mismatched_mse": gap(
                sampled, sampled_mask, target.roll(1, 0), target_mask.roll(1, 0)
            ),
            "count_error": (sampled_mask.sum(dim=1) - target_mask.sum(dim=1))
            .abs()
            .float()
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
            *self.continue_slots(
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


class CharLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        hidden: int,
        num_heads: int,
        num_layers: int,
        max_len: int,
        pad_id: int,
        value_free: bool = False,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.entropy_threshold = 0.0
        self.embed_tokens, self.pos_embed = char_embeddings(vocab_size, dim, max_len)
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, hidden, num_heads, value_free=value_free)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = embed(self.embed_tokens, self.pos_embed, input_ids)
        causal = torch.ones(
            input_ids.shape[1], input_ids.shape[1], dtype=torch.bool, device=x.device
        ).tril()
        for block in self.blocks:
            x = block(x, attn_mask=causal)
        return self.lm_head(self.final_norm(x))

    def compute_loss(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
        logits = self(input_ids)[:, :-1]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            input_ids[:, 1:].reshape(-1),
            ignore_index=self.pad_id,
        )
        return loss, {"ce": loss.item()}

    @torch.no_grad()
    def entropy(self, input_ids: torch.Tensor) -> torch.Tensor:
        log_probs = self(input_ids)[:, :-1].float().log_softmax(dim=-1)
        return F.pad(-(log_probs.exp() * log_probs).sum(dim=-1), (1, 0), value=math.inf)

    @torch.no_grad()
    def patches(self, input_ids: torch.Tensor) -> torch.Tensor:
        return (self.entropy(input_ids) > self.entropy_threshold).cumsum(dim=1) - 1

    @torch.no_grad()
    def fit_threshold(self, batches, patch_size: float) -> None:
        self.entropy_threshold = (
            torch.cat(
                [
                    self.entropy(input_ids)[:, 1:][input_ids[:, 1:] != self.pad_id]
                    for input_ids in batches
                ]
            )
            .quantile(1 - 1 / patch_size)
            .item()
        )


def build_teacher(config, tokenizer) -> CharLM:
    return CharLM(
        vocab_size=len(tokenizer),
        dim=config.dim,
        hidden=config.hidden,
        num_heads=config.num_heads,
        num_layers=config.num_teacher_blocks,
        max_len=config.max_len,
        pad_id=tokenizer.pad_token_id,
        value_free=config.value_free,
    ).to(config.device)


def build_model(config, tokenizer) -> Diffuser:
    model = Diffuser(
        vocab_size=len(tokenizer),
        dim=config.dim,
        hidden=config.hidden,
        num_heads=config.num_heads,
        num_encoder_layers=config.num_cluster_blocks,
        num_decoder_layers=config.num_decoder_blocks,
        ordering_tau=config.ordering_tau,
        max_len=config.max_len,
        max_concepts=config.max_concepts,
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
    model.cluster_metric = config.cluster_metric
    model.cluster_threshold = config.cluster_threshold
    model.cluster_temperature = config.cluster_temperature
    return model
