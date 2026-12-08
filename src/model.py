import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def zero_init_modulation(dim, num_chunks):
    linear = nn.Linear(dim, num_chunks * dim, bias=True)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    return nn.Sequential(nn.SiLU(), linear)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def advance(progress, gap, steps):
    return list(
        itertools.accumulate(
            progress,
            lambda before, p: max(
                p, min(p + 1 / steps, 1.0 if before >= 1 - 1e-6 else before - gap, 1.0)
            ),
            initial=1.0,
        )
    )[1:]


def reparameterize(mu, logvar):
    return mu + torch.randn_like(mu) * (0.5 * logvar).exp()


def minimax(distance):
    for _ in range(math.ceil(math.log2(distance.shape[-1]))):
        distance = torch.maximum(distance.unsqueeze(-1), distance.unsqueeze(-3)).amin(
            dim=-2
        )
    return distance


def block_min(distance, groups, count):
    return distance.new_full((len(distance), count, count), math.inf).scatter_reduce(
        1,
        groups.unsqueeze(2).expand(-1, -1, count),
        distance.new_full((*groups.shape, count), math.inf).scatter_reduce(
            2, groups.unsqueeze(1).expand_as(distance), distance, "amin"
        ),
        "amin",
    )


def spawn(state, slot, child):
    return torch.cat([state, state[:, :1]], dim=1).scatter(
        1,
        slot.view(*slot.shape, *[1] * (child.dim() - 2)).expand_as(child),
        child,
    )[:, : state.shape[1]]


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
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        cos, sin = rope_tables(seq_len, self.head_dim, x.device, x.dtype)
        if positions is not None:
            cos, sin = cos[positions].unsqueeze(-3), sin[positions].unsqueeze(-3)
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
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        cos, sin = rope_tables(seq_len, self.head_dim, x.device, x.dtype)
        if positions is not None:
            cos, sin = cos[positions].unsqueeze(-3), sin[positions].unsqueeze(-3)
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
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.modulation is None:
            x = x + self.attn(self.ln1(x), attn_mask, positions)
            return x + self.mlp(self.ln2(x))

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(
            modulate(self.ln1(x), shift_msa, scale_msa), attn_mask, positions
        )
        return x + gate_mlp * self.mlp(modulate(self.ln2(x), shift_mlp, scale_mlp))


class ValueHead(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        dim: int,
        hidden: int,
        num_heads: int,
        num_layers: int,
        value_free: bool = False,
    ):
        super().__init__()
        self.proj = nn.Linear(latent_dim, dim)
        self.token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, hidden, num_heads, value_free=value_free)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 1)

    def forward(self, latents: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [self.token.expand(len(latents), -1, -1), self.proj(latents)], dim=1
        )
        keys = F.pad(mask, (1, 0), value=True)[:, None, None, :]
        for block in self.blocks:
            x = block(x, attn_mask=keys)
        return self.out(self.norm(x[:, 0])).squeeze(-1).float()


class RankHead(ValueHead):
    def forward(self, latents: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, passages, slots, _ = latents.shape
        x = torch.cat(
            [
                self.token.unsqueeze(1).expand(batch_size, passages, -1, -1),
                self.proj(latents),
            ],
            dim=2,
        ).flatten(1, 2)
        owner = torch.arange(passages, device=x.device).repeat_interleave(slots + 1)
        across = F.pad(mask, (1, 0), value=True).flatten(1)[:, None, None, :]
        within = across & (owner.unsqueeze(1) == owner.unsqueeze(0))
        positions = torch.arange(slots + 1, device=x.device).repeat(passages)
        for i, block in enumerate(self.blocks):
            x = block(x, attn_mask=across if i % 2 else within, positions=positions)
        return (
            self.out(self.norm(x.view(batch_size, passages, slots + 1, -1)[:, :, 0]))
            .squeeze(-1)
            .float()
        )


class BlockHead(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        dim: int,
        num_heads: int,
        num_layers: int,
        block: int,
        value_free: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.cond, self.proj = nn.Linear(cond_dim, dim), nn.Linear(latent_dim, dim)
        self.slot = nn.Parameter(torch.randn(1, block, dim) * 0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(
                dim, dim * 4, num_heads, conditional=True, value_free=value_free
            )
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.modulation = zero_init_modulation(dim, 2)
        self.out = nn.Linear(dim, latent_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        h: torch.Tensor,
        recompute: bool = False,
    ) -> torch.Tensor:
        c = self.cond(h).unsqueeze(1) + self.time(
            timestep_embedding(t * 1000, self.dim)
        )
        z = self.proj(x) + self.slot
        for block in self.blocks:
            z = (
                checkpoint(block, z, c, use_reentrant=False)
                if recompute
                else block(z, c)
            )
        shift, scale = self.modulation(c).chunk(2, dim=-1)
        return self.out(modulate(self.norm(z), shift, scale))


class ConceptPrior(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        dim: int,
        num_heads: int,
        num_layers: int,
        head_dim: int,
        num_head_layers: int,
        block: int,
        memory_slots: int,
        value_free: bool = False,
    ):
        super().__init__()
        self.target_proj = nn.Linear(latent_dim, dim)
        self.memory_proj, self.visible_proj = (nn.Linear(dim, dim) for _ in range(2))
        nn.init.zeros_(self.visible_proj.weight)
        nn.init.zeros_(self.visible_proj.bias)
        self.memory, self.start = (
            nn.Parameter(torch.randn(1, slots, dim) * 0.02)
            for slots in (memory_slots, 1)
        )
        self.query_type, self.visible_type, self.target_type = (
            nn.Parameter(torch.zeros(1, 1, dim)) for _ in range(3)
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, dim * 4, num_heads, value_free=value_free)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.stop = nn.Linear(dim, 1)
        self.head = BlockHead(
            latent_dim, dim, head_dim, num_heads, num_head_layers, block, value_free
        )

    def initial(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.memory.expand(batch, -1, -1), torch.ones(
            batch, self.memory.shape[1], dtype=torch.bool, device=self.memory.device
        )

    def forward(
        self,
        state: torch.Tensor,
        state_mask: torch.Tensor,
        targets: torch.Tensor,
        target_mask: torch.Tensor,
        blind: torch.Tensor | None = None,
        recompute: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, width = state_mask.shape
        slots, steps = self.memory.shape[1], targets.shape[1] + 1
        x = torch.cat(
            [
                state,
                self.start.expand(batch, -1, -1),
                self.target_proj(targets) + self.target_type,
                state[:, :slots] + self.query_type,
            ],
            dim=1,
        )
        index = torch.arange(x.shape[1], device=x.device)
        kind = (index >= width).long() + (index >= width + steps).long()
        row, key = kind.unsqueeze(1), kind.unsqueeze(0)
        blind = (
            torch.zeros(batch, dtype=torch.bool, device=x.device)
            if blind is None
            else blind
        )
        mask = (
            (
                ((key == 0) & (row != 1))
                | ((key == 0) & (row == 1) & ~blind.view(-1, 1, 1))
                | (
                    (key == 1)
                    & (row != 0)
                    & ((index.unsqueeze(1) >= index) | (row == 2))
                )
                | ((key == 2) & (row == 2))
            )
            & torch.cat(
                [
                    state_mask,
                    F.pad(target_mask, (1, 0), value=True),
                    state_mask[:, :slots],
                ],
                dim=1,
            ).unsqueeze(1)
            | torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        ).unsqueeze(1)
        filled = state_mask.sum(dim=1, keepdim=True)
        positions = torch.cat(
            [
                index[:width].expand(batch, -1),
                filled + index[:steps],
                filled + target_mask.sum(dim=1, keepdim=True) + 1 + index[:slots],
            ],
            dim=1,
        )
        for block in self.blocks:
            x = (
                checkpoint(block, x, None, mask, positions, use_reentrant=False)
                if recompute
                else block(x, attn_mask=mask, positions=positions)
            )
        x = self.norm(x)
        hidden = x[:, width : width + steps]
        return (
            hidden,
            torch.cat(
                [
                    self.memory_proj(x[:, width + steps :]).float(),
                    self.target_proj(targets)
                    + self.visible_proj(hidden[:, 1:])
                    + self.visible_type,
                ],
                dim=1,
            ),
            torch.cat([state_mask[:, :slots], target_mask], dim=1),
        )


class Diffuser(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        hidden: int,
        num_heads: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        max_len: int,
        max_concepts: int,
        decode_len: int,
        alignment: str,
        latent_dim: int,
        prior_dim: int,
        num_prior_layers: int,
        head_dim: int,
        num_head_layers: int,
        prior_block: int,
        memory_slots: int,
        prior_chunks: int,
        num_value_layers: int,
        num_rank_layers: int,
        value_windows: int,
        pad_id: int,
        eos_id: int,
        boundary_ids: tuple[int, ...],
        value_free: bool = False,
    ):
        super().__init__()
        self.latent_dim, self.prior_dim = latent_dim, prior_dim
        self.prior_block, self.prior_emit = prior_block, prior_block
        self.prior_chunks = prior_chunks
        self.max_len, self.max_concepts = max_len, max_concepts
        self.value_windows = value_windows
        self.decode_len, self.alignment = decode_len, alignment
        assert alignment in ("fixed", "ctc", "tree")
        assert alignment == "ctc" or decode_len == max_len
        assert alignment != "tree" or num_decoder_layers > math.log2(max_len)
        self.pad_id, self.eos_id, self.boundary_ids = pad_id, eos_id, set(boundary_ids)
        self.space_id = boundary_ids[0]

        self.kl_weight = 0.0
        self.ctc_weight = 1.0
        self.free_bits = 0.05
        self.decoder_noise = 0.2
        self.cluster_metric = "cosine"
        self.cluster_threshold = 0.5
        self.cluster_temperature = 0.1
        self.grouping_weight = 1.0
        self.rate_weight = 0.1
        self.fork_temperature = 0.1
        self.concept_cost = 0.0

        self.embed_tokens, self.pos_embed = char_embeddings(vocab_size, dim, max_len)
        self.query_embed, self.offset_embed = (
            nn.Embedding(decode_len, dim),
            nn.Embedding(max_len, dim),
        )
        self.end_token = nn.Parameter(torch.randn(1, 1, dim))
        self.order_embed = nn.Embedding(max_concepts, dim)
        self.fork_threshold = nn.Parameter(torch.zeros(num_decoder_layers))
        self.key_head = nn.Linear(dim, 1)
        nn.init.zeros_(self.key_head.weight)
        self.encoder_blocks, self.decoder_blocks = (
            nn.ModuleList(
                TransformerBlock(dim, hidden, num_heads, value_free=value_free)
                for _ in range(depth)
            )
            for depth in (num_encoder_layers, num_decoder_layers)
        )
        self.cluster_norm = nn.LayerNorm(dim)

        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        self.to_mu, self.to_logvar = (nn.Linear(dim, latent_dim) for _ in range(2))
        self.from_latent = nn.Linear(latent_dim, dim)
        self.span_embed = nn.Embedding(max_len + 1, dim)
        self.span_head = nn.Sequential(
            nn.Linear(latent_dim, dim), nn.GELU(), nn.Linear(dim, max_len)
        )
        nn.init.zeros_(self.to_logvar.weight)
        nn.init.constant_(self.to_logvar.bias, -4.0)
        nn.init.zeros_(self.span_embed.weight)

        self.context_dropout = 0.1
        self.churn = 1.0
        self.sampler_warp = 0.0
        self.prior = ConceptPrior(
            latent_dim,
            prior_dim,
            num_heads,
            num_prior_layers,
            head_dim,
            num_head_layers,
            prior_block,
            memory_slots,
            value_free,
        )

        self.value_head, self.rank_head = (
            head(latent_dim, dim, hidden, num_heads, depth, value_free)
            for head, depth in (
                (ValueHead, num_value_layers),
                (RankHead, num_rank_layers),
            )
        )

        self.register_buffer("latent_mean", torch.zeros(latent_dim))
        self.register_buffer("latent_std", torch.ones(latent_dim))
        self.register_buffer("bank", torch.zeros(0, latent_dim), persistent=False)

    def phase_parameters(self, phase: str) -> list[nn.Parameter]:
        prior_ids, cluster_ids, latent_ids, value_ids, rank_ids = (
            {id(p) for module in modules for p in module.parameters()}
            for modules in (
                (self.prior,),
                (
                    self.embed_tokens,
                    self.pos_embed,
                    self.encoder_blocks,
                    self.cluster_norm,
                ),
                (self.to_mu, self.to_logvar, self.span_embed),
                (self.value_head,),
                (self.rank_head,),
            )
        )
        ae_ids = {id(p) for p in self.parameters()} - prior_ids - value_ids - rank_ids
        selected = {
            "prior": prior_ids,
            "clusters": cluster_ids,
            "value": value_ids,
            "rank": rank_ids,
            "ae": ae_ids,
            "decoder": ae_ids - cluster_ids - latent_ids,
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
            index = self.number(torch.where(real, linked.argmax(dim=-1), 0), real)
            crowded = index.masked_fill(~real, -1).amax(dim=1) >= self.max_concepts
            if not crowded.any():
                return index
            threshold = torch.where(crowded.view(-1, 1, 1), threshold * 1.5, threshold)

    def number(self, roots: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        first = (roots == torch.arange(real.shape[1], device=real.device)) & real
        return torch.where(
            real, (first.cumsum(dim=1) - 1).gather(1, roots), self.max_concepts
        )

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

    def spans(self, index: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        ends = real.sum(dim=1, keepdim=True)
        starts = (
            index.new_full((index.shape[0], self.max_concepts + 1), self.max_len)
            .scatter_reduce(
                1,
                index,
                torch.arange(index.shape[1], device=index.device).expand_as(index),
                "amin",
            )[:, :-1]
            .minimum(ends)
        )
        return torch.cat([starts[:, 1:], ends], dim=1) - starts

    def summarize(
        self, e: torch.Tensor, index: torch.Tensor, real: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        concepts, mask = self.pool(e, index)
        spans = self.spans(index, real)
        concepts = concepts + self.span_embed(spans)
        return (
            self.to_mu(concepts),
            self.to_logvar(concepts).clamp(-8, 2),
            mask,
            spans,
        )

    def encode(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e, real = self.embed_clusters(input_ids), input_ids != self.pad_id
        return self.summarize(e, self.assign(e, real), real)

    def latents(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, _, mask, _ = self.encode(input_ids)
        return mu, mask

    def predict_spans(self, latents: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.alignment == "tree":
            _, _, output, root, *_ = self.grow(latents, mask)
            return torch.zeros_like(mask, dtype=torch.long).scatter_add(
                1, root, output.long()
            )
        return (self.span_head(latents).argmax(dim=-1) + 1) * mask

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
        count = int(patches[real].max()) + 1
        owner = patches.masked_fill(~real, 0)
        bridged = minimax(
            block_min(distance, patches.masked_fill(~real, count), count + 1)[
                :, :count, :count
            ]
        )[
            torch.arange(len(owner), device=owner.device).view(-1, 1, 1),
            owner.unsqueeze(2),
            owner.unsqueeze(1),
        ]
        losses = F.binary_cross_entropy_with_logits(
            (self.cluster_threshold - torch.where(same, distance, bridged))
            / self.cluster_temperature,
            same.float(),
            reduction="none",
        )
        index = self.assign(e, real)
        together = index.unsqueeze(2) == index.unsqueeze(1)
        return sum(
            (losses * group).sum() / group.sum().clamp_min(1)
            for group in (positive, negative)
        ) / 2, {
            "pos": ((together & positive).sum() / positive.sum().clamp_min(1)).item(),
            "neg": ((~together & negative).sum() / negative.sum().clamp_min(1)).item(),
            "concepts": (index.masked_fill(~real, -1).amax(dim=1) + 1)
            .float()
            .mean()
            .item(),
            "patches": (patches.masked_fill(~real, -1).amax(dim=1) + 1)
            .float()
            .mean()
            .item(),
        }

    def grow(
        self,
        latents: torch.Tensor,
        mask: torch.Tensor,
        spans: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        batch, width = mask.shape[0], self.max_concepts + self.max_len
        slots = torch.arange(width, device=mask.device)
        forced = spans is not None
        spans = spans if forced else torch.zeros_like(mask, dtype=torch.long)
        low, high = (
            F.pad(edge, (0, self.max_len))
            for edge in (spans.cumsum(dim=1) - spans, spans.cumsum(dim=1))
        )
        x = F.pad(
            self.from_latent(latents) + self.order_embed.weight, (0, 0, 0, self.max_len)
        )
        alive = F.pad(mask, (0, self.max_len))
        root = F.pad(slots[: self.max_concepts].expand(batch, -1), (0, self.max_len))
        own = torch.full_like(root, self.max_len)
        count = torch.full((batch, 1), self.max_concepts, device=mask.device)
        cost = torch.zeros(batch, device=mask.device)
        wrong = torch.zeros_like(spans)
        for threshold, block in zip(self.fork_threshold, self.decoder_blocks):
            y = block(
                x,
                attn_mask=F.pad(alive[:, 1:], (1, 0), value=True)[:, None, None, :],
                positions=root,
            )
            logit = (
                (y - x).float().pow(2).mean(dim=-1).clamp_min(1e-12).log() / 2
                - threshold
            ) / self.fork_temperature
            fork = alive & ((high > low) if forced else (logit > 0))
            if forced:
                cost = cost + (
                    F.binary_cross_entropy_with_logits(
                        logit, fork.float(), reduction="none"
                    )
                    * alive
                ).sum(dim=1)
                wrong = wrong.scatter_add(
                    1, root, (alive & ((logit > 0) != fork)).long()
                )
            fork = fork & (count + fork.cumsum(dim=1) <= width)
            slot = torch.where(fork, count + fork.cumsum(dim=1) - 1, width)
            middle = (low + high + 1) // 2
            x = spawn(torch.where((fork | ~alive).unsqueeze(-1), x, y), slot, y)
            alive = spawn(alive, slot, torch.ones_like(alive))
            root, own, low, high = (
                spawn(state, slot, child)
                for state, child in (
                    (root, root),
                    (own, low),
                    (torch.where(fork, middle, low), low + 1),
                    (high, middle),
                )
            )
            count = count + fork.sum(dim=1, keepdim=True)
        h = self.final_norm(x)
        return (
            self.lm_head(h),
            self.key_head(h).squeeze(-1).float() * self.max_len,
            alive & (slots >= self.max_concepts),
            root,
            own,
            cost,
            wrong,
        )

    def blank(self, logits: torch.Tensor, length: int) -> torch.Tensor:
        return (
            F.one_hot(
                torch.full((len(logits), length), self.pad_id, device=logits.device),
                logits.shape[-1],
            )
            * 10
            - 10
        ).to(logits.dtype)

    def tree_layout(
        self, latents: torch.Tensor, mask: torch.Tensor, spans: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, keys, output, _, own, forks, wrong = self.grow(latents, mask, spans)
        place = torch.where(output, own, self.max_len)
        gaps = (
            keys.new_zeros(len(keys), self.max_len + 1)
            .scatter(1, place, keys)[:, : self.max_len]
            .diff(dim=1)
        )
        pairs = (
            torch.arange(self.max_len - 1, device=gaps.device)
            < spans.sum(dim=1, keepdim=True) - 1
        )
        return (
            self.blank(logits, self.max_len + 1).scatter(
                1, place.unsqueeze(-1).expand_as(logits), logits
            )[:, : self.max_len],
            forks + (F.softplus(-gaps) * pairs).sum(dim=1),
            wrong == 0,
            (gaps > 0)[pairs],
        )

    def sort_tree(
        self, logits: torch.Tensor, keys: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        order = keys.masked_fill(~output, math.inf).argsort(dim=1)[:, : self.max_len]
        return torch.where(
            output.gather(1, order).unsqueeze(-1),
            logits.gather(1, order.unsqueeze(-1).expand(-1, -1, logits.shape[-1])),
            self.blank(logits, self.max_len),
        )

    def decode(
        self,
        latents: torch.Tensor,
        mask: torch.Tensor,
        spans: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.alignment == "tree":
            return (
                self.sort_tree(*self.grow(latents, mask)[:3])
                if spans is None
                else self.tree_layout(latents, mask, spans)[0]
            )
        anchors = F.pad(
            (self.predict_spans(latents, mask) if spans is None else spans).cumsum(
                dim=1
            ),
            (1, 0),
        )
        positions = (
            torch.arange(self.decode_len, device=latents.device)
            * self.max_len
            // self.decode_len
        )
        owner = (anchors.unsqueeze(1) <= positions.view(1, -1, 1)).sum(dim=-1) - 1
        tokens = self.from_latent(latents)
        tokens = torch.cat(
            [tokens, self.end_token.to(tokens.dtype).expand(tokens.shape[0], -1, -1)],
            dim=1,
        )
        x = (
            tokens.gather(1, owner.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
            + self.offset_embed(positions - anchors.gather(1, owner))
            + self.query_embed.weight
        )
        for block in self.decoder_blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

    def warp(self, progress: torch.Tensor) -> torch.Tensor:
        return progress + self.sampler_warp * torch.sin(2 * math.pi * progress) / (
            2 * math.pi
        )

    def _normalized_latents(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mu, mask = self.latents(input_ids)
        return (mu - self.latent_mean) / self.latent_std * mask.unsqueeze(-1), mask

    @torch.no_grad()
    def sample_block(
        self, hidden: torch.Tensor, steps: int, guidance: float
    ) -> torch.Tensor:
        x = torch.randn(
            len(hidden) // 2, self.prior_block, self.latent_dim, device=hidden.device
        )
        progress = [0.0] * self.prior_block
        while progress[self.prior_emit - 1] < 1 - 1e-6:
            advanced = advance(progress, 1 / self.prior_emit, steps)
            t, after = (
                self.warp(torch.tensor(p, device=x.device))
                for p in (progress, advanced)
            )
            conditional, unconditional = (
                self.prior.head(x.repeat(2, 1, 1), t.expand(len(hidden), -1), hidden)
                .float()
                .chunk(2)
            )
            velocity = unconditional + guidance * (conditional - unconditional)
            clean = x + (1 - t).view(1, -1, 1) * velocity
            noise = clean - velocity
            noise = (
                1 - self.churn**2
            ) ** 0.5 * noise + self.churn * torch.randn_like(noise)
            x = torch.where(
                torch.tensor(
                    [a > p for a, p in zip(advanced, progress)], device=x.device
                ).view(1, -1, 1),
                after.view(1, -1, 1) * clean + (1 - after).view(1, -1, 1) * noise,
                x,
            )
            progress = advanced
        return x[:, : self.prior_emit]

    @torch.no_grad()
    def sample_chunk(
        self,
        state: torch.Tensor,
        state_mask: torch.Tensor,
        steps: int,
        guidance: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, limit = len(state), self.max_concepts // 2
        new = state.new_zeros(batch, 0, self.latent_dim)
        count = torch.full((batch,), limit, device=state.device)
        blind = torch.arange(2 * batch, device=state.device) >= batch
        while new.shape[1] < limit:
            hidden = self.prior(
                state.repeat(2, 1, 1),
                state_mask.repeat(2, 1),
                new.repeat(2, 1, 1),
                torch.ones(
                    2 * batch, new.shape[1], dtype=torch.bool, device=state.device
                ),
                blind,
            )[0]
            stops = self.prior.stop(hidden[:batch]).squeeze(-1) > 0
            count = count.minimum(
                torch.where(
                    stops, torch.arange(stops.shape[1], device=stops.device), limit
                ).amin(dim=1)
            )
            if bool((count <= new.shape[1]).all()):
                break
            new = torch.cat(
                [new, self.sample_block(hidden[:, -1], steps, guidance)], dim=1
            )
        width = max(int(count.max()), 1)
        return (
            F.pad(new, (0, 0, 0, width))[:, :width],
            torch.arange(width, device=new.device) < count.unsqueeze(1),
        )

    @staticmethod
    def compact(
        state: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = int(mask.sum(dim=1).max())
        return state[:, :width], mask[:, :width]

    @staticmethod
    def merge(keep, new, old) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(state.shape[1] for state, _ in (new, old))
        (state, mask), (other, other_mask) = (
            (F.pad(s, (0, 0, 0, width - s.shape[1])), F.pad(m, (0, width - m.shape[1])))
            for s, m in (new, old)
        )
        return Diffuser.compact(
            torch.where(keep.view(-1, 1, 1), state, other),
            torch.where(keep.view(-1, 1), mask, other_mask),
        )

    def chunk(self, tokens) -> list[list]:
        tokens, size, chunks, end = list(tokens), self.max_len // 2, [], len(tokens)
        while end > 0:
            start = next(
                (
                    s
                    for s in range(max(end - size, 0), end)
                    if s == 0 or tokens[s - 1] in self.boundary_ids
                ),
                end - size,
            )
            chunks.append(tokens[start:end])
            end = start
        return chunks[::-1]

    def chunks(self, tokens) -> list[list]:
        size = self.max_len // 2
        offset = int(
            torch.randint(max(len(tokens) - self.prior_chunks * size, 0) + 1, ())
        )
        window = list(tokens[offset : offset + (self.prior_chunks + 1) * size])
        ends = [
            i + 1 for i, token in enumerate(window) if token in self.boundary_ids
        ] + [len(window)]
        position = 0 if offset == 0 else ends[0]
        limit, chunks = position + int(torch.randint(1, size + 1, ())), []
        while position < len(window) and len(chunks) < self.prior_chunks:
            end = max(
                (e for e in ends if position < e <= limit),
                default=min(next(e for e in ends if e > position), position + size),
            )
            chunks.append(window[position:end])
            position, limit = end, end + size
        return chunks

    @torch.no_grad()
    def encode_chunks(
        self, chunk_lists
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.embed_tokens.weight.device
        count = max(max(map(len, chunk_lists), default=0), 1)
        present = torch.arange(count, device=device) < torch.tensor(
            [len(chunks) for chunks in chunk_lists], device=device
        ).unsqueeze(1)
        if not (flat := [chunk for chunks in chunk_lists for chunk in chunks]):
            return (
                torch.zeros(len(chunk_lists), count, 1, self.latent_dim, device=device),
                torch.zeros_like(present).unsqueeze(-1),
                present,
            )
        latents, mask = self._normalized_latents(
            self._prepare_batch(flat, add_eos=False)
        )
        width = max(int(mask.sum(dim=1).max()), 1)
        index = present.flatten().nonzero().squeeze(1)
        return (
            latents.new_zeros(len(chunk_lists) * count, width, self.latent_dim)
            .index_copy(0, index, latents[:, :width])
            .view(len(chunk_lists), count, width, -1),
            mask.new_zeros(len(chunk_lists) * count, width)
            .index_copy(0, index, mask[:, :width])
            .view(len(chunk_lists), count, width),
            present,
        )

    def chain(
        self,
        latents: torch.Tensor,
        mask: torch.Tensor,
        present: torch.Tensor,
        scored: torch.Tensor | None = None,
        progress: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        blind: torch.Tensor | None = None,
        recompute: bool = False,
    ) -> tuple[list, torch.Tensor, torch.Tensor]:
        state, state_mask = self.prior.initial(len(present))
        totals = [latents.new_zeros(len(present)) for _ in range(4)]
        for k in range(present.shape[1]):
            hidden, after, after_mask = self.prior(
                state,
                state_mask,
                latents[:, k],
                mask[:, k],
                None if blind is None else blind[:, k],
                recompute,
            )
            if progress is not None and bool(
                (rows := present[:, k] & (scored <= k)).any()
            ):
                totals = [
                    total + value * rows
                    for total, value in zip(
                        totals,
                        self.block_errors(
                            hidden,
                            latents[:, k],
                            mask[:, k] & rows.unsqueeze(1),
                            progress[:, k],
                            noise[:, k],
                            recompute,
                        ),
                    )
                ]
            state, state_mask = self.merge(
                present[:, k], (after, after_mask), (state, state_mask)
            )
        return totals, state, state_mask

    @torch.no_grad()
    def begin(self, chunk_lists) -> tuple[torch.Tensor, ...]:
        latents, mask, present = self.encode_chunks(chunk_lists)
        _, state, state_mask = self.chain(latents, mask, present)
        rows = torch.arange(len(present), device=present.device)
        last = (present.sum(dim=1) - 1).clamp_min(0)
        return (
            state,
            state_mask,
            latents[rows, last],
            mask[rows, last] & present.any(dim=1, keepdim=True),
        )

    def split(self, thread) -> list:
        return [
            (state[mask], last[last_mask])
            for state, mask, last, last_mask in zip(*thread)
        ]

    def join(self, rows) -> tuple[torch.Tensor, ...]:
        return tuple(
            part
            for sequences in zip(*rows)
            for padded in [nn.utils.rnn.pad_sequence(list(sequences), batch_first=True)]
            for part in (
                padded,
                torch.arange(padded.shape[1], device=padded.device)
                < torch.tensor(
                    [len(s) for s in sequences], device=padded.device
                ).unsqueeze(1),
            )
        )

    def pack(
        self,
        first: torch.Tensor,
        first_mask: torch.Tensor,
        second: torch.Tensor,
        second_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = second_mask.sum(dim=1, keepdim=True)
        have = first_mask.sum(dim=1, keepdim=True)
        start = have.minimum(self.max_concepts - count)
        slots = torch.arange(self.max_concepts, device=count.device)
        first, second = (
            latents.gather(
                1,
                index.clamp(0, latents.shape[1] - 1)
                .unsqueeze(-1)
                .expand(-1, -1, self.latent_dim),
            )
            for latents, index in (
                (F.pad(first, (0, 0, 0, self.max_concepts)), slots + have - start),
                (F.pad(second, (0, 0, 0, self.max_concepts)), slots - start),
            )
        )
        return (
            torch.where((slots < start).unsqueeze(-1), first, second),
            slots < start + count,
            start,
        )

    @torch.no_grad()
    def render(
        self,
        last: torch.Tensor,
        last_mask: torch.Tensor,
        new: torch.Tensor,
        mask: torch.Tensor,
        temperature: float = 0.0,
    ) -> list:
        latents, packed, start = self.pack(last, last_mask, new, mask)
        latents = latents * self.latent_std + self.latent_mean
        if self.alignment == "tree":
            logits, keys, output, root, *_ = self.grow(latents, packed)
            logits = self.sort_tree(logits, keys, output & (root >= start))
            cut = [0] * len(latents)
        else:
            logits = self.decode(latents, packed)
            cut = (
                (
                    self.predict_spans(latents, packed)
                    * (torch.arange(packed.shape[1], device=packed.device) < start)
                )
                .sum(dim=1)
                .tolist()
            )
        token_ids = (
            torch.multinomial(
                F.softmax(logits.float() / temperature, dim=-1).view(
                    -1, logits.size(-1)
                ),
                1,
            )
            .view(logits.shape[:2])
            .tolist()
            if temperature > 0
            else logits.argmax(dim=-1).tolist()
        )
        return [
            (
                written + [self.space_id]
                if written and written[-1] not in self.boundary_ids
                else written
            )
            for written in (self.collapse(ids)[c:] for ids, c in zip(token_ids, cut))
        ]

    @torch.no_grad()
    def write(
        self,
        thread,
        steps: int = 24,
        guidance: float = 1.5,
        temperature: float = 0.0,
        snap: bool = True,
    ) -> tuple[tuple, list]:
        state, state_mask, last, last_mask = thread
        new, mask = self.sample_chunk(state, state_mask, steps, guidance)
        if snap and len(self.bank):
            new = self.snap(new, mask)
        return (
            *self.compact(*self.prior(state, state_mask, new, mask)[1:]),
            new,
            mask,
        ), self.render(last, last_mask, new, mask, temperature)

    @torch.no_grad()
    def continue_slots(
        self, prefix_ids: torch.Tensor, steps: int = 24, guidance: float = 1.5
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state, state_mask, last, last_mask = self.begin(
            [self.chunk(self.strip(row)) for row in prefix_ids.tolist()]
        )
        latents, mask, _ = self.pack(
            last, last_mask, *self.sample_chunk(state, state_mask, steps, guidance)
        )
        return latents * self.latent_std + self.latent_mean, mask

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

    def forced_alignment(self, input_ids):
        return torch.full(
            (input_ids.shape[0], self.decode_len),
            self.pad_id,
            dtype=torch.long,
            device=input_ids.device,
        ).scatter(
            1,
            (
                (
                    torch.arange(self.max_len, device=input_ids.device)
                    * self.decode_len
                    + self.max_len
                    - 1
                )
                // self.max_len
            ).expand_as(input_ids),
            input_ids,
        )

    def reconstruction_loss(self, logits, input_ids):
        if self.alignment != "ctc":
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
                self.forced_alignment(input_ids).reshape(-1),
            )
            * self.decode_len
            / lengths.float().mean()
        )

    def window_reconstruction(self, logits, input_ids):
        if self.alignment != "ctc":
            return F.cross_entropy(logits.float().mT, input_ids, reduction="none").sum(
                dim=1
            )

        lengths = (input_ids != self.pad_id).sum(dim=1)
        return F.ctc_loss(
            F.log_softmax(logits.float(), dim=-1).transpose(0, 1),
            input_ids[input_ids != self.pad_id],
            torch.full_like(lengths, logits.shape[1]),
            lengths,
            blank=self.pad_id,
            reduction="none",
            zero_infinity=True,
        )

    @torch.no_grad()
    def window_cost(self, e, index, input_ids):
        mu, logvar, mask, spans = self.summarize(e, index, input_ids != self.pad_id)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        logits, layout = (
            self.tree_layout(mu, mask, spans)[:2]
            if self.alignment == "tree"
            else (
                self.decode(mu, mask, spans),
                (
                    F.cross_entropy(
                        self.span_head(mu).float().mT,
                        (spans - 1).clamp_min(0),
                        reduction="none",
                    )
                    * mask
                ).sum(dim=1),
            )
        )
        return (
            self.window_reconstruction(logits, input_ids)
            + layout
            + ((self.rate_weight * kl.sum(dim=-1) + self.concept_cost) * mask).sum(
                dim=1
            )
        )

    def grouping_loss(
        self, e, index, input_ids, distance
    ) -> tuple[torch.Tensor, float]:
        real = input_ids != self.pad_id
        positions = torch.arange(real.shape[1], device=real.device)
        lengths = real.sum(dim=1, keepdim=True)
        left = (torch.rand(lengths.shape, device=real.device) * (lengths - 1)).long()
        sides = index.gather(1, left), index.gather(1, left + 1)
        first, last = (
            index.new_full((len(index), self.max_concepts + 1), fill)
            .scatter_reduce(1, index, positions.expand_as(index), reduce)
            .gather(1, index)
            for fill, reduce in ((real.shape[1], "amin"), (-1, "amax"))
        )
        size = F.one_hot(index, self.max_concepts + 1).sum(dim=1).gather(1, index)
        run = F.pad(index[:, 1:] != index[:, :-1], (1, 0)).cumsum(dim=1)
        own = run == run.gather(1, left)
        detach = (last - first + 1 != size).gather(1, left)
        split = detach | (sides[0] == sides[1])
        a, b = (
            torch.where(
                detach,
                (index == sides[0]) & (own == keep),
                (index == side) & (~split | after),
            )
            for side, after, keep in zip(
                sides, (positions <= left, positions > left), (True, False)
            )
        )
        root_a, root_b = (
            torch.where(side, positions, real.shape[1]).amin(dim=1, keepdim=True)
            for side in (a, b)
        )
        together, apart = (
            self.number(grouped, real)
            for grouped in (
                torch.where(a | b, torch.minimum(root_a, root_b), first),
                torch.where(a, root_a, torch.where(b, root_b, first)),
            )
        )
        link = torch.lt(
            *self.window_cost(
                e.repeat(2, 1, 1),
                torch.cat([together, apart]).clamp_max(self.max_concepts),
                input_ids.repeat(2, 1),
            ).chunk(2)
        )
        valid = (lengths.squeeze(1) > 1) & (
            apart.masked_fill(~real, -1).amax(dim=1) < self.max_concepts
        )
        bridge = distance.masked_fill(
            ~(a.unsqueeze(2) & b.unsqueeze(1)), math.inf
        ).amin(dim=(1, 2))
        return (
            F.binary_cross_entropy_with_logits(
                ((self.cluster_threshold - bridge) / self.cluster_temperature)[valid],
                link[valid].float(),
            ),
            (link != split.squeeze(1))[valid].float().mean().item(),
        )

    @torch.no_grad()
    def separation(self, distance, index, real) -> tuple[float, float]:
        pairs = real.unsqueeze(2) & real.unsqueeze(1)
        together = index.unsqueeze(2) == index.unsqueeze(1)
        within = (
            pairs
            & together
            & ~torch.eye(real.shape[1], dtype=torch.bool, device=real.device)
        )
        closest = distance.masked_fill(~pairs | together, math.inf).amin(dim=(1, 2))
        return (
            (distance[within].sum() / within.sum().clamp_min(1)).item(),
            closest[closest.isfinite()].mean().nan_to_num().item(),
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
                    or self.alignment != "ctc"
                )
            ]
        )

    @torch.no_grad()
    def readout(self, latents, mask, spans=None):
        return [
            self.collapse(row)
            for row in self.decode(latents, mask, spans).argmax(dim=-1).tolist()
        ]

    def decoder_terms(
        self, mu, logvar, mask, spans, input_ids
    ) -> tuple[torch.Tensor, ...]:
        z = reparameterize(mu, logvar) if self.training else mu
        if self.training and self.decoder_noise > 0:
            z = z + self.decoder_noise * mu[mask].std(
                dim=0
            ).detach() * torch.randn_like(z)

        if self.alignment == "tree":
            logits, layout, correct, ordered = self.tree_layout(z, mask, spans)
            layout, correct = layout.sum() / mask.sum(), correct[mask]
        else:
            logits = self.decode(z, mask, spans)
            span_logits = self.span_head(torch.stack([mu, z]))[:, mask].float()
            layout = F.cross_entropy(span_logits.mT, (spans[mask] - 1).expand(2, -1))
            correct = span_logits[0].argmax(dim=-1) + 1 == spans[mask]
            ordered = None
        return (
            logits,
            self.reconstruction_loss(logits, input_ids),
            layout,
            correct,
            ordered,
        )

    def compute_reconstruction_loss(self, token_lists) -> tuple[torch.Tensor, dict]:
        input_ids = self._prepare_batch(token_lists)
        with torch.no_grad():
            mu, logvar, mask, spans = self.encode(input_ids)
        _, ce, layout, correct, _ = self.decoder_terms(
            mu, logvar, mask, spans, input_ids
        )
        return ce + layout * mask.sum(dim=1).float().mean() / self.max_len, {
            "ce": ce.item(),
            "span": correct.float().mean().item(),
        }

    def compute_ae_loss(self, token_lists):
        input_ids = self._prepare_batch(token_lists)
        e, real = self.embed_clusters(input_ids), input_ids != self.pad_id
        index = self.assign(e, real)
        mu, logvar, mask, spans = self.summarize(e, index, real)
        distance = self.distance(e)
        grouping, regroup = (
            self.grouping_loss(e, index, input_ids, distance)
            if self.training and self.grouping_weight > 0
            else (mu.new_zeros(()), 0.0)
        )
        within, between = self.separation(distance, index, real)

        logits, ce, layout, correct, ordered = self.decoder_terms(
            mu, logvar, mask, spans, input_ids
        )
        predictions = logits.argmax(dim=-1)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())[mask].mean(dim=0)
        concepts = mask.sum(dim=1).float().mean()

        return ce + self.grouping_weight * grouping + (
            self.kl_weight * kl.clamp_min(self.free_bits).sum() + layout
        ) * concepts / self.max_len, {
            "ce": ce.item(),
            "regroup": regroup,
            "within": within,
            "between": between,
            "kl": (kl.sum() * concepts).item(),
            "span": correct.float().mean().item(),
            "layout": layout.item(),
        } | (
            {"order": ordered.float().mean().item()} if self.alignment == "tree" else {}
        ) | {
            "concepts": concepts.item(),
            "len": (
                (
                    (predictions != self.pad_id)
                    & (
                        F.pad(
                            predictions[:, 1:] != predictions[:, :-1],
                            (0, 1),
                            value=True,
                        )
                        | (self.alignment != "ctc")
                    )
                ).sum(dim=1)
                / (input_ids != self.pad_id).sum(dim=1)
            )
            .mean()
            .item(),
        }

    @torch.no_grad()
    def real_latents(self, token_lists, batch_size: int, limit: int) -> torch.Tensor:
        was_training = self.training
        self.eval()
        mus = torch.cat(
            [
                mu[mask].float()
                for mu, mask in (
                    self.latents(
                        self._prepare_batch(token_lists[start : start + batch_size])
                    )
                    for start in range(0, min(limit, len(token_lists)), batch_size)
                )
            ]
        )
        self.train(was_training)
        return mus

    def fit_latent_stats(self, token_lists, batch_size: int, limit: int = 8192) -> None:
        mus = self.real_latents(token_lists, batch_size, limit)
        self.latent_mean.copy_(mus.mean(dim=0))
        self.latent_std.copy_(mus.std(dim=0).clamp_min(1e-3))

    def fit_bank(self, token_lists, batch_size: int, limit: int) -> None:
        self.bank = (
            self.real_latents(token_lists, batch_size, limit) - self.latent_mean
        ) / self.latent_std

    @torch.no_grad()
    def snap(self, latents: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not bool(mask.any()):
            return latents
        snapped = latents.clone()
        snapped[mask] = self.bank[
            torch.cat(
                [
                    torch.cdist(chunk, self.bank).argmin(dim=1)
                    for chunk in latents[mask].float().split(1024)
                ]
            )
        ].to(latents.dtype)
        return snapped

    def trim(self, tokens) -> list:
        tokens = list(tokens)
        return tokens[
            : max(
                (i + 1 for i, token in enumerate(tokens) if token in self.boundary_ids),
                default=len(tokens),
            )
        ]

    def split_batch(self, token_lists, keep: int | None = None, trim: bool = False):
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
                [
                    self.trim(window[:k]) if trim else window[:k]
                    for window, k in zip(windows, keeps)
                ],
                add_eos=False,
            ),
            self._prepare_batch(windows),
        )

    def block_errors(
        self,
        hidden: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor,
        progress: torch.Tensor,
        noise: torch.Tensor,
        recompute: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        count = target_mask.sum(dim=1, keepdim=True)
        steps = torch.arange(hidden.shape[1], device=hidden.device)
        live = steps <= count
        stop = (
            F.binary_cross_entropy_with_logits(
                self.prior.stop(hidden).squeeze(-1).float(),
                (steps == count).float(),
                reduction="none",
            )
            * live
        )
        index = steps.unsqueeze(1) + torch.arange(self.prior_block, device=steps.device)
        y = F.pad(target, (0, 0, 0, self.prior_block))[:, index].unsqueeze(2)
        valid = F.pad(target_mask, (0, self.prior_block))[:, index].unsqueeze(2)
        keep = valid[:, :, 0, 0]
        t = self.warp(progress)
        x = noise + t.unsqueeze(-1) * (y - noise)
        errors = (
            (
                self.prior.head(
                    x[keep].flatten(0, 1),
                    t[keep].flatten(0, 1),
                    hidden[keep].repeat_interleave(noise.shape[2], dim=0),
                    recompute,
                )
                .float()
                .view(-1, *noise.shape[2:])
                - (y - noise)[keep]
            )
            .pow(2)
            .mean(dim=-1)
        )
        weight = (valid & (progress > 0) & (t < 0.995))[keep]
        rows = keep.nonzero()[:, 0]
        return (
            *(
                target.new_zeros(len(target)).index_add(0, rows, values)
                for values in (
                    (errors * weight).sum(dim=(1, 2)),
                    weight.sum(dim=(1, 2)).to(target.dtype),
                )
            ),
            stop.sum(dim=1),
            live.sum(dim=1).to(stop.dtype),
        )

    def flow_errors(
        self,
        chunk_lists,
        scored,
        reference: "Diffuser | None" = None,
        paired: bool = False,
        recompute: bool = False,
        samples: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        latents, mask, present = self.encode_chunks(chunk_lists)
        scored = torch.tensor(scored, device=present.device)
        shape = (present.shape[1], latents.shape[2] + 1, samples)

        def draw(sample):
            if not paired:
                return sample(len(present))
            half = sample(len(present) // 2)
            return torch.cat([half, half])

        def uniform(*size):
            return torch.rand(*size, device=present.device)

        blind = draw(lambda n: uniform(n, shape[0]) < self.context_dropout)
        gap = draw(
            lambda n: torch.where(
                uniform(n, *shape) < 0.15,
                0.0,
                1 / self.prior_block + (1 - 1 / self.prior_block) * uniform(n, *shape),
            )
        ).unsqueeze(-1)
        progress = (
            draw(lambda n: uniform(n, *shape, 1)) * (1 + (self.prior_block - 1) * gap)
            - gap * torch.arange(self.prior_block, device=present.device)
        ).clamp(0, 1)
        noise = draw(
            lambda n: torch.randn(
                n, *shape, self.prior_block, self.latent_dim, device=present.device
            )
        )
        (errors, weights, stop, live), *_ = self.chain(
            latents, mask, present, scored, progress, noise, blind, recompute
        )
        stop = stop.sum() / live.sum().clamp_min(1)
        if reference is None:
            return errors, weights, stop, None
        with torch.no_grad():
            fixed = reference.chain(
                latents, mask, present, scored, progress, noise, blind
            )[0][0]
        return errors, weights, stop, fixed

    def compute_prior_loss(self, token_lists) -> tuple[torch.Tensor, dict]:
        errors, weights, stop, _ = self.flow_errors(
            [self.chunks(tokens) for tokens in token_lists],
            [0] * len(token_lists),
            recompute=True,
        )
        flow = errors.sum() / weights.sum().clamp_min(1)
        return flow + stop, {"flow": flow.item(), "stop": stop.item()}

    def passages(self, token_lists) -> tuple[torch.Tensor, torch.Tensor]:
        width = self.max_len - 1
        texts = [list(tokens)[-width * self.value_windows :] for tokens in token_lists]
        slots, chunks = zip(
            *(
                (row * self.value_windows + window, text[start : start + width])
                for row, text in enumerate(texts)
                for window, start in enumerate(range(0, max(len(text), 1), width))
            )
        )
        with torch.no_grad():
            latents, mask = self._normalized_latents(
                self._prepare_batch(chunks, add_eos=False)
            )
        index = torch.tensor(slots, device=latents.device)
        return (
            latents.new_zeros(len(texts) * self.value_windows, *latents.shape[1:])
            .index_copy(0, index, latents)
            .view(len(texts), -1, latents.shape[-1]),
            mask.new_zeros(len(texts) * self.value_windows, mask.shape[1])
            .index_copy(0, index, mask)
            .view(len(texts), -1),
        )

    def value(self, token_lists, head: nn.Module | None = None) -> torch.Tensor:
        return (self.value_head if head is None else head)(*self.passages(token_lists))

    def rank(self, groups, head: nn.Module | None = None) -> torch.Tensor:
        latents, mask = self.passages([text for group in groups for text in group])
        return (self.rank_head if head is None else head)(
            latents.view(len(groups), -1, *latents.shape[1:]),
            mask.view(len(groups), -1, mask.shape[-1]),
        )

    def preference_margins(
        self, pairs, head: nn.Module | None = None, joint: bool = False
    ) -> torch.Tensor:
        scores = (
            self.rank(pairs, head)
            if joint
            else self.value([text for pair in pairs for text in pair], head).view(-1, 2)
        )
        return scores[:, 0] - scores[:, 1]

    def compute_value_loss(self, pairs) -> tuple[torch.Tensor, dict]:
        margins = self.preference_margins(pairs)
        loss = F.softplus(-margins).mean()
        return loss, {
            "bt": loss.item(),
            "acc": (margins > 0).float().mean().item(),
            "margin": margins.mean().item(),
        }

    def compute_rank_loss(self, groups) -> tuple[torch.Tensor, dict]:
        logits = self.rank(groups)
        loss = F.cross_entropy(
            logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device)
        )
        return loss, {
            "ce": loss.item(),
            "acc": (logits.argmax(dim=1) == 0).float().mean().item(),
        }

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
    ):
        was_training = self.training
        self.eval()
        texts = [self.trim(prefix) for prefix in prefixes]
        thread = self.begin([self.chunk(text) for text in texts])
        for _ in range(rounds):
            thread, written = self.write(thread, steps, guidance, temperature)
            texts = [text + new for text, new in zip(texts, written)]
        self.train(was_training)
        return texts

    @torch.no_grad()
    def generate(
        self,
        prefixes,
        temperature: float = 0.0,
        steps: int = 24,
        guidance: float = 1.5,
        snap: bool = True,
    ):
        was_training = self.training
        self.eval()
        _, written = self.write(
            self.begin([self.chunk(self.trim(prefix)) for prefix in prefixes]),
            steps,
            guidance,
            temperature,
            snap,
        )
        self.train(was_training)
        return written

    @torch.no_grad()
    def search(
        self,
        prompts,
        head: nn.Module,
        branches: int,
        depth: int,
        simulations: int,
        exploration: float,
        steps: int = 24,
        guidance: float = 1.5,
    ) -> tuple[list, list, dict, list]:
        texts = [self.trim(prompt) for prompt in prompts]
        chunks = [self.chunk(text) for text in texts]
        threads = self.split(self.begin(chunks))
        roots, depths = list(range(len(texts))), [0] * len(texts)
        children = [[] for _ in texts]
        judged = self.value(texts, head).tolist()
        visits, totals = [1] * len(texts), list(judged)

        def expand(nodes):
            if not (sources := [node for node in nodes for _ in range(branches)]):
                return
            thread, written = self.write(
                self.join([threads[node] for node in sources]), steps, guidance
            )
            grown = [texts[node] + new for node, new in zip(sources, written)]
            for node, text, new, row, value in zip(
                sources,
                grown,
                written,
                self.split(thread),
                self.value(grown, head).tolist(),
            ):
                children[node].append(len(texts))
                texts.append(text)
                chunks.append(chunks[node] + [new])
                threads.append(row)
                roots.append(roots[node])
                depths.append(depths[node] + 1)
                children.append([])
                judged.append(value)
                visits.append(0)
                totals.append(0.0)

        def q(node):
            return totals[node] / visits[node] if visits[node] else judged[node]

        def score(node, child, low, high):
            return (q(child) - low) / max(
                high - low, 1e-6
            ) + exploration / branches * visits[node] ** 0.5 / (1 + visits[child])

        expand(range(len(prompts)))
        for _ in range(simulations):
            low, high = (
                [
                    reduce(value for value, r in zip(judged, roots) if r == root)
                    for root in range(len(prompts))
                ]
                for reduce in (min, max)
            )
            paths = []
            for root in range(len(prompts)):
                path = [root]
                while children[path[-1]] and visits[path[-1]]:
                    path.append(
                        max(
                            children[path[-1]],
                            key=lambda child: score(
                                path[-1], child, low[root], high[root]
                            ),
                        )
                    )
                paths.append(path)
            expand(
                [
                    path[-1]
                    for path in paths
                    if not visits[path[-1]] and depths[path[-1]] < depth
                ]
            )
            for path in paths:
                for node in path:
                    visits[node] += 1
                    totals[node] += judged[path[-1]]

        first = [child for root in range(len(prompts)) for child in children[root]]
        chosen = [
            max(children[root], key=visits.__getitem__) for root in range(len(prompts))
        ]
        targets = [
            (texts[node], (totals[node] - judged[node]) / (visits[node] - 1))
            for node in range(len(texts))
            if visits[node] > 1
        ]
        ranked = [
            (node, max(children[node], key=q), min(children[node], key=q))
            for node in range(len(texts))
            if children[node]
        ]
        return (
            [
                (chunks[node], chunks[best][-1], chunks[worst][-1])
                for node, best, worst in ranked
                if q(best) > q(worst)
            ],
            targets,
            {
                "root": sum(judged[: len(prompts)]) / len(prompts),
                "sample": sum(judged[child] for child in first) / len(first),
                "chosen": sum(judged[child] for child in chosen) / len(chosen),
                "target": sum(target for _, target in targets[: len(prompts)])
                / len(prompts),
                "nodes": len(texts) / len(prompts),
            },
            [texts[node] for node in chosen],
        )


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
        max_len=config.max_len,
        max_concepts=config.max_concepts,
        decode_len=config.decoder_len,
        alignment=config.alignment,
        latent_dim=config.latent_dim,
        prior_dim=config.prior_dim,
        num_prior_layers=config.num_prior_blocks,
        head_dim=config.head_dim,
        num_head_layers=config.num_head_blocks,
        prior_block=config.prior_block,
        memory_slots=config.memory_slots,
        prior_chunks=config.prior_chunks,
        num_value_layers=config.num_value_blocks,
        num_rank_layers=config.num_rank_blocks,
        value_windows=config.value_windows,
        pad_id=tokenizer.pad_token_id,
        eos_id=tokenizer.eos_token_id,
        boundary_ids=(tokenizer.convert_tokens_to_ids(" "), tokenizer.unk_token_id),
        value_free=config.value_free,
    ).to(config.device)

    model.free_bits = config.free_bits
    model.decoder_noise = config.decoder_noise
    model.context_dropout = config.context_dropout
    assert 1 <= config.prior_emit <= config.prior_block
    model.prior_emit = config.prior_emit
    model.churn = config.churn
    model.sampler_warp = config.sampler_warp
    model.cluster_metric = config.cluster_metric
    model.cluster_threshold = config.cluster_threshold
    model.cluster_temperature = config.cluster_temperature
    model.grouping_weight = config.grouping_weight
    model.rate_weight = config.kl_weight
    model.fork_temperature = config.fork_temperature
    model.concept_cost = config.concept_cost
    return model
