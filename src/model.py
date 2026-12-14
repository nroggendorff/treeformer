import math
import string

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def rope(seq_len, head_dim, x, positions=None):
    cos, sin = rope_tables(seq_len, head_dim, x.device, x.dtype)
    return (cos, sin) if positions is None else (cos[positions], sin[positions])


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
        cos, sin = rope(seq_len, self.head_dim, x, positions)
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
        cos, sin = rope(seq_len, self.head_dim, x, positions)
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
        value_free: bool = False,
        quadratic: bool = True,
        group: int = 8,
    ):
        super().__init__()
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
        self.ln1, self.ln2 = (nn.LayerNorm(dim) for _ in range(2))

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attn_mask, positions)
        return x + self.mlp(self.ln2(x))


def causal_mask(length: int, device) -> torch.Tensor:
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()


def sample(logits: torch.Tensor, noise: torch.Tensor, temperature: float):
    return (logits.float() / max(temperature, 1e-6) + noise).argmax(dim=-1)


def gumbel(shape, device, temperature: float) -> torch.Tensor:
    return (
        -torch.empty(shape, device=device).exponential_().log()
        if temperature > 0
        else torch.zeros(shape, device=device)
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
        value_free: bool = False,
    ):
        super().__init__()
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
        for block in self.blocks:
            x = block(x, causal_mask(input_ids.shape[1], x.device))
        return self.lm_head(self.final_norm(x))

    def compute_loss(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
        logits = self(input_ids)[:, :-1].float()
        loss = F.cross_entropy(logits.flatten(0, 1), input_ids[:, 1:].flatten())
        return loss, {
            "nll": loss.item(),
            "acc": (logits.argmax(dim=-1) == input_ids[:, 1:]).float().mean().item(),
        }

    @torch.no_grad()
    def generate(self, prompts: torch.Tensor, length: int, temperature: float):
        tokens = prompts
        for _ in range(length):
            logits = self(tokens[:, -self.pos_embed.num_embeddings :])[:, -1]
            tokens = torch.cat(
                [
                    tokens,
                    sample(
                        logits,
                        gumbel(logits.shape, logits.device, temperature),
                        temperature,
                    ).unsqueeze(1),
                ],
                dim=1,
            )
        return tokens[:, prompts.shape[1] :].tolist(), {"steps_per_char": 1.0}


class ConceptLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        hidden: int,
        num_heads: int,
        num_layers: int,
        decoder_dim: int,
        num_decoder_layers: int,
        concept_len: int,
        char_dim: int,
        pad_id: int,
        boundary_ids: tuple[int, ...],
        refine_blocks: int = 0,
        value_free: bool = False,
    ):
        super().__init__()
        self.vocab_size, self.concept_len, self.pad_id = vocab_size, concept_len, pad_id
        self.refine_blocks = refine_blocks
        self.boundary_ids = set(boundary_ids)
        self.register_buffer(
            "boundary",
            torch.zeros(vocab_size, dtype=torch.bool).index_fill(
                0, torch.tensor(boundary_ids), True
            ),
            persistent=False,
        )
        self.char_embed = nn.Embedding(vocab_size, char_dim)
        self.char_pos = nn.Parameter(torch.randn(concept_len, char_dim) * 0.02)
        self.concept_in = nn.Linear(concept_len * char_dim, dim)
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, hidden, num_heads, value_free=value_free)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.condition = nn.Linear(dim, decoder_dim * (concept_len + 1))
        self.slot_embed = nn.Embedding(vocab_size + 1, decoder_dim)
        self.decoder_blocks = nn.ModuleList(
            TransformerBlock(
                decoder_dim,
                decoder_dim * 4,
                max(decoder_dim * num_heads // dim, 1),
                value_free=value_free,
            )
            for _ in range(num_decoder_layers)
        )
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.lm_head = nn.Linear(decoder_dim, vocab_size, bias=False)
        self.draft_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, decoder_dim))
        self.draft_pos = nn.Parameter(torch.randn(concept_len + 1, decoder_dim) * 0.02)
        self.draft_out = nn.Sequential(
            nn.GELU(), nn.LayerNorm(decoder_dim), nn.Linear(decoder_dim, vocab_size)
        )
        if refine_blocks:
            self.first_embed = nn.Embedding(vocab_size, dim)

    def bounds(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
        starts = F.pad(self.boundary[input_ids[:, :-1]], (1, 0), value=True)
        starts[:, 1] = True
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        for _ in range(2):
            offset = positions - torch.where(starts, positions, 0).cummax(dim=1).values
            starts = starts | (offset % self.concept_len == 0)
        return starts, starts.long().cumsum(dim=1) - 1, offset

    def split(self, tokens: list) -> list:
        cuts = (
            [0]
            + [i for i in range(1, len(tokens)) if tokens[i - 1] in self.boundary_ids]
            + [len(tokens)]
        )
        return [
            tokens[start : min(start + self.concept_len, end)]
            for begin, end in zip(cuts, cuts[1:])
            for start in range(begin, end, self.concept_len)
        ]

    def stem(
        self, concepts: torch.Tensor, valid: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.concept_in((self.char_embed(concepts) + self.char_pos).flatten(-2))
        mask = causal_mask(x.shape[1], x.device)
        mask = (
            mask
            if valid is None
            else (
                (mask & valid[:, None, :])
                | torch.eye(len(mask), dtype=torch.bool, device=x.device)
            )[:, None]
        )
        for block in self.blocks[: len(self.blocks) - self.refine_blocks]:
            x = block(x, mask)
        return x, mask

    def top(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        first: torch.Tensor | None = None,
        at: torch.Tensor | None = None,
    ):
        blocks = self.blocks[len(self.blocks) - self.refine_blocks :]
        if first is None:
            for block in blocks:
                x = block(x, mask)
            return self.norm(x)
        count, extra = x.shape[1], len(at)
        x = torch.cat([x, x[:, at] + self.first_embed(first)], dim=1)
        mask = torch.cat(
            [
                torch.cat([mask, mask.new_zeros(*mask.shape[:-1], extra)], dim=-1),
                torch.cat(
                    [
                        mask[..., at, :],
                        torch.eye(extra, dtype=torch.bool, device=x.device).expand(
                            *mask.shape[:-2], extra, extra
                        ),
                    ],
                    dim=-1,
                ),
            ],
            dim=-2,
        )
        positions = torch.cat([torch.arange(count, device=x.device), at])
        for block in blocks:
            x = block(x, mask, positions)
        return self.norm(x).split([count, extra], dim=1)

    def trunk(
        self,
        concepts: torch.Tensor,
        valid: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
    ):
        x, mask = self.stem(concepts, valid)
        return self.top(
            x,
            mask,
            first,
            None if first is None else torch.arange(x.shape[1], device=x.device),
        )

    def conditions(
        self, h: torch.Tensor, g: torch.Tensor | None = None
    ) -> torch.Tensor:
        if g is None:
            return self.condition(h).unflatten(-1, (self.concept_len + 1, -1))
        size = self.condition.out_features // (self.concept_len + 1)
        return torch.cat(
            [
                F.linear(h, self.condition.weight[:size], self.condition.bias[:size]),
                F.linear(g, self.condition.weight[size:], self.condition.bias[size:]),
            ],
            dim=-1,
        ).unflatten(-1, (self.concept_len + 1, -1))

    def decode(self, slots: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor):
        x = self.slot_embed(slots) + cond
        for block in self.decoder_blocks:
            x = block(x, mask)
        return self.lm_head(self.decoder_norm(x))

    def draft(self, h: torch.Tensor) -> torch.Tensor:
        return self.draft_out(self.draft_in(h).unsqueeze(-2) + self.draft_pos)

    def compute_loss(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
        batch, length = input_ids.shape
        starts, index, offset = self.bounds(input_ids)
        count = int(index.max()) + 1
        concepts = (
            input_ids.new_full((batch, count * self.concept_len), self.pad_id)
            .scatter(1, index * self.concept_len + offset, input_ids)
            .view(batch, count, self.concept_len)
        )
        h, g = (
            self.trunk(
                concepts, first=F.pad(concepts[:, 1:, 0], (0, 1), value=self.pad_id)
            )
            if self.refine_blocks
            else (self.trunk(concepts),) * 2
        )
        width = length - 2 + count
        rows = torch.arange(batch, device=input_ids.device).unsqueeze(1)
        char_slot = torch.arange(length - 1, device=input_ids.device) + index[:, 1:]
        first = starts[:, 1:]
        owner = (
            torch.zeros(batch, width + 1, dtype=torch.long, device=input_ids.device)
            .scatter(1, torch.where(first, char_slot - 1, width), 1)[:, :width]
            .cumsum(dim=1)
        )
        live = (
            torch.arange(width, device=input_ids.device)
            < (length - 2 + index[:, -1:]) + 1
        )
        slots = (
            input_ids.new_full((batch, width), self.vocab_size)
            .scatter(1, char_slot, input_ids[:, 1:])
            .masked_fill(~live, self.vocab_size)
        )
        target = input_ids.new_full((batch, width), self.pad_id).scatter(
            1, char_slot - 1, input_ids[:, 1:]
        )
        place = index.new_zeros(batch, width).scatter(1, char_slot, offset[:, 1:] + 1)
        scored = live & (
            torch.arange(width, device=input_ids.device) != char_slot[:, -1:]
        )
        cond = self.conditions(h, g if self.refine_blocks else None)[
            rows, (owner - 1).clamp_min(0), place
        ]
        mask = (
            (owner.unsqueeze(2) == owner.unsqueeze(1))
            & causal_mask(width, input_ids.device)
        ).unsqueeze(1)
        logits = self.decode(slots, cond, mask).float()
        nll = (
            F.cross_entropy(
                logits.flatten(0, 1), target.flatten(), reduction="none"
            ).view(batch, width)
            * scored
        )
        draft = self.draft(h.detach())[rows, (owner - 1).clamp_min(0), place].float()
        draft_nll = (
            F.cross_entropy(
                draft.flatten(0, 1), target.flatten(), reduction="none"
            ).view(batch, width)
            * scored
        )
        chars = batch * (length - 1)
        spelled = scored & (target != self.pad_id)
        return (nll.sum() + draft_nll.sum()) / chars, {
            "nll": nll.sum().item() / chars,
            "acc": ((logits.argmax(dim=-1) == target) & spelled).sum().item() / chars,
            "first": (nll * (place == 0)).sum().item() / chars,
            "end": (nll * (target == self.pad_id)).sum().item() / chars,
            "concept": (length - 1) / index[:, -1].float().mean().item(),
            "draft": draft_nll.sum().item() / chars,
        }

    @torch.no_grad()
    def spell(
        self, h: torch.Tensor, temperature: float, refine=None
    ) -> tuple[list, torch.Tensor]:
        width = self.concept_len + 1
        cond = self.conditions(h)
        noise = gumbel((len(h), width, self.vocab_size), h.device, temperature)
        if refine is not None:
            logits = self.decode(
                torch.full((len(h), 1), self.vocab_size, device=h.device),
                cond[:, :1],
                causal_mask(1, h.device),
            )[:, 0].float()
            logits[:, self.pad_id] = -math.inf
            first = sample(logits, noise[:, 0], temperature)
            cond = self.conditions(h, refine(first))
        guess = torch.cat(
            [
                torch.full((len(h), 1), self.vocab_size, device=h.device),
                sample(self.draft(h)[:, :-1], noise[:, :-1], temperature),
            ],
            dim=1,
        )
        sweeps = torch.zeros(len(h), dtype=torch.long, device=h.device)
        slots = torch.arange(width, device=h.device)
        for sweep in range(1, width + 1):
            logits = self.decode(guess, cond, causal_mask(width, h.device)).float()
            logits[:, 0, self.pad_id] = -math.inf
            choice = sample(logits, noise, temperature)
            choice[:, -1] = self.pad_id
            if refine is not None:
                choice[:, 0] = first
            end = torch.where(choice == self.pad_id, slots, width).amin(
                dim=1, keepdim=True
            )
            proposal = torch.cat([guess[:, :1], choice[:, :-1]], dim=1)
            settled = ((proposal == guess) | (slots > end)).all(dim=1)
            sweeps = torch.where((sweeps == 0) & settled, sweep, sweeps)
            if bool(settled.all()):
                break
            guess = proposal
        return [
            row[:stop] for row, stop in zip(choice.tolist(), end.squeeze(1).tolist())
        ], sweeps

    @torch.no_grad()
    def generate(self, prompts: torch.Tensor, length: int, temperature: float):
        rows = [self.split(prompt) for prompt in prompts.tolist()]
        written = [[] for _ in rows]
        sweeps, concepts = 0, 0
        while min(map(len, written)) < length:
            count = max(map(len, rows))
            concepts_ids = torch.tensor(
                [
                    [[self.pad_id] * self.concept_len] * (count - len(row))
                    + [c + [self.pad_id] * (self.concept_len - len(c)) for c in row]
                    for row in rows
                ],
                device=prompts.device,
            )
            valid = torch.arange(count, device=prompts.device) >= torch.tensor(
                [count - len(row) for row in rows], device=prompts.device
            ).unsqueeze(1)
            x, mask = self.stem(concepts_ids, valid)
            last = torch.arange(count - 1, count, device=prompts.device)
            spelled, used = self.spell(
                self.top(x, mask)[:, -1],
                temperature,
                (
                    (lambda first: self.top(x, mask, first[:, None], last)[1][:, 0])
                    if self.refine_blocks
                    else None
                ),
            )
            for row, text, new, n in zip(rows, written, spelled, used.tolist()):
                if len(text) < length:
                    row.append(new)
                    text.extend(new)
                    sweeps, concepts = sweeps + n, concepts + 1
        chars = sum(min(len(text), length) for text in written)
        return [text[:length] for text in written], {
            "chars_per_trunk_step": chars / concepts,
            "sweeps_per_concept": sweeps / concepts,
        }


def build_baseline(config, tokenizer) -> CharLM:
    return CharLM(
        vocab_size=len(tokenizer),
        dim=config.dim,
        hidden=config.hidden,
        num_heads=config.num_heads,
        num_layers=config.num_baseline_blocks,
        max_len=config.max_len,
        value_free=config.value_free,
    ).to(config.device)


def build_model(config, tokenizer) -> ConceptLM:
    return ConceptLM(
        vocab_size=len(tokenizer),
        dim=config.dim,
        hidden=config.hidden,
        num_heads=config.num_heads,
        num_layers=config.num_trunk_blocks,
        decoder_dim=config.decoder_dim,
        num_decoder_layers=config.num_decoder_blocks,
        concept_len=config.concept_len,
        char_dim=config.char_dim,
        pad_id=tokenizer.pad_token_id,
        boundary_ids=tuple(
            sorted(
                set(range(len(tokenizer)))
                - set(
                    tokenizer.convert_tokens_to_ids(
                        list(string.ascii_letters + string.digits)
                    )
                )
                - {tokenizer.pad_token_id}
            )
        ),
        refine_blocks=config.refine_blocks,
        value_free=config.value_free,
    ).to(config.device)
