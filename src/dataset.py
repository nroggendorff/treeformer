import collections
import itertools
import random
import re
import string
import sys

import torch
from datasets import load_dataset
from tokenizers import Regex, Tokenizer, decoders
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from config import Config


def build_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(
        WordLevel(
            {"<pad>": 0, "<eos>": 1, "<unk>": 2}
            | {
                char: i + 3
                for i, char in enumerate(string.ascii_letters + string.digits + " ")
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = Split(Regex(r"[\s\S]"), behavior="isolated")
    backend.decoder = decoders.Fuse()

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_special_tokens(
        {"pad_token": "<pad>", "eos_token": "<eos>", "unk_token": "<unk>"}
    )
    return tokenizer


def words(text) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Corpus:
    def __init__(self, tokenizer, train_stream, val_stream, known_words, known_pairs):
        self.tokenizer = tokenizer
        self.train_stream, self.val_stream = train_stream, val_stream
        self.known_words, self.known_pairs = known_words, known_pairs

    def decode_text(self, ids) -> str:
        return (
            self.tokenizer.decode(ids, skip_special_tokens=False)
            .replace(self.tokenizer.unk_token, " ")
            .replace(self.tokenizer.pad_token, "")
            .replace(self.tokenizer.eos_token, " ")
        )

    def word_rate(self, texts) -> float:
        found = [word for text in texts for word in words(text)]
        return sum(word in self.known_words for word in found) / max(len(found), 1)

    def repetition(self, texts) -> float:
        rows = [found for text in texts if (found := words(text))]
        return sum(1 - len(set(row)) / len(row) for row in rows) / max(len(rows), 1)

    def pair_rate(self, rows) -> float:
        pairs = [
            pair
            for row in rows
            for pair in zip(row, row[1:])
            if pair[0] in self.known_words and pair[1] in self.known_words
        ]
        return sum(pair in self.known_pairs for pair in pairs) / max(len(pairs), 1)

    def word_order(self, texts) -> float:
        rows, shuffler = [words(text) for text in texts], random.Random(0)
        return self.pair_rate(rows) - self.pair_rate(
            [shuffler.sample(row, len(row)) for row in rows]
        )


def encoder(tokenizer):
    table = torch.full((0x110000,), tokenizer.unk_token_id, dtype=torch.uint8)
    for char, index in tokenizer.get_vocab().items():
        if len(char) == 1:
            table[ord(char)] = index
    return lambda text: table[
        torch.frombuffer(bytearray(text.encode("utf-32-le")), dtype=torch.int32).long()
    ]


def concatenate(texts, encode, eos: int) -> torch.Tensor:
    buffer = bytearray()
    for text in texts:
        buffer.extend(encode(text).numpy())
        buffer.append(eos)
    return torch.frombuffer(buffer, dtype=torch.uint8)


def load_corpus(config: Config) -> Corpus:
    stream = iter(
        load_dataset(config.dataset, split="train", streaming=True).take(
            config.num_examples + config.extra_examples
        )
    )
    texts = [
        item["text"]
        for item in tqdm(
            itertools.islice(stream, config.num_examples),
            total=config.num_examples,
            desc="Downloading",
        )
    ]

    tokenizer = build_tokenizer()
    encode = encoder(tokenizer)
    split = int((1 - config.val_fraction) * len(texts))
    known_words = {
        word
        for word, count in collections.Counter(
            word for text in texts[: config.vocabulary_examples] for word in words(text)
        ).items()
        if count >= config.minimum_word_count
    }

    return Corpus(
        tokenizer,
        *(
            concatenate(
                tqdm(rows, total=total, desc=f"Tokenizing {name}"),
                encode,
                tokenizer.eos_token_id,
            )
            for name, rows, total in (
                (
                    "train",
                    itertools.chain(texts[:split], (item["text"] for item in stream)),
                    split + config.extra_examples,
                ),
                ("val", texts[split:], len(texts) - split),
            )
        ),
        known_words,
        {
            (sys.intern(left), sys.intern(right))
            for text in texts[: config.vocabulary_examples]
            for row in [words(text)]
            for left, right in zip(row, row[1:])
            if left in known_words and right in known_words
        },
    )
