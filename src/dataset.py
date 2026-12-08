import collections
import random
import re
import string
import sys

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
    def __init__(self, tokenizer, train_tokens, val_tokens, known_words, known_pairs):
        self.tokenizer = tokenizer
        self.train_tokens, self.val_tokens = train_tokens, val_tokens
        self.known_words, self.known_pairs = known_words, known_pairs

    def decode_text(self, ids) -> str:
        return (
            self.tokenizer.decode(ids, skip_special_tokens=False)
            .replace(self.tokenizer.unk_token, " ")
            .replace(self.tokenizer.pad_token, "")
            .replace(self.tokenizer.eos_token, "")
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


PREFERENCES = {
    "Anthropic/hh-rlhf": lambda row: tuple(
        row[key].rsplit("\n\nAssistant:", 1)[-1].strip()
        for key in ("chosen", "rejected")
    ),
    "stanfordnlp/SHP": lambda row: (
        (row["human_ref_A"], row["human_ref_B"])[:: 1 if row["labels"] else -1]
        if row["score_ratio"] >= 2
        else None
    ),
}


def load_preferences(config: Config, tokenizer) -> tuple[list, list]:
    limit = config.value_windows * (config.max_len - 1)
    extract = PREFERENCES[config.value_dataset]

    def pairs(split, count):
        texts = [
            text[:limit]
            for pair in map(
                extract,
                tqdm(
                    load_dataset(config.value_dataset, split=split).shuffle(
                        config.seed
                    ),
                    desc=f"Reading {split} preferences",
                ),
            )
            if pair is not None
            for text in pair
        ]
        tokens = tokenizer(texts, add_special_tokens=False)["input_ids"]
        return [
            (chosen, rejected)
            for chosen, rejected in zip(tokens[::2], tokens[1::2])
            if chosen and rejected and chosen != rejected
        ][:count]

    return pairs("train", config.value_examples), pairs(
        "test", config.value_val_examples
    )


def load_corpus(config: Config) -> Corpus:
    texts = [
        item["text"]
        for item in tqdm(
            load_dataset(config.dataset, split="train", streaming=True).take(
                config.num_examples
            ),
            total=config.num_examples,
            desc="Downloading",
        )
    ]

    tokenizer = build_tokenizer()
    all_tokens = [
        tokenizer.encode(text, add_special_tokens=False)
        for text in tqdm(texts, desc="Tokenizing")
    ]
    split = int((1 - config.val_fraction) * len(all_tokens))
    known_words = {
        word
        for word, count in collections.Counter(
            word for text in texts[: config.vocabulary_examples] for word in words(text)
        ).items()
        if count >= config.minimum_word_count
    }

    return Corpus(
        tokenizer,
        all_tokens[:split],
        all_tokens[split:],
        known_words,
        {
            (sys.intern(left), sys.intern(right))
            for text in texts[: config.vocabulary_examples]
            for row in [words(text)]
            for left, right in zip(row, row[1:])
            if left in known_words and right in known_words
        },
    )
