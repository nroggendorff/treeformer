import collections
import re
import string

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


class Corpus:
    def __init__(self, tokenizer, train_tokens, val_tokens, known_words):
        self.tokenizer = tokenizer
        self.train_tokens, self.val_tokens = train_tokens, val_tokens
        self.known_words = known_words

    def decode_text(self, ids) -> str:
        return (
            self.tokenizer.decode(ids, skip_special_tokens=False)
            .replace(self.tokenizer.unk_token, " ")
            .replace(self.tokenizer.pad_token, "")
            .replace(self.tokenizer.eos_token, "")
        )

    def word_rate(self, texts) -> float:
        words = [
            word for text in texts for word in re.findall(r"[a-z0-9]+", text.lower())
        ]
        return sum(word in self.known_words for word in words) / max(len(words), 1)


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

    return Corpus(
        tokenizer,
        all_tokens[:split],
        all_tokens[split:],
        {
            word
            for word, count in collections.Counter(
                word
                for text in texts[: config.vocabulary_examples]
                for word in re.findall(r"[a-z0-9]+", text.lower())
            ).items()
            if count >= config.minimum_word_count
        },
    )
