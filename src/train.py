import sys

import torch

from config import parse_config, record
from dataset import load_corpus
from model import build_baseline, build_model
from trainer import Trainer


def setup(argv: list[str]) -> Trainer:
    config = parse_config(argv)
    record(config, argv)
    corpus = load_corpus(config)
    torch.manual_seed(config.seed)
    return Trainer(
        config,
        build_model(config, corpus.tokenizer),
        build_baseline(config, corpus.tokenizer),
        corpus,
    )


if __name__ == "__main__":
    trainer = setup(sys.argv[1:])
    trainer.train()
    trainer.report()
