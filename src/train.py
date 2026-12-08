import sys

from config import parse_config, record
from dataset import load_corpus, load_preferences
from model import build_model, build_teacher
from trainer import Trainer


def setup(argv: list[str]) -> Trainer:
    config = parse_config(argv)
    record(config, argv)
    corpus = load_corpus(config)
    preferences = load_preferences(config, corpus.tokenizer)
    model = build_model(config, corpus.tokenizer)
    teacher = build_teacher(config, corpus.tokenizer)

    print(f"teacher parameters: {sum(p.numel() for p in teacher.parameters()):,}")
    for phase in ("clusters", "ae", "prior", "value", "rank"):
        print(
            f"{phase} parameters: {sum(p.numel() for p in model.phase_parameters(phase)):,}"
        )
    return Trainer(config, model, teacher, corpus, preferences)


if __name__ == "__main__":
    trainer = setup(sys.argv[1:])
    trainer.train()
    trainer.report()
