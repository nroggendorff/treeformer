from config import Config
from dataset import load_corpus
from model import build_model
from trainer import Trainer

config = Config()
corpus = load_corpus(config)
model = build_model(config, corpus.tokenizer)

for phase in ("ae", "prior"):
    print(
        f"{phase} parameters: {sum(p.numel() for p in model.phase_parameters(phase)):,}"
    )

trainer = Trainer(config, model, corpus)
trainer.train()
trainer.report()
