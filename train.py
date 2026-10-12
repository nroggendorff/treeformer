from config import Config
from dataset import load_corpus, load_preferences
from model import build_model, build_teacher
from trainer import Trainer

config = Config()
corpus = load_corpus(config)
preferences = load_preferences(config, corpus.tokenizer)
model = build_model(config, corpus.tokenizer)
teacher = build_teacher(config, corpus.tokenizer)

print(f"teacher parameters: {sum(p.numel() for p in teacher.parameters()):,}")
for phase in ("clusters", "ae", "prior", "value", "rank"):
    print(
        f"{phase} parameters: {sum(p.numel() for p in model.phase_parameters(phase)):,}"
    )

trainer = Trainer(config, model, teacher, corpus, preferences)
trainer.train()
trainer.report()
