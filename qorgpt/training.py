"""Single-process CPU training on GitHub Actions."""
import math
import random

import torch
import torch.nn.functional as F

from . import checkpoint
from .actions import require_actions
from .dataset import PretrainData, SftData, collate, iter_local, to_messages
from .export import export_weights
from .model import Luna
from .tokenizer import Tokenizer, train_tokenizer
from .utils import load_config, log, work_dir, write_json


def lr_factor(step, total, warmup, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


def loss_sum(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum")


@torch.no_grad()
def validate(model, data, batches, micro):
    model.eval()
    total, count = 0., 0
    for i in range(0, min(len(data), batches * micro), micro):
        x, y = collate([data[j] for j in range(i, min(i + micro, len(data)))])
        total += loss_sum(model, x, y).item()
        count += int((y != -100).sum())
    model.train()
    if not count:
        raise ValueError("Нет целей для валидации")
    return total / count


def examples(rows, tok, length, stage):
    samples = []
    for messages in rows:
        ids, labels = tok.chat_example(messages)
        if len(ids) > length + 1:
            continue
        target = ids if stage == "pretraining" else labels
        if any(t != -100 for t in target[1:]):
            samples.append((torch.tensor(ids[:-1]), torch.tensor(target[1:])))
    if not samples:
        raise ValueError("Нет подходящих диалогов")
    return samples


def fit(model, train, val, cfg, stage):
    require_actions()
    t = cfg[stage]["train"]
    batch, micro = t["batch"], t["micro_batch"]
    epochs = t.get("epochs", 1)
    total = epochs * math.ceil(len(train) / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"],
                            betas=(0.9, 0.95))
    order = list(range(len(train)))
    rng = random.Random(cfg["seed"])
    model.grad_checkpointing = t["grad_checkpointing"]
    out = work_dir() / "checkpoints" / stage
    out.mkdir(parents=True, exist_ok=True)
    step, best = 0, math.inf
    model.train()
    for epoch in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(train), batch):
            group = [train[j] for j in order[start:start + batch]]
            count = sum(int((y != -100).sum()) for _, y in group)
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(group), micro):
                x, y = collate(group[i:i + micro])
                (loss_sum(model, x, y) / count).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"], error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = t["lr"] * lr_factor(
                step, total, min(t["warmup"], max(1, total // 5)), t["min_lr"] / t["lr"])
            opt.step()
            step += 1
        loss = validate(model, val, t["eval_batches"], micro)
        if not math.isfinite(loss):
            raise RuntimeError("Некорректный validation loss")
        log(f"{stage} CPU epoch={epoch+1} step={step}/{total} val_loss={loss:.4f}")
        if loss < best:
            best = loss
            checkpoint.save({"model": model.state_dict(), "config": cfg},
                            out / "final.pt", keep_previous=False)
        write_json(out / "metrics.json", {"steps": step, "val_loss": loss, "best_val_loss": best})
    model.load_state_dict(checkpoint.load(out / "final.pt")["model"])


def mini_data(cfg):
    require_actions()
    rows = [to_messages(row) for row in iter_local("data/mini/*.jsonl")]
    random.Random(cfg["seed"]).shuffle(rows)
    split = max(1, len(rows) // 10)
    val, train = rows[:split], rows[split:]
    folder = work_dir() / "tokenizer"
    folder.mkdir(parents=True, exist_ok=True)
    corpus = folder / "corpus.txt"
    corpus.write_text("\n".join(m["content"] for row in train for m in row), encoding="utf-8")
    mc = cfg["model"]
    tok = train_tokenizer(corpus, folder, mc["vocab_size"], hard_limit=False)
    corpus.unlink()
    mc["vocab_size"] = tok.vocab_size
    return train, val


def main():
    require_actions()
    torch.set_default_device("cpu")
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    mc = cfg["model"]
    w = work_dir()
    if cfg["smoke"]:
        rows = mini_data(cfg)
    elif Tokenizer(w / "tokenizer/tokenizer.model").vocab_size != mc["vocab_size"]:
        raise ValueError("Размер словаря не совпадает с конфигом")
    model = Luna(mc).cpu()
    log(f"CPU | {model.num_parameters():,} parameters")
    for stage in ("pretraining", "sft"):
        if cfg["smoke"]:
            tok = Tokenizer(w / "tokenizer/tokenizer.model")
            samples = [examples(part, tok, mc["max_seq_len"], stage) for part in rows]
        elif stage == "pretraining":
            samples = [PretrainData(w / "data/pretrain", split, mc["max_seq_len"])
                       for split in ("train", "val")]
        else:
            samples = [SftData(w / "data/sft", split) for split in ("train", "val")]
        if not all(map(len, samples)):
            raise ValueError("Пустая обучающая или проверочная выборка")
        fit(model, *samples, cfg, stage)
    export_weights()


if __name__ == "__main__":
    main()
