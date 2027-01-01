"""Single-process CPU training on GitHub Actions."""
import math
import os
import time
import random

import psutil
import torch
import torch.nn.functional as F

from . import checkpoint
from .actions import require_actions
from .dataset import PretrainData, SftData, collate, iter_local, to_messages
from .export import export_weights
from .generation import generate
from .model import QorGPT
from .tokenizer import Tokenizer, train_tokenizer
from .utils import load_config, log, sha256_file, work_dir, write_json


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


def pause_due():
    return time.time() >= float(os.getenv("QORGPT_DEADLINE", "inf"))


def fingerprint(w, cfg):
    files = [w / "tokenizer/tokenizer.model"]
    if not cfg["smoke"]:
        files.extend(sorted(p for p in (w / "data").rglob("*") if p.suffix in {".bin", ".npy"}))
    return {"commit": os.getenv("GITHUB_SHA"), "config": cfg,
            "files": {str(p.relative_to(w)): sha256_file(p) for p in files}}


def sample_text(model, tok, stage):
    if stage == "pretraining":
        prompt = "Москва — это"
        ids = [tok.bos_id] + tok.encode(prompt)
    else:
        prompt = "Что такое компьютер?"
        ids = tok.chat_prompt([{"role": "user", "content": prompt}])
    result = generate(model, ids, max_new_tokens=40, temperature=0,
                      eos_ids=(tok.eos_id, tok.im_end), stop_on_loop=True)
    log(f"[{stage}] prompt={prompt!r} sample={tok.decode(result)!r}")


def target_count(data):
    if isinstance(data, PretrainData):
        return len(data) * data.seq
    if isinstance(data, SftData):
        return int(data.ntargets.sum())
    return sum(int((y != -100).sum()) for _, y in data)


def fit(model, train, val, cfg, stage, signature, state=None, tok=None):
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
    log_every = t.get("log_every", 20)
    eval_every = t.get("eval_every", total)
    token_goal = epochs * target_count(train)
    tokens = 0
    first_epoch = offset = 0
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        tokens = state["tokens"]
        first_epoch, offset = state["epoch"], state["offset"]
        step, best = state["step"], state["best"]
        # Replay only the deterministic permutations, never the gradient steps.
        for _ in range(first_epoch):
            rng.shuffle(order)
        log(f"{stage} resume step={step}/{total}")
    model.train()
    window_loss = window_tokens = 0
    window_step = step
    started = time.monotonic()
    psutil.cpu_percent()
    for epoch in range(first_epoch, epochs):
        rng.shuffle(order)
        for start in range(offset, len(train), batch):
            if pause_due():
                checkpoint.save({
                    "signature": signature, "stage": stage, "epoch": epoch,
                    "offset": start, "step": step, "tokens": tokens, "best": best,
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                }, work_dir() / "resume.pt", keep_previous=False)
                log(f"{stage} paused step={step}/{total}")
                return False
            group = [train[j] for j in order[start:start + batch]]
            count = sum(int((y != -100).sum()) for _, y in group)
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(group), micro):
                x, y = collate(group[i:i + micro])
                batch_loss = loss_sum(model, x, y)
                window_loss += batch_loss.detach().item()
                (batch_loss / count).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"], error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = t["lr"] * lr_factor(
                step, total, min(t["warmup"], max(1, total // 5)), t["min_lr"] / t["lr"])
            opt.step()
            step += 1
            tokens += count
            window_tokens += count
            evaluate = step % eval_every == 0 or start + batch >= len(train)
            if step % log_every == 0 or evaluate:
                elapsed = max(time.monotonic() - started, 1e-9)
                eta = elapsed * (total - step) / (step - window_step)
                ram = psutil.virtual_memory()
                log(f"[{stage}] epoch={epoch+1}/{epochs} step={step}/{total} "
                    f"({100*step/total:.2f}%) loss={window_loss/window_tokens:.4f} "
                    f"lr={opt.param_groups[0]['lr']:.3e} grad_norm={norm.item():.4f} "
                    f"tokens={tokens:,}/{token_goal:,} speed={window_tokens/elapsed:,.1f} tok/s "
                    f"CPU={psutil.cpu_percent():.1f}% RAM={(ram.total-ram.available)/2**30:.1f}"
                    f"/{ram.total/2**30:.1f} GiB ETA={int(eta//3600)}h{int(eta//60%60):02d}m")
                window_step = step
                window_loss = window_tokens = 0
                started = time.monotonic()
            if evaluate:
                loss = validate(model, val, t["eval_batches"], micro)
                if not math.isfinite(loss):
                    raise RuntimeError("Некорректный validation loss")
                ppl = math.exp(loss) if loss < 709 else math.inf
                log(f"[{stage}] step={step}/{total} val_loss={loss:.4f} perplexity={ppl:.2f}")
                if tok is not None:
                    sample_text(model, tok, stage)
                if loss < best:
                    best = loss
                    checkpoint.save({"model": model.state_dict(), "config": cfg},
                                    out / "final.pt", keep_previous=False)
                write_json(out / "metrics.json", {"steps": step, "tokens": tokens,
                           "val_loss": loss, "best_val_loss": best})
                started = time.monotonic()
                psutil.cpu_percent()
        offset = 0
    model.load_state_dict(checkpoint.load(out / "final.pt", weights_only=True)["model"])
    return True


def mini_data(cfg):
    require_actions()
    rows = [to_messages(row) for row in iter_local("data/mini/*.jsonl")]
    random.Random(cfg["seed"]).shuffle(rows)
    split = max(1, len(rows) // 10)
    val, train = rows[:split], rows[split:]
    folder = work_dir() / "tokenizer"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "tokenizer.model").exists():
        cfg["model"]["vocab_size"] = Tokenizer(folder / "tokenizer.model").vocab_size
        return train, val
    corpus = folder / "corpus.txt"
    corpus.write_text("\n".join(m["content"] for row in train for m in row), encoding="utf-8")
    mc = cfg["model"]
    tok = train_tokenizer(corpus, folder, mc["vocab_size"], hard_limit=False)
    corpus.unlink()
    mc["vocab_size"] = tok.vocab_size
    return train, val


def configure_cpu_threads():
    requested = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    try:
        torch.set_num_threads(requested)
    except RuntimeError as exc:
        log(f"Warning: cannot set PyTorch thread count: {exc}")
    actual = torch.get_num_threads()
    log(f"PyTorch threads: {actual} (requested {requested})")
    if actual != requested:
        log(f"Warning: continuing with {actual} CPU threads")


def main():
    require_actions()
    configure_cpu_threads()
    torch.set_default_device("cpu")
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    mc = cfg["model"]
    w = work_dir()
    if cfg["smoke"]:
        rows = mini_data(cfg)
    tok = Tokenizer(w / "tokenizer/tokenizer.model")
    if tok.vocab_size != mc["vocab_size"]:
        raise ValueError("Размер словаря не совпадает с конфигом")
    signature = fingerprint(w, cfg)
    state = checkpoint.load(w / "resume.pt", weights_only=True)
    if os.getenv("RESUME_RUN") and state is None:
        raise RuntimeError("Отсутствует контрольная точка")
    if state is not None and state["signature"] != signature:
        raise RuntimeError("Изменились версия кода, конфигурация или данные")
    model = QorGPT(mc).cpu()
    log(f"CPU | {model.num_parameters():,} parameters")
    for stage in ("pretraining", "sft"):
        if state is not None and state["stage"] != stage:
            continue
        if cfg["smoke"]:
            samples = [examples(part, tok, mc["max_seq_len"], stage) for part in rows]
        elif stage == "pretraining":
            samples = [PretrainData(w / "data/pretrain", split, mc["max_seq_len"])
                       for split in ("train", "val")]
        else:
            samples = [SftData(w / "data/sft", split) for split in ("train", "val")]
        if not all(map(len, samples)):
            raise ValueError("Пустая обучающая или проверочная выборка")
        if not fit(model, *samples, cfg, stage, signature, state, tok):
            return False
        state = None
    if state is not None:
        raise RuntimeError("Неизвестный этап обучения")
    export_weights()
    return True


if __name__ == "__main__":
    finished = main()
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"paused={str(not finished).lower()}", file=out)
