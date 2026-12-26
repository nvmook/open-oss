"""Предобучение и дообучение на диалогах. Запуск: torchrun --nproc_per_node=2 train.py pretrain ..."""
import argparse, glob, json, math, os, random, time
import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import LlamaConfig, LlamaForCausalLM
import config as C


def pretrain_data(folder):
    files = sorted(glob.glob(f"{folder}/train_*.bin"))
    assert files, f"нет train_*.bin в {folder}"
    arrs = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
    weights = [len(x) for x in arrs]

    def batch(n):
        xs = []
        for arr in random.choices(arrs, weights=weights, k=n):
            i = random.randrange(len(arr) - C.SEQ_LEN - 1)
            xs.append(torch.from_numpy(arr[i:i + C.SEQ_LEN + 1].astype(np.int64)))
        x = torch.stack(xs)
        return x[:, :-1], x[:, 1:]
    return batch


def encode_chat(sp, messages):
    """ChatML; loss считается только на ответах ассистента (-100 в остальных местах)."""
    ids, labels = [1], [-100]
    start, end = sp.piece_to_id(C.IM_START), sp.piece_to_id(C.IM_END)
    for m in messages:
        head = [start] + sp.encode(m["role"] + "\n")
        body = sp.encode(m["content"]) + [end]
        tail = sp.encode("\n")
        ids += head + body + tail
        train = m["role"] == "assistant"
        labels += [-100] * len(head) + (body if train else [-100] * len(body)) + [-100] * len(tail)
    return ids, labels


def chat_data(folder, sp):
    rows = []
    for f in glob.glob(f"{folder}/*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            rows += [encode_chat(sp, json.loads(l)["messages"]) for l in fh if l.strip()]
    rows = [r for r in rows if len(r[0]) <= C.SEQ_LEN + 1]
    assert rows, f"нет диалогов в {folder}"
    print("диалогов:", len(rows))

    def batch(n):
        xs = torch.zeros(n, C.SEQ_LEN + 1, dtype=torch.long) + 2
        ys = torch.full_like(xs, -100)
        for k, (ids, lab) in enumerate(random.choices(rows, k=n)):
            xs[k, :len(ids)] = torch.tensor(ids)
            ys[k, :len(lab)] = torch.tensor(lab)
        return xs[:, :-1], ys[:, 1:]
    return batch


def loss_fn(model, x, y):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=x, use_cache=False).logits
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def report(model, sp, mode, val):
    model.eval()
    if val is not None:
        losses = []
        for i in range(0, 40 * C.SEQ_LEN, C.SEQ_LEN):
            t = torch.from_numpy(val[i:i + C.SEQ_LEN + 1].astype(np.int64))[None].cuda()
            losses.append(loss_fn(model, t[:, :-1], t[:, 1:]).item())
        print(f"val_loss {np.mean(losses):.3f}", flush=True)
    for q in (C.PROMPTS if mode == "pretrain" else C.CHAT_PROMPTS):
        if mode == "pretrain":
            ids, stop = [1] + sp.encode(q), 2
        else:
            start, stop = sp.piece_to_id(C.IM_START), sp.piece_to_id(C.IM_END)
            ids = [1, start] + sp.encode("user\n" + q) + [stop] + sp.encode("\n")
            ids += [start] + sp.encode("assistant\n")
        x = torch.tensor([ids]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(x, max_new_tokens=60, do_sample=True, temperature=0.7,
                                 top_p=0.9, repetition_penalty=1.15, eos_token_id=stop, pad_token_id=2)
        print(f"> {q}\n{sp.decode(out[0, len(ids):].tolist())}\n", flush=True)
    model.train()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pretrain", "sft"])
    p.add_argument("--data", required=True, help="папка с .bin или .jsonl")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", default="/kaggle/working/ckpt")
    p.add_argument("--resume", help="ckpt.pt прошлой сессии того же режима")
    p.add_argument("--init", help="ckpt.pt предобучения (старт sft)")
    p.add_argument("--hours", type=float, default=11.0)
    a = p.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    torch.manual_seed(42)
    cfg = C.PRETRAIN if a.mode == "pretrain" else C.SFT
    steps = math.ceil(cfg["total_tokens"] / (cfg["batch"] * cfg["accum"] * world * C.SEQ_LEN))

    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    model = LlamaForCausalLM(LlamaConfig(**C.MODEL)).cuda()
    ck = None
    if a.resume or a.init:
        ck = torch.load(a.resume or a.init, map_location="cpu")
        model.load_state_dict(ck["model"])
    decay = [w for w in model.parameters() if w.dim() > 1]
    rest = [w for w in model.parameters() if w.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": rest, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda")
    step = 0
    if a.resume:
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
    del ck
    ddp = DDP(model, device_ids=[local])
    random.seed(1000 * step + rank)

    batch = pretrain_data(a.data) if a.mode == "pretrain" else chat_data(a.data, sp)
    val = None
    if a.mode == "pretrain" and os.path.exists(f"{a.data}/val.bin"):
        val = np.memmap(f"{a.data}/val.bin", dtype=np.uint16, mode="r")

    os.makedirs(a.out, exist_ok=True)
    if rank == 0:
        print(f"параметров {model.num_parameters()/1e6:.1f}M, шагов {steps}, старт с {step}")

    def save():
        if rank:
            return
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step}, f"{a.out}/ckpt.tmp")
        os.replace(f"{a.out}/ckpt.tmp", f"{a.out}/ckpt.pt")

    started = last_save = last_log = time.time()
    while step < steps:
        warm = min(1.0, (step + 1) / cfg["warmup"])
        prog = max(0, step - cfg["warmup"]) / max(1, steps - cfg["warmup"])
        lr = cfg["lr"] * warm * (0.1 + 0.45 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr
        for micro in range(cfg["accum"]):
            x, y = batch(cfg["batch"])
            sync = micro == cfg["accum"] - 1
            ctx = torch.enable_grad() if sync else ddp.no_sync()
            with ctx:
                loss = loss_fn(ddp, x.cuda(), y.cuda()) / cfg["accum"]
                scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1

        now = time.time()
        if rank == 0 and step % 20 == 0:
            speed = 20 * cfg["batch"] * cfg["accum"] * world * C.SEQ_LEN / (now - last_log)
            left = (steps - step) * cfg["batch"] * cfg["accum"] * world * C.SEQ_LEN / speed / 3600
            print(f"step {step}/{steps} loss {loss.item()*cfg['accum']:.3f} "
                  f"{speed:.0f} tok/s, осталось {left:.1f} ч", flush=True)
            last_log = now
        if rank == 0 and step % 500 == 0:
            report(model, sp, a.mode, val)
            last_log = time.time()
        stop = torch.tensor(int(now - started > a.hours * 3600), device="cuda")
        dist.broadcast(stop, 0)
        if now - last_save > 1800 and rank == 0:
            save()
            last_save = now
        if stop.item():
            break

    save()
    if rank == 0:
        report(model, sp, a.mode, val)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
