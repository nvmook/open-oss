"""Скачивает тексты, обучает токенизатор и пишет токены в .bin (uint16). Запускать на CPU."""
import argparse, itertools, os, sys
import numpy as np
import sentencepiece as spm
from datasets import load_dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MODEL, IM_START, IM_END

SOURCES = {  # имя: (датасет, конфиг, доля токенов)
    "ru": ("HuggingFaceFW/fineweb-2", "rus_Cyrl", 0.7),
    "en": ("HuggingFaceFW/fineweb-edu", "default", 0.3),
}
SHARD = 50_000_000


def texts(name, config):
    for row in load_dataset(name, config, split="train", streaming=True):
        t = row["text"].strip()
        if 200 <= len(t) <= 20_000:
            yield t


def train_tokenizer(out):
    mixed = itertools.chain.from_iterable(
        itertools.islice(texts(n, c), int(200_000 * share)) for n, c, share in SOURCES.values())
    spm.SentencePieceTrainer.train(
        sentence_iterator=mixed, model_prefix=f"{out}/tokenizer",
        vocab_size=MODEL["vocab_size"], model_type="bpe", byte_fallback=True,
        character_coverage=0.9999, user_defined_symbols=[IM_START, IM_END, "\n"],
        unk_id=0, bos_id=1, eos_id=2, pad_id=-1, normalization_rule_name="identity",
        remove_extra_whitespaces=False, input_sentence_size=1_000_000,
        train_extremely_large_corpus=False)


def save(path, buf):
    np.asarray(buf, dtype=np.uint16).tofile(path)
    print("saved", path, len(buf), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/kaggle/working/tokens")
    p.add_argument("--tokens", type=int, default=1_000_000_000)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(f"{a.out}/tokenizer.model"):
        train_tokenizer(a.out)
    sp = spm.SentencePieceProcessor(model_file=f"{a.out}/tokenizer.model")
    val_done = False
    for lang, (name, config, share) in SOURCES.items():
        it, total, buf, shard = texts(name, config), 0, [], 0
        while total < a.tokens * share:
            batch = list(itertools.islice(it, 2000))
            if not batch:
                break
            for ids in sp.encode(batch, num_threads=os.cpu_count()):
                buf += ids + [2]
                total += len(ids) + 1
            if lang == "ru" and not val_done and len(buf) >= 2_000_000:
                save(f"{a.out}/val.bin", buf[:2_000_000])
                buf, val_done = buf[2_000_000:], True
            elif val_done or lang != "ru":
                if len(buf) >= SHARD:
                    save(f"{a.out}/train_{lang}_{shard:03d}.bin", buf)
                    buf, shard = [], shard + 1
        if buf:
            save(f"{a.out}/train_{lang}_{shard:03d}.bin", buf)


if __name__ == "__main__":
    main()
