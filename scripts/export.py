"""ckpt.pt -> папка Hugging Face (локально, без загрузки куда-либо) для конвертации в GGUF."""
import argparse, os, shutil, sys
import torch
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MODEL

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("tokenizer")
p.add_argument("--out", default="/kaggle/working/open-oss-hf")
a = p.parse_args()
model = LlamaForCausalLM(LlamaConfig(**MODEL))
model.load_state_dict(torch.load(a.ckpt, map_location="cpu")["model"])
model.save_pretrained(a.out)
LlamaTokenizer(vocab_file=a.tokenizer, legacy=False).save_pretrained(a.out)
shutil.copy(a.tokenizer, f"{a.out}/tokenizer.model")
print("готово:", a.out)
