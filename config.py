"""~100M Llama-модель open-oss."""
MODEL = dict(
    vocab_size=16000, hidden_size=768, num_hidden_layers=14,
    num_attention_heads=12, num_key_value_heads=4, intermediate_size=2048,
    max_position_embeddings=1024, rms_norm_eps=1e-5, rope_theta=10000.0,
    tie_word_embeddings=True, bos_token_id=1, eos_token_id=2,
    attn_implementation="sdpa",
)
SEQ_LEN = 1024
IM_START, IM_END = "<|im_start|>", "<|im_end|>"

PRETRAIN = dict(total_tokens=1_500_000_000, batch=24, accum=4, lr=6e-4, warmup=400)
SFT = dict(total_tokens=60_000_000, batch=24, accum=2, lr=5e-5, warmup=100)

PROMPTS = [
    "Солнечная система состоит из",
    "Оперативная память — это",
    "Вчера вечером я пошёл в магазин и",
    "The capital of France is",
]
CHAT_PROMPTS = ["привет", "как дела?", "что такое RAM?", "напиши калькулятор на python"]
