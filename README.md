<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=220&color=0:1b2a6b,100:e0457b&text=open-oss&fontColor=ffffff&fontSize=64&fontAlignY=34&animation=fadeIn&desc=Русско-английская%20модель%20с%20нуля&descSize=18&descAlignY=60" width="100%" alt="open-oss">

![параметры](https://img.shields.io/badge/параметры-100M-e0457b?style=for-the-badge)
![архитектура](https://img.shields.io/badge/архитектура-Llama-1b2a6b?style=for-the-badge)
![обучение](https://img.shields.io/badge/Kaggle-2×T4-20beff?style=for-the-badge)
![статус](https://img.shields.io/badge/статус-до_обучения-f5b700?style=for-the-badge)

**Небольшая языковая модель, которая учится с чистого листа.**

</div>

## ⚠️ Discontinuation Notice

**This project has been discontinued.

**Development and maintenance have officially stopped. No further updates, bug fixes, or new features are planned.

**The repository remains available for archival and reference purposes.

**Thank you to everyone who supported this project.

## ✨ Что внутри

| | |
|---|---|
| 🧠 Модель | ~100M параметров, контекст 1024 |
| 🔤 Токенизатор | SentencePiece BPE, 16K |
| 📚 Данные | FineWeb: 70% русский, 30% английский |
| 💬 Диалоги | ChatML |
| 📦 Экспорт | Hugging Face формат → GGUF |

## 🚀 Запуск на Kaggle

**1. Данные** (без GPU, интернет включён)

```bash
pip install -r requirements.txt
python scripts/prepare.py
```

Для пробы добавь `--tokens 20000000 --out /kaggle/working/test`.

**2. Предобучение** (2× T4, `T` — путь к папке tokens)

```bash
torchrun --nproc_per_node=2 train.py pretrain --data T --tokenizer T/tokenizer.model
```

Продолжить в новой сессии: добавь `--resume .../ckpt.pt`.

**3. Диалоги**

```bash
torchrun --nproc_per_node=2 train.py sft --data data/chat \
  --tokenizer T/tokenizer.model --init .../ckpt.pt --out /kaggle/working/sft
```

<details>
<summary><b>4. Экспорт в GGUF</b></summary>

```bash
python scripts/export.py /kaggle/working/sft/ckpt.pt T/tokenizer.model
git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python llama.cpp/convert_hf_to_gguf.py /kaggle/working/open-oss-hf --outfile open-oss.gguf
```

</details>

## 🗺️ План

- [x] Код подготовки данных и обучения
- [ ] Пробный запуск
- [ ] Полное предобучение
- [ ] Большой набор диалогов
- [ ] Android-приложение

> [!WARNING]
> Это маленькая модель: она может выдумывать факты и ошибаться в коде. `data/chat/example.jsonl` — только образец формата.
