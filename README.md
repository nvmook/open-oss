<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=220&color=0:1b2a6b,100:e0457b&text=qorgpt-oss&fontColor=ffffff&fontSize=64&fontAlignY=34&animation=fadeIn&desc=Русско-английская%20модель%20с%20нуля&descSize=18&descAlignY=60" width="100%" alt="qorgpt-oss">

![параметры](https://img.shields.io/badge/параметры-30M-e0457b?style=for-the-badge)
![архитектура](https://img.shields.io/badge/архитектура-Llama-1b2a6b?style=for-the-badge)
![обучение](https://img.shields.io/badge/GitHub_Actions-CPU-20beff?style=for-the-badge)
![токены](https://img.shields.io/badge/токены-600M-f5b700?style=for-the-badge)
![статус](https://img.shields.io/badge/статус-до_предобучения-56627a?style=for-the-badge)

**Небольшая языковая модель, которая учится с чистого листа.**

</div>

## ✨ Что внутри

| | |
|---|---|
| 🧠 Модель | **30 000 000 параметров**, 14 слоёв, контекст 1 024 токена |
| ⚙️ Архитектура | GQA, 12 голов внимания и 4 KV-головы, RoPE, SwiGLU, RMSNorm |
| 🔤 Токенизатор | SentencePiece BPE, словарь из 16 384 токенов |
| 📚 Предобучение | **600 млн токенов** на русском и английском, включая Python |
| 💬 Диалоги | ChatML и отдельный этап SFT |
| 💻 Обучение | CPU в GitHub Actions с автоматическим продолжением |
| 📦 Экспорт | PyTorch и Safetensors, отдельный скрипт для GGUF |

## 📊 На чём учится модель

План предобучения сохраняет все 13 источников и их доли из версии на 2 млрд токенов. Каждый источник даёт 30% прежнего количества токенов. Проверочная выборка и SFT считаются отдельно.

![Распределение 600 млн токенов по семи группам](assets/training-mix.svg)

<details>
<summary><b>Все 13 источников и их квоты</b></summary>

| Источник | Доля | Млн токенов |
|---|---:|---:|
| FineWeb-Edu | 25% | 150 |
| FineWeb-2 · русский | 17,5% | 105 |
| Википедия · русский | 10% | 60 |
| CodeSearchNet · Python | 2% | 12 |
| CodeParrot · Python | 10,5% | 63 |
| Open Web Math | 12,5% | 75 |
| Cosmopedia · Stanford | 3% | 18 |
| Cosmopedia · OpenStax | 2% | 12 |
| Cultura RU Edu | 5% | 30 |
| SmolTalk | 3% | 18 |
| RU Big Russian Dataset · диалоги | 4,5% | 27 |
| MetaMathQA | 2,5% | 15 |
| RU Big Russian Dataset · математика | 2,5% | 15 |
| **Всего** | **100%** | **600** |

[Конфигурация предобучения](configs/pretraining.yaml) · [Обработка данных и лицензии](docs/datasets.md)

</details>

## 🚀 Запуск на CPU в GitHub Actions

1. Открой [**Actions → Train CPU**](https://github.com/nvmook/qorgpt-oss/actions/workflows/train.yml) и нажми **Run workflow**.
2. Введи версию модели в `version` (например, `0.1` или `1.1`). Выбери `prerelease` для предварительной публикации или `release` для стабильной.
3. Укажи число сессий в `sessions` от 1 до 20. По умолчанию их три. Для нового обучения оставь `resume_run` пустым.
4. После завершения обучения workflow публикует веса и токенизатор в [Releases](https://github.com/nvmook/qorgpt-oss/releases). Архив также доступен в **Artifacts**.

> [!IMPORTANT]
> Перед плановой остановкой тренер сохраняет прогресс. Если остались сессии, Actions продолжит обучение автоматически. Когда лимит исчерпан, введи ID последнего приостановленного запуска в `resume_run` в течение 7 дней. Нужны прежние ветка, коммит, версия и тип релиза.

<details>
<summary><b>💬 Как запустить чат с обученной моделью</b></summary>

Распакуй артефакт в корень проекта. В окружении с установленными зависимостями выполни команду для версии `0.1`. Для другой версии замени номер в имени файла.

```bash
python scripts/chat.py --model dist/qorgpt-oss-0.1.pt --tokenizer dist/tokenizer.model
```

</details>

## 🗺️ План

- [x] Подготовка данных и код обучения
- [x] Пробный прогон на CPU и проверка восстановления весов
- [ ] Полное предобучение на 600 млн токенов
- [ ] Дообучение на диалогах и оценка качества
- [ ] Android-приложение

[Архитектура](docs/architecture.md) · [Обучение](docs/training.md) · [Инференс](docs/inference.md)

> [!WARNING]
> Модель может выдумывать факты и ошибаться в коде. Проверяй важные ответы.
