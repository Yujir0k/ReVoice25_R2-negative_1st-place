# ReVoice25: Решение занявшее 1-ое место на хакатоне (R² negative)

Это репозиторий с финальным решением для хакатона **MTУСИ ReVoice25**.  
Наша команда **R² negative** заняла **1 место**.

## О задаче

На ReVoice25 требовалось восстановить качество речи, искажённой:
- фоновым шумом,
- реверберацией,
- артефактами кодеков.

На лидерборде учитывались метрики `MSE`, `SI-SNR`, `STOI`, но финальная оценка проводилась экспертами по `MOS`, поэтому ключевой приоритет решения: **естественный и комфортный для прослушивания голос без роботизации**.

## Почему не baseline в лоб

В baseline использовался `miipher` (генеративный подход), который в ряде кейсов давал слышимые искажения тембра и "роботизацию".  
Мы сделали ставку на **восстановление исходного голоса**, а не на генерацию новой дорожки.

## Наш подход

Финальный пайплайн в 2 этапа:

1. **DeepFilterNet2** — первичное подавление шума и части артефактов.
2. **Resemble Enhance (denoise)** — финальная чистка и повышение разборчивости.

Постобработка:
- возврат исходной частоты дискретизации,
- выравнивание длины сигнала с оригиналом,
- защита от клиппинга (peak limiting),
- устойчивый запуск на `cpu/cuda` c авто-fallback при проблемах CUDA.

## Репозиторий

- `final_solution_dfn2_resemble.py` — основной скрипт инференса.
- `requirements.txt` — зависимости.
- `README_PORTABLE.md` — дополнительная краткая инструкция по portable-запуску.
- `.gitattributes` — корректная работа с бинарными аудиофайлами.

## Быстрый старт

### 1) Создать окружение

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 2) Установить зависимости

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`torch`/`torchaudio` ставьте по официальному селектору PyTorch под свою ОС/CUDA:  
https://pytorch.org/get-started/locally/

### 3) Подготовить данные

Поместите входные `.wav` в папку `data/`.

### 4) Smoke-тест (первые 5 файлов)

```bash
python final_solution_dfn2_resemble.py --input-dir data --output-dir submission_smoke --device auto --limit 5 --overwrite --zip-output submission_smoke.zip
```

### 5) Полный прогон + сабмит

```bash
python final_solution_dfn2_resemble.py --input-dir data --output-dir submission_final_denoise --device auto --overwrite --zip-output archive.zip
```

На выходе `archive.zip` имеет плоскую структуру (`*.wav` без вложенных папок), как требуется форматом сабмита.

## Воспроизводимость

Скрипт не содержит привязок к локальным путям и запускается на любом устройстве при корректно установленном окружении.  
Поддерживаются режимы `--device auto|cpu|cuda`.

## Сертификат за первое место:

<img width="3402" height="2352" alt="Сертификат ReVoice25" src="https://github.com/user-attachments/assets/f0241dcf-01b2-41a0-95dd-2fbd43c00fb7" />

## Благодарности

Спасибо организаторам хакатона **ReVoice25 (МТУСИ)** за интересный и практико-ориентированный трек по речевым технологиям.
