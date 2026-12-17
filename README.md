# photoreal-video-pipeline

Воспроизводимый пайплайн, который делает видео «фотореалистичным»: из **одного**
исходника собирает 4 файла (1080p / 4K × H.264 / HEVC 10-bit) с дебандингом,
хроматической аберрацией, резкостью (CAS), виньеткой и калиброванным плёночным
зерном. Звук копируется без перекодирования.

Плюс облачная часть на [Modal](https://modal.com) для **картинок** (кадров):
SDXL + ControlNet-Tile доработка текстур и ESRGAN/SwinIR апскейл на GPU.

Проект рассчитан на запуск через **[Claude Code](https://claude.com/claude-code)**:
открываешь папку в Claude Code и пишешь «улучши видео input/моё.mp4» — Claude
сам проверит зависимости, запустит рендер и проверки (см. `CLAUDE.md`).

---

## 1. Что нужно

| Что | Зачем | Как поставить |
|---|---|---|
| **ffmpeg ≥ 8** (с libx264, libx265) | весь видео-пайплайн | macOS: `brew install ffmpeg` · Ubuntu: `sudo apt install ffmpeg` · Windows: WSL + apt |
| **Python 3.10+** и `numpy` | проверки качества (`verify.sh`) | `pip install -r requirements.txt` |
| **Claude Code** | запуск «одной фразой» | `npm install -g @anthropic-ai/claude-code` или desktop-приложение Claude |
| *(опц.)* аккаунт **Modal** | облачная обработка картинок на GPU | `pip install modal && modal setup` |

## 2. Установка

```bash
git clone https://github.com/antoshakaufman-create/photoreal-video-pipeline.git
cd photoreal-video-pipeline
pip install -r requirements.txt
```

## 3. Запуск через Claude Code (рекомендуется)

```bash
cd photoreal-video-pipeline
claude
```

И напиши, например:

- `/enhance input/my_video.mp4` — полный рендер всех 4 версий + проверка;
- «сделай только 1080p H.264 из ~/Movies/clip.mov»;
- «проверь, что получилось, и объясни, какие проверки не прошли».

Claude прочитает `CLAUDE.md`, проверит ffmpeg, положит/укажет исходник и запустит
скрипты ниже. В desktop-приложении Claude: вкладка **Code** → выбрать папку проекта.

## 4. Запуск вручную

```bash
# положи видео как input/source.mp4 или укажи путь через SRC
SRC=~/Movies/my_video.mp4 pipeline/render.sh     # рендер всех 4 версий
SRC=~/Movies/my_video.mp4 pipeline/verify.sh     # проверки качества
```

Результат — в `deliver/`, логи — в `work/photoreal.log`.

Полезные режимы (`ONLY` принимает `base,1080h264,1080hev,4kh264,4khev`):

```bash
ONLY=1080h264 pipeline/render.sh      # только один файл (base соберётся сам)
FORCE_BASE=1  pipeline/render.sh      # пересчитать base-проход
DRY_RUN=1     pipeline/render.sh      # показать команды, ничего не рендерить
PKG=myclip    pipeline/render.sh      # префикс имён выходных файлов
```

### Время и место

На 100-секундном 1080p-ролике (Apple Silicon): 1080p H.264 ≈ 4 мин, 1080p HEVC ≈ 13 мин,
4K H.264 ≈ 24 мин, 4K HEVC ≈ 35 мин. Промежуточный `work/photoreal_base.mkv` ≈ 2× размер
исходника, 4K H.264 ≈ 3 ГБ на 100 секунд.

### Входное видео

Любой формат, который читает ffmpeg. Кадр приводится к **1920×1080** (16:9), 4K-версии —
апскейл lanczos до 3840×2160. Для вертикального видео есть заготовки
`pipeline/filters/grain_4k_portrait*.txt`. Имена выходных файлов содержат `24` — это
просто метка, частота кадров берётся из исходника.

## 5. Проверки (`verify.sh`)

Все эталоны снимаются с твоего исходника автоматически:

- разрешение, fps, число кадров не меньше, чем в исходнике;
- звук скопирован бит-в-бит (MD5 AAC-пакетов), громкость (LUFS) и true peak;
- сила зерна в статичном среднетоновом окне (σ 3.5…5.0).

Окно для зерна по умолчанию подобрано под исходный ролик. Для своего видео задай
статичный участок среднего тона, иначе проверка зерна только информирует:

```bash
GOLD_SS=12.0 GOLD_X=800 GOLD_Y=500 pipeline/verify.sh
```

Код выхода: `0` — всё прошло, `1` — есть провалы, `2` — ошибка настройки.

## 6. Облачная часть на Modal (картинки, опционально)

```bash
pip install modal && modal setup
modal secret create photoreal-finish PHOTOREAL_TOKEN=$(openssl rand -hex 16)
modal deploy modal/photoreal_app.py           # SDXL + ControlNet-Tile + ffmpeg-финиш
modal deploy modal/photoreal_restore_app.py   # ESRGAN / SwinIR апскейл x4
```

Обе аппки принимают `POST <url>?token=<PHOTOREAL_TOKEN>` с байтами картинки и
возвращают PNG. Платишь за GPU (A10G по умолчанию, `PHOTOREAL_GPU` меняет).

**Бесплатно попробовать:** на бесплатном тарифе Modal (Starter, $0 + оплата вычислений)
каждый месяц начисляется **$30 кредитов** на GPU/CPU/память. GPU A10 стоит около
$0.000275/с (≈ $1/час), так что кредитов хватает на десятки часов работы. Это данные
на декабрь 2026 — актуальные условия смотри на [modal.com/pricing](https://modal.com/pricing).
Видео целиком на Modal пока не отправляется — видео-пайплайн работает локально.

## 7. Структура

```
pipeline/render.sh        рендер: base-проход + 4 версии
pipeline/verify.sh        приёмочные проверки
pipeline/filters/         графы ffmpeg-фильтров (base, зерно 1080p/4K)
pipeline/tools/           измерения зерна, кропов, гейты для картинок
modal/                    GPU-аппки для картинок
docs/CALIBRATION_NOTES.md подробные заметки о калибровке и «граблях» фильтров
input/  work/  deliver/   исходники / промежуточное / результат (в git не идут)
```

Перед правкой фильтров прочитай раздел «Грабли» в `docs/CALIBRATION_NOTES.md`.

## Лицензия

MIT — см. [LICENSE](LICENSE).
