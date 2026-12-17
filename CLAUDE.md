# CLAUDE.md — как работать с этим проектом

Проект: локальный ffmpeg-пайплайн, который делает видео «фотореалистичным»
(дебандинг, хроматическая аберрация, CAS, виньетка, плёночное зерно) и выдаёт
4 версии: 1080p/4K × H.264/HEVC-10bit. Пользователи обычно пишут по-русски — отвечай
на языке пользователя.

## Типичная просьба: «улучши / обработай видео X»

1. **Проверь окружение**: `ffmpeg -version` (нужен ≥ 8, с libx264/libx265),
   `python3 -c "import numpy"`. Если чего-то нет — скажи, как поставить
   (macOS: `brew install ffmpeg`; Ubuntu: `sudo apt install ffmpeg`;
   `pip install -r requirements.txt`), и спроси, ставить ли.
2. **Найди исходник**: путь от пользователя → передавай через `SRC=...`.
   Не копируй большие файлы без нужды. Покажи `ffprobe` (разрешение, fps,
   длительность, есть ли звук).
3. **Предупреди о времени**: 4K-версии на 100 с ролика — 25–35 мин каждая.
   Если пользователь не просил все 4 версии, предложи начать с `ONLY=1080h264`.
4. **Запусти рендер в фоне** (он долгий):
   `SRC=<путь> pipeline/render.sh` (или с `ONLY=...`). Лог: `work/photoreal.log`.
5. **Проверь**: `SRC=<путь> pipeline/verify.sh`. Перескажи итог: что PASS, что FAIL
   и почему. Проверка зерна по умолчанию информационная; чтобы сделать её строгой,
   найди статичный среднетоновый участок и задай `GOLD_SS/GOLD_X/GOLD_Y`.
6. Назови готовые файлы в `deliver/` и их размеры.

## Правила

- Не меняй файлы в `pipeline/filters/` без прочтения раздела «Грабли» в
  `docs/CALIBRATION_NOTES.md`: запятые внутри `lut/lut2` должны быть `\,`,
  `;` — разделитель цепочек, перевод строки — нет.
- `render.sh` не прерывает весь прогон при ошибке одной версии — смотри лог.
- `input/`, `work/`, `deliver/` не коммитятся (большие медиафайлы).
- Modal-часть (`modal/`) — только для картинок и стоит денег (GPU). Деплой и вызовы —
  только по явной просьбе пользователя; токен хранится в Modal secret
  `photoreal-finish`, никогда не в репозитории.

## Быстрый smoke-тест (без своего видео)

```bash
mkdir -p work/smoke
ffmpeg -v error -y -f lavfi -i testsrc2=s=1920x1080:r=24:d=2 \
  -f lavfi -i sine=f=440:d=2:sample_rate=48000 -c:v libx264 -pix_fmt yuv420p \
  -c:a aac -shortest work/smoke/src.mp4
SRC=work/smoke/src.mp4 WORK=work/smoke DELIVER=work/smoke/out ONLY=1080h264 pipeline/render.sh
SRC=work/smoke/src.mp4 WORK=work/smoke DELIVER=work/smoke/out pipeline/verify.sh
```
