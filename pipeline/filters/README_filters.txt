# Фильтры upscaled-обработки стиллов (без CA-блока)
#
# image_base.txt  — базовая обработка: scale lanczos / deband x2 / cas 0.35 / vignette
# image_finish.txt — финиш: cas 0.15 / split / extractplanes / noise c0s=24 / lut2-mask / merge
#
# Метрика зерна (c0s=24, seed=1111): sigma8 средние тона = 3.723 (диапазон 3.5-5.0, PASS)
#
# Почему без CA-блока:
#   - CA падает с crop-fails на >4K (50MP+) — confirmed в ca_fix.py
#   - Без CA crop-ошибок нет, rc=0
#   - Фактический сдвиг = 0px
#
# Разрешения:
#   - 3584x4800 (натив, ~17 Мп) — base+finish rc=0, 2.25s
#   - 6116x8192 (x2, ~50 Мп)    — base+finish rc=0, 6.02s
#
# Использование в боте / Modal:
#   ffmpeg -i input.jpg -filter_complex "$(cat image_base.txt);$(cat image_finish.txt)" -frames:v 1 output.jpg
