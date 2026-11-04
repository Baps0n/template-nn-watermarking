# Встраивание ЦВЗ в изображения на основе нейронных сетей (Python), версия 1.1

Библиотека `dwm` встраивает
цифровой водяной знак (ЦВЗ, 512 бит) в RGB-изображение 512 × 512 и извлекает его.

## Установка

Требуется Python 3.10 или новее (ТЗ 4.5.2).

```
python -m venv .venv
.venv\Scripts\activate          (Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

GPU не обязателен. При наличии GPU NVIDIA с CUDA установите вариант `torch` с CUDA
(см. pytorch.org); `test_dwm_rates.py` тогда выполняет сети на GPU.

## Состав

| Файл | Назначение |
|---|---|
| `main.py` | Пример запуска: встраивание, сохранение, извлечение, метрики |
| `dwm/params.py` | Параметры программы |
| `dwm/nets.py` | Кодер и декодер (PyTorch), загрузка сетей |
| `dwm/embed.py` | Встраивание ЦВЗ |
| `dwm/extract.py` | Извлечение ЦВЗ, расчет BER |
| `dwm/blocks.py` | Разбиение изображения на блоки 32 × 32 и обратная сборка |
| `dwm/files.py` | Чтение и запись изображений и ЦВЗ с проверкой формата |
| `dwm/metrics.py` | PSNR и SSIM |
| `dwm/errors.py` | Ошибки программы (`DWMError` с идентификатором) |
| `dwm_networks.mat` | Сети (слои и веса) и матрица `c` |
| `message_.mat`, `sample.png` | Пример ЦВЗ и изображения |
| `test_dwm.py` | Испытания по ТЗ 3.1, 4.1.2, 4.1.3, 4.1.5 на 100 изображениях |
| `test_dwm_rates.py` | Испытания по ТЗ 4.1.4 (FNR, FPR) |
| `dwm_test_utils.py` | Вспомогательные функции испытаний |

## Запуск

```
python main.py              встраивание и извлечение (параметры - в начале файла)
python test_dwm.py          испытания на 100 изображениях
python test_dwm_rates.py    испытания FNR / FPR
```

Наборы данных для испытаний читаются из папки `data` внутри проекта (переменная
`data_folder` в начале `test_dwm.py` и `test_dwm_rates.py`): `data\cover_samples`,
`data\watermarks`, `data\attacked_screencam`. Папки не изменяются. Содержимое data: https://disk.360.yandex.ru/d/TwSl-FCam9snrA.

## Использование как библиотеки

```python
import dwm

p = dwm.Params()
encoder, decoder, c, device = dwm.load_nets(p)
cover = dwm.read_image('sample.png', 'изображение-контейнер', p.IMG_SIZE)
message = dwm.load_message('message_.mat')               # или dwm.bits_to_message(bits)
stego, t_embed = dwm.embed(cover, message, encoder, c, p)
dwm.write_image(stego, 'watermarked_container.png')      # .png или .jpg
m_ex, t_extract = dwm.extract(dwm.read_image('watermarked_container.png',
                              'изображение с ЦВЗ', p.IMG_SIZE), decoder, p)
print(dwm.ber(message, m_ex), dwm.psnr(cover, stego), dwm.ssim(cover, stego))
```

## Формат данных

- Изображения: RGB, 512 × 512, 8 бит на канал, PNG или JPEG. ЦВЗ встраивается в канал R.
- ЦВЗ `message`: бинарная матрица 2 × 256, столбец i — 2 бита блока i. Блоки 32 × 32
  нумеруются по столбцам изображения (сверху вниз, затем слева направо).
  512 бит → матрица: `dwm.bits_to_message(bits)` (биты 2i−1 и 2i → блок i);
  обратно: `dwm.message_to_bits(message)`.
- Извлеченный ЦВЗ сохраняется в `.mat`: `m_ex` (2 × 256) и `bits_ex` (512 бит).
