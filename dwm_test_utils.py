"""Вспомогательные функции испытаний (test_dwm.py, test_dwm_rates.py)."""

import csv
import os
import re
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import correlate

from dwm import DWMError
from dwm.embed import gaussian_noise, to_uint8
from dwm.files import bits_to_message

NOISE_VAR = 0.001   # дисперсия гауссовского шума (для яркости в [0, 1])
BLUR_SIGMA = 0.5    # СКО ядра размытия по Гауссу 3 x 3
TMP = os.path.join(tempfile.gettempdir(), 'dwm_test')  # временный файл, один на все испытания


def read_image(path, IMG_SIZE):
    """Чтение тестового изображения с проверкой: RGB, IMG_SIZE x IMG_SIZE, 8 бит на канал."""
    if not os.path.isfile(path):
        raise DWMError('DWM:testData', 'Не найден файл %s.' % path)
    with Image.open(path) as im:
        img = np.array(im)
    if img.shape != (IMG_SIZE, IMG_SIZE, 3) or img.dtype != np.uint8:
        raise DWMError('DWM:testImage', 'Изображение %s должно быть RGB %d x %d, 8 бит на '
                       'канал.' % (path, IMG_SIZE, IMG_SIZE))
    return img


def read_watermark(path):
    """ЦВЗ из текстового файла: 512 значений 0/1, преобразование в матрицу 2 x 256
    (биты 2i-1 и 2i -> блок i)."""
    if not os.path.isfile(path):
        raise DWMError('DWM:testData', 'Не найден файл ЦВЗ %s.' % path)
    with open(path) as f:
        bits = np.array([int(v) for v in re.findall(r'-?\d+', f.read())])
    if bits.size != 512 or not np.isin(bits, [0, 1]).all():
        raise DWMError('DWM:testWatermark', 'Файл %s должен содержать 512 значений 0 и 1.' % path)
    return bits_to_message(bits)


def attack(img, name, rng):
    """Воздействия на изображение с ЦВЗ при испытаниях (ТЗ 3.1, 4.1.3, 4.1.4):
      'png'     - сохранение в PNG и чтение из файла (без потерь);
      'jpeg100' - сохранение в JPEG с качеством 100 и чтение из файла;
      'jpeg50', 'jpeg80' - сжатие JPEG с QF = 50 и 80;
      'noise'   - гауссовский шум с дисперсией 0,001 (для яркости в диапазоне [0, 1]);
      'blur'    - размытие по Гауссу с ядром 3 x 3 и СКО 0,5."""
    if name == 'png':
        Image.fromarray(img).save(TMP + '.png')
        with Image.open(TMP + '.png') as im:
            return np.array(im)
    if name in ('jpeg100', 'jpeg80', 'jpeg50'):
        Image.fromarray(img).save(TMP + '.jpg', quality=int(name[4:]))
        with Image.open(TMP + '.jpg') as im:
            return np.array(im)
    if name == 'noise':
        return gaussian_noise(img, NOISE_VAR, rng)
    if name == 'blur':
        x = np.arange(-1, 2)
        g = np.exp(-x ** 2 / (2 * BLUR_SIGMA ** 2))
        k = np.outer(g, g)
        k /= k.sum()
        out = np.empty_like(img)
        for ch in range(img.shape[2]):
            out[:, :, ch] = to_uint8(correlate(img[:, :, ch].astype(np.float64), k, mode='nearest'))
        return out
    raise DWMError('DWM:testAttack', 'Неизвестное воздействие %s.' % name)


def report(requirement, ok, value):
    """Вывод результата проверки требования ТЗ: [ВЫПОЛНЕНО] или [НЕ ВЫПОЛНЕНО]."""
    print('[%s] %s: %s' % ('ВЫПОЛНЕНО' if ok else 'НЕ ВЫПОЛНЕНО', requirement, value))


def write_csv(path, columns):
    """Сохранение результатов по изображениям: columns - словарь {имя столбца: значения}."""
    names = list(columns)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(names)
        for row in zip(*[columns[n] for n in names]):
            w.writerow(row)


def list_images(folder):
    """Имена файлов *.jpg в папке, по алфавиту."""
    if not os.path.isdir(folder):
        raise DWMError('DWM:testData', 'Не найдена папка %s.' % folder)
    return sorted(f for f in os.listdir(folder) if f.lower().endswith('.jpg'))
