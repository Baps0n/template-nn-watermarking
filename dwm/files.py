"""Чтение и запись файлов с проверкой формата.

Формат данных:
  Изображения - RGB, 512 x 512 пикселей, 8 бит на канал (ТЗ 4.1.2, 4.1.3), PNG или JPEG.
  message - ЦВЗ, бинарная матрица 2 x 256 (512 бит, по одному столбцу на каждый
    из 256 блоков 32 x 32). Столбец i встраивается в блок i. Блоки нумеруются по столбцам
    изображения (сверху вниз, затем слева направо).
    Последовательность из 512 бит преобразуется в матрицу функцией bits_to_message
    (биты 2i-1 и 2i -> блок i), обратно - message_to_bits.
"""

import os

import numpy as np
import scipy.io as sio
from PIL import Image

from .errors import DWMError


def check_file(path, what):
    """Проверка наличия файла."""
    if not os.path.isfile(path):
        raise DWMError('DWM:fileNotFound', 'Не найден %s: %s. Проверьте путь и повторите '
                       'запуск.' % (what, path))


IMAGE_EXTS = ('.png', '.jpg', '.jpeg')  # допустимые форматы изображения с ЦВЗ


def check_output_path(path, exts, what):
    """Проверка пути для записи до начала работы: расширение из exts и существующая папка."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in exts:
        raise DWMError('DWM:outputPath', 'Путь для %s %s должен иметь расширение %s.'
                       % (what, path, ', '.join(exts)))
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        raise DWMError('DWM:outputPath', 'Не найдена папка %s для %s. Проверьте путь и '
                       'повторите запуск.' % (folder, what))


def check_image(img, IMG_SIZE, name='Изображение'):
    """Проверка массива изображения: IMG_SIZE x IMG_SIZE, 8 бит на канал (uint8), RGB."""
    img = np.asarray(img)
    if img.ndim < 2 or img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
        raise DWMError('DWM:imageSize', '%s должно иметь размер %dx%d, получено %s.'
                       % (name, IMG_SIZE, IMG_SIZE, 'x'.join(str(v) for v in img.shape[:2])))
    if img.dtype != np.uint8:
        raise DWMError('DWM:imageDepth', '%s должно иметь 8 бит на канал.' % name)
    if img.ndim != 3 or img.shape[2] != 3:
        raise DWMError('DWM:imageChannels', '%s должно быть RGB.' % name)


def read_image(path, what, IMG_SIZE):
    """Чтение изображения с проверкой: IMG_SIZE x IMG_SIZE, 8 бит на канал, RGB."""
    check_file(path, what)
    try:
        with Image.open(path) as im:
            img = np.array(im)
    except (OSError, ValueError, SyntaxError):
        raise DWMError('DWM:imageFile', 'Файл %s не является изображением PNG или JPEG либо '
                       'поврежден.' % path) from None
    check_image(img, IMG_SIZE, 'Изображение %s' % path)
    return img


def write_image(img, path):
    """Сохранение изображения: PNG без потерь или JPEG с качеством 100 (по расширению)."""
    check_output_path(path, IMAGE_EXTS, 'изображения с ЦВЗ')
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.jpg', '.jpeg'):
        Image.fromarray(img).save(path, quality=100)
    else:
        Image.fromarray(img).save(path)


def load_message(path):
    """Загрузка ЦВЗ: переменная message (2 x 256) из .mat-файла."""
    check_file(path, 'файл ЦВЗ')
    try:
        S = sio.loadmat(path)
    except Exception:
        raise DWMError('DWM:messageFile', 'Файл %s не удалось прочитать как .mat-файл.'
                       % path) from None
    if 'message' not in S:
        raise DWMError('DWM:messageFile', 'Файл %s должен содержать переменную message '
                       '(2x256).' % path)
    return np.asarray(S['message'])


def check_message(message, L, N, SIZE):
    """Проверка ЦВЗ: матрица L x N (по одному столбцу на блок SIZE x SIZE), значения 0 и 1."""
    message = np.asarray(message)
    if message.shape != (L, N):
        raise DWMError('DWM:messageSize', 'ЦВЗ должен быть матрицей %d x %d (по числу блоков '
                       '%dx%d в изображении), получено %s.'
                       % (L, N, SIZE, SIZE, list(message.shape)))
    if (not (np.issubdtype(message.dtype, np.number) or message.dtype == bool)
            or not np.isin(message, [0, 1]).all()):
        raise DWMError('DWM:messageBinary', 'ЦВЗ должен содержать только значения 0 и 1.')


def save_extracted(path, m_ex):
    """Сохранение извлеченного ЦВЗ: матрица m_ex (2 x 256) и последовательность bits_ex."""
    sio.savemat(path, {'m_ex': m_ex.astype(np.float64),
                       'bits_ex': message_to_bits(m_ex).astype(np.float64)[None, :]})


def bits_to_message(bits, L=2):
    """512 бит -> матрица L x 256 (биты 2i-1 и 2i -> блок i)."""
    return np.asarray(bits).reshape(L, -1, order='F')


def message_to_bits(message):
    """Матрица L x 256 -> последовательность 512 бит (обратно bits_to_message)."""
    return np.asarray(message).reshape(-1, order='F')
