"""Извлечение ЦВЗ (функция 2, ТЗ 4.1.3) и расчет BER."""

import time

import numpy as np

from .blocks import image_to_blocks
from .errors import DWMError
from .files import check_image
from .nets import run_net


def extract(Is, decoder, p):
    """Извлечение ЦВЗ из изображения Is с помощью декодера decoder.

    Is - RGB-изображение 512 x 512 x 3 (uint8); ЦВЗ извлекается из канала 1 (R);
    p - параметры. Размер определяется по самому изображению.
    Возвращает (m_ex, time_extraction): бинарная матрица 2 x 256, столбец i - блок i
    (в том же порядке, что message), и время извлечения, с (без проверки выхода декодера).
    """
    check_image(Is, p.IMG_SIZE)    # RGB IMG_SIZE x IMG_SIZE, uint8
    t_start = time.perf_counter()  # замер времени извлечения

    # Блоки рабочего канала N x 1 x SIZE x SIZE (в том же порядке, что при встраивании)
    blocks = image_to_blocks(Is[:, :, 0], p.SIZE).astype(np.float32)
    N = blocks.shape[0]  # число блоков

    # Декодер: вероятность каждого бита, округление до 0 или 1
    m_ex = np.round(run_net(decoder, blocks))
    time_extraction = time.perf_counter() - t_start

    # Проверка выхода декодера: L бит на блок, значения 0 и 1
    if m_ex.shape[0] != N or m_ex.size != p.L * N:
        raise DWMError('DWM:decoderOutput', 'Выход декодера %s не соответствует %d блокам '
                       'по %d бит.' % (list(m_ex.shape), N, p.L))
    if not np.isin(m_ex, [0, 1]).all():
        raise DWMError('DWM:decoderBinary', 'Выход декодера содержит значения, отличные от 0 и 1.')
    m_ex = m_ex.reshape(N, p.L).T.astype(np.uint8)
    return m_ex, time_extraction


def ber(message, m_ex):
    """Коэффициент битовых ошибок, %: доля несовпадающих бит message и m_ex.
    message и m_ex - бинарные матрицы одинакового размера (L x N)."""
    message = np.asarray(message)
    m_ex = np.asarray(m_ex)
    if message.shape != m_ex.shape:
        raise DWMError('DWM:berSize', 'Размеры исходного %s и извлеченного %s ЦВЗ не совпадают.'
                       % (list(message.shape), list(m_ex.shape)))
    return 100 * np.count_nonzero(message.astype(np.int64) != m_ex.astype(np.int64)) / message.size
