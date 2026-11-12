"""Встраивание ЦВЗ (функция 1, ТЗ 4.1.3)."""

import time

import numpy as np
from skimage.filters.rank import entropy

from .blocks import image_to_blocks, blocks_to_image
from .files import check_image, check_message
from .nets import run_net


def embed(cover_image, message, encoder, c, p, rng=None):
    """Встраивание ЦВЗ message в изображение cover_image с помощью кодера encoder.

    cover_image - RGB-изображение 512 x 512 x 3 (uint8);
    message - бинарная матрица 2 x 256 (по одному столбцу на блок 32 x 32);
    c - вспомогательная бинарная матрица 32 x 32 (из файла сетей);
    p - параметры; rng - генератор случайных чисел (для шума).
    ЦВЗ встраивается в канал 1 (R) изображения.
    Возвращает (stego_whole, time_embedding): изображение с ЦВЗ и время встраивания, с
    (после проверки входных данных и построения маски).
    """
    # Проверка входных данных: изображение RGB IMG_SIZE x IMG_SIZE (uint8),
    # ЦВЗ - L строк, по одному столбцу на блок, значения 0 и 1
    check_image(cover_image, p.IMG_SIZE)
    image = cover_image[:, :, 0]         # рабочий канал
    N = image.size // p.SIZE ** 2        # число блоков
    message = np.asarray(message)
    check_message(message, p.L, N, p.SIZE)

    # Маска наложения: сложность (локальная энтропия) рабочего канала и всего изображения
    # в оттенках серого; в сложных областях шаблон накладывается сильнее
    mask = (complexity_mask(image) + complexity_mask(rgb2gray(cover_image))) / 2

    t_start = time.perf_counter()  # замер времени встраивания

    # ЦВЗ: каждый бит блока - плоскость SIZE x SIZE; сложение с c по модулю 2
    message_array = np.mod(message.T.astype(np.float64)[:, :, None, None] + c, 2)

    # Блоки изображения N x 1 x SIZE x SIZE
    I = image_to_blocks(image, p.SIZE).copy()

    # К пустым (нулевым) блокам добавляется шум
    empty = np.all(I == 0, axis=(1, 2, 3))
    if empty.any():
        I[empty] = gaussian_noise(I[empty], 0.01, rng)
    saturated = np.all(I == 255, axis=(1, 2, 3))
    if saturated.any():
        I[saturated] = 255 - 10

    # Кодер: шаблон SI для каждого блока
    I = I.astype(np.float32)
    SI = run_net(encoder, I, message_array.astype(np.float32))

    # Нормировка шаблона по диапазону значений блока
    # (минимум и максимум SI - по каждому столбцу блока, I - по всему блоку)
    SI_min = SI.min(axis=2, keepdims=True)
    SI_max = SI.max(axis=2, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        enc = (I.max(axis=(2, 3), keepdims=True) * (SI - SI_min) / (SI_max - SI_min)
               + I.min(axis=(2, 3), keepdims=True))

    # Наложение шаблона с весом alpha, зависящим от маски
    alpha = 1 / (p.coef_up * (1 - mask) + p.coef_down * mask)
    enc = blocks_to_image(enc, image.shape)
    I = blocks_to_image(I, image.shape)
    stego = to_uint8(alpha * enc + (1 - alpha) * I)

    stego_whole = cover_image.copy()
    stego_whole[:, :, 0] = stego

    time_embedding = time.perf_counter() - t_start
    return stego_whole, time_embedding


# Вспомогательные функции

def complexity_mask(image):
    """Локальная энтропия в окне 15 x 15, нормированная к [0, 1]."""
    ent_max = 8
    ent_min = 0
    ent = entropy_filter(image, 15)
    norm = np.clip((ent - ent_min) / (ent_max - ent_min), 0, 1)
    return mat2gray(norm)


def entropy_filter(image, window):
    """Локальная энтропия (бит) в окне window x window для изображения uint8;
    края дополняются симметрично с повторением крайних пикселей. Гистограмма окна
    обновляется при сдвиге (skimage.filters.rank.entropy); после дополнения
    каждое окно целиком лежит внутри изображения."""
    pad = window // 2
    a = np.pad(image, pad, mode='symmetric')
    H = entropy(a, np.ones((window, window), dtype=np.uint8))
    return H[pad:-pad, pad:-pad]


def mat2gray(x):
    """Линейное приведение значений к [0, 1] по минимуму и максимуму."""
    lo, hi = x.min(), x.max()
    if hi == lo:
        return x.astype(np.float64)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def rgb2gray(rgb):
    """RGB uint8 -> оттенки серого uint8 (взвешенная сумма каналов)."""
    w = np.array([0.298936021293775, 0.587043074451121, 0.114020904255103])
    return to_uint8(rgb.astype(np.float64) @ w)


def gaussian_noise(img, var, rng=None):
    """Гауссовский шум с нулевым средним и дисперсией var (для яркости в [0, 1])
    для изображения uint8; результат ограничивается диапазоном [0, 255]."""
    if rng is None:
        rng = np.random.default_rng()
    x = img.astype(np.float64) / 255 + np.sqrt(var) * rng.standard_normal(img.shape)
    return to_uint8(np.clip(x, 0, 1) * 255)


def to_uint8(x):
    """Округление до ближайшего целого и приведение к uint8 с насыщением (NaN -> 0)."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
    return np.clip(np.floor(x + 0.5), 0, 255).astype(np.uint8)
