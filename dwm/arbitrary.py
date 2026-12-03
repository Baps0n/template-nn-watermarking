
"""Дополнительные функции DWM для изображений произвольного размера."""

import hashlib
import hmac
import time

import numpy as np

from .errors import DWMError
from .blocks import image_to_blocks, blocks_to_image
from .nets import run_net
from .embed import complexity_mask, rgb2gray, gaussian_noise, to_uint8
from .files import check_message


def pad_image(image, size=32):
    """Дополняет изображение снизу и справа повторением крайних пикселей."""
    h, w = image.shape[:2]
    ph, pw = (-h) % size, (-w) % size

    if not ph and not pw:
        return image.copy(), (h, w)

    padded = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return padded, (h, w)


def crop_image(image, original_shape):
    """Возвращает изображению исходные размеры."""
    h, w = original_shape
    return image[:h, :w].copy()


def text_to_payload(text: str, secret_key : str, n_blocks, L=2):
    """Создаёт детерминированный бинарный ЦВЗ из текста и секретного ключа.

    Результат имеет форму (L, n_blocks) и содержит только 0 и 1.

    Для повторного получения того же ЦВЗ нужны те же:
    текст, секретный ключ, количество блоков и L.
    """

    text = text.encode("utf-8")
    secret_key = secret_key.encode("utf-8")
    required_bits = int(L) * int(n_blocks)

    # Включаем размеры в HMAC-вход, чтобы payload был привязан к конкретной конфигурации изображения и DWM.
    prefix = (
        b"DWM-TEXT-V1"
        + int(L).to_bytes(4, "big")
        + int(n_blocks).to_bytes(8, "big")
        + len(text).to_bytes(8, "big")
        + text
    )

    stream = bytearray()
    counter = 0

    while len(stream) * 8 < required_bits:
        stream.extend(hmac.new(
            secret_key,
            prefix + counter.to_bytes(8, "big"),
            hashlib.sha256
        ).digest())
        counter += 1

    bits = np.unpackbits(np.frombuffer(bytes(stream), dtype=np.uint8))[:required_bits]
    return bits.reshape(int(L), int(n_blocks), order="F").astype(np.uint8)


def embed_arbitrary(cover_image, message, encoder, c, p, rng=None):
    """Встраивает готовый бинарный ЦВЗ в RGB-изображение произвольных размеров.

    message должен иметь форму (p.L, N), где N — количество
    блоков изображения после дополнения до кратных p.SIZE размеров.

    Возвращает изображение с ЦВЗ и время встраивания.
    """
    image = np.asarray(cover_image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise DWMError("DWM:image", "Ожидается RGB-изображение.")

    if image.dtype != np.uint8 or not image.size:
        raise DWMError("DWM:image", "Ожидается непустое RGB-изображение uint8.")

    original_shape = image.shape[:2]
    padded, _ = pad_image(image, p.SIZE)
    red = padded[:, :, 0]
    N = red.size // p.SIZE ** 2

    message = np.asarray(message)
    check_message(message, p.L, N, p.SIZE)

    # Маска наложения: сложность (локальная энтропия) рабочего канала и всего изображения
    # в оттенках серого; в сложных областях шаблон накладывается сильнее
    mask = (complexity_mask(red) + complexity_mask(rgb2gray(padded))) / 2

    t_start = time.perf_counter()  # замер времени встраивания

    # ЦВЗ: каждый бит блока - плоскость SIZE x SIZE; сложение с c по модулю 2
    message_array = np.mod(message.T.astype(np.float64)[:, :, None, None] + c, 2)

    # Блоки изображения N x 1 x SIZE x SIZE
    I = image_to_blocks(red, p.SIZE).copy()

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
    with np.errstate(divide="ignore", invalid="ignore"):
        enc = (I.max(axis=(2, 3), keepdims=True) * (SI - SI_min) / (SI_max - SI_min)
               + I.min(axis=(2, 3), keepdims=True))

    # Наложение шаблона с весом alpha, зависящим от маски
    alpha = 1 / (p.coef_up * (1 - mask) + p.coef_down * mask)
    enc = blocks_to_image(enc, red.shape)
    I = blocks_to_image(I, red.shape)
    stego = to_uint8(alpha * enc + (1 - alpha) * I)

    result = padded.copy()
    result[:, :, 0] = stego
    result = crop_image(result, original_shape)

    return result, time.perf_counter() - t_start


def extract_arbitrary(Is, decoder, p):
    """Извлекает ЦВЗ из RGB-изображения произвольных размеров.

    Возвращает бинарную матрицу L x N и время извлечения.
    """
    image = np.asarray(Is)
    padded, _ = pad_image(image, p.SIZE)
    t_start = time.perf_counter()
    blocks = image_to_blocks(padded[:, :, 0], p.SIZE).astype(np.float32)
    N = blocks.shape[0]

    m_ex = np.round(run_net(decoder, blocks))

    if m_ex.shape[0] != N or m_ex.size != p.L * N:
        raise DWMError(
            "DWM:decoderOutput",
            "Выход декодера не соответствует %d блокам по %d бит." % (N, p.L)
        )
    if not np.isin(m_ex, [0, 1]).all():
        raise DWMError("DWM:decoderBinary", "Выход декодера содержит значения, отличные от 0 и 1.")

    message = m_ex.reshape(N, p.L).T.astype(np.uint8)
    return message, time.perf_counter() - t_start
