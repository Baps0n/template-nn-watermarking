"""Разбиение изображения на блоки и обратная сборка.

Блоки нумеруются по столбцам изображения: сверху вниз, затем слева направо.
"""


def image_to_blocks(image, SIZE):
    """Изображение (один канал, H x W) -> блоки N x 1 x SIZE x SIZE."""
    nr = image.shape[0] // SIZE  # число блоков по вертикали
    nc = image.shape[1] // SIZE  # число блоков по горизонтали
    blocks = image.reshape(nr, SIZE, nc, SIZE).transpose(2, 0, 1, 3)
    return blocks.reshape(nc * nr, 1, SIZE, SIZE)


def blocks_to_image(blocks, img_size):
    """Блоки N x 1 x SIZE x SIZE -> изображение img_size (обратно image_to_blocks)."""
    SIZE = blocks.shape[-1]
    nr = img_size[0] // SIZE
    nc = img_size[1] // SIZE
    img = blocks.reshape(nc, nr, SIZE, SIZE).transpose(1, 2, 0, 3)
    return img.reshape(img_size)
