"""Встраивание и извлечение ЦВЗ на основе нейронных сетей.

Формат данных описан в dwm/files.py. ЦВЗ встраивается в канал 1 (R) изображения.
c - вспомогательная бинарная матрица 32 x 32 из файла сетей; складывается по модулю 2
с каждым блоком ЦВЗ перед подачей в кодер. При извлечении c не используется.
m_ex - извлеченный ЦВЗ в том же формате, что message; сохраняется в файл extracted_file
вместе с последовательностью bits_ex.
"""

import os

import dwm
from dwm.files import IMAGE_EXTS, check_message, check_output_path

# Входные данные
embedding = False   # производить ли встраивание?

# Для встраивания необходимо задать следующие параметры:
message_file = 'message_.mat'                   # файл ЦВЗ: переменная message (2x256)
message_correct_file = 'message_correct.mat'    # файл эталонного ЦВЗ: переменная message (2x256); если embedding = False, используется для сравнения с извлеченным ЦВЗ. Если нет, используется message_file
cover_file = 'sample.jpg'                       # изображение-контейнер, RGB 512x512, 8 бит на канал
watermarked_container = 'watermarked_container.jpg'  # путь для изображения с ЦВЗ (.png или .jpg)

extraction = True  # производить ли извлечение?

# Для извлечения без встраивания необходимо задать путь watermarked_container (выше)
extracted_file = 'extracted_message.mat'        # путь для сохранения извлеченного ЦВЗ

# После извлечения рассчитываются метрики: BER - если доступен message_file,
# PSNR и SSIM - если доступен cover_file (иначе соответствующие метрики пропускаются)


def main():
    p = dwm.Params()

    # Загрузка и проверка входных данных
    encoder, decoder, c, device = dwm.load_nets(p)

    # Пути для записи результатов проверяются до начала работы
    if embedding:
        check_output_path(watermarked_container, IMAGE_EXTS, 'изображения с ЦВЗ')
    if extraction:
        check_output_path(extracted_file, ('.mat',), 'извлеченного ЦВЗ')

    # ЦВЗ и контейнер обязательны для встраивания; для извлечения - только для метрик
    message = None
    cover_image = None
    if embedding or os.path.isfile(message_file):
        message = dwm.load_message(message_file)
        check_message(message, p.L, (p.IMG_SIZE // p.SIZE) ** 2, p.SIZE)
    if not embedding and extraction and os.path.isfile(message_correct_file):
        message = dwm.load_message(message_correct_file)
        check_message(message, p.L, (p.IMG_SIZE // p.SIZE) ** 2, p.SIZE)
    if embedding or os.path.isfile(cover_file):
        cover_image = dwm.read_image(cover_file, 'изображение-контейнер', p.IMG_SIZE)

    if embedding:  # Встраивание ЦВЗ
        stego_whole, time_embedding = dwm.embed(cover_image, message, encoder, c, p)
        print('time_embedding = %.4f с' % time_embedding)
        dwm.write_image(stego_whole, watermarked_container)

    if extraction:  # Извлечение информации (не использует данные встраивания)
        Is = dwm.read_image(watermarked_container, 'изображение с ЦВЗ', p.IMG_SIZE)
        m_ex, time_extraction = dwm.extract(Is, decoder, p)
        print('time_extraction = %.4f с' % time_extraction)

        dwm.save_extracted(extracted_file, m_ex)
        print('Извлеченный ЦВЗ сохранен: %s' % extracted_file)

        # Метрики: BER - если доступен исходный ЦВЗ, PSNR и SSIM - если доступен контейнер
        if message is not None:
            BER = dwm.ber(message, m_ex)
            print('BER = %.4f %%' % BER)
            print('detected = %d' % (BER < p.BER_threshold))  # ЦВЗ обнаружен?
        else:
            print('Файл ЦВЗ %s не найден, BER не рассчитан.' % message_file)
        if cover_image is not None:
            SSIM = dwm.ssim(cover_image, Is)
            PSNR = dwm.psnr(cover_image, Is)
            print('SSIM = %.4f' % SSIM)
            print('PSNR = %.4f дБ' % PSNR)
            print('PSNR > %g дБ: %d, SSIM > %g: %d' % (p.PSNR_min, PSNR > p.PSNR_min,
                                                       p.SSIM_min, SSIM > p.SSIM_min))
        else:
            print('Контейнер %s не найден, PSNR и SSIM не рассчитаны.' % cover_file)


if __name__ == '__main__':
    try:
        main()
    except dwm.DWMError as e:
        print('Ошибка %s' % e)
        raise SystemExit(1)
