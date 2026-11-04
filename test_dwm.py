"""Испытания программы встраивания ЦВЗ по ТЗ (3.1, 4.1.2, 4.1.3, 4.1.5) на 100 изображениях.
Вероятности пропуска и ложного срабатывания (ТЗ 4.1.4) - в test_dwm_rates.py.

Данные:
  cover_samples/NNNNNN.jpg       - исходные изображения без ЦВЗ (RGB 512 x 512)
  watermarks/NNNNNN.txt          - ЦВЗ: 512 строк со значениями 0/1
  attacked_screencam/NNNNNN.jpg  - снимки изображений с ЦВЗ с экрана камерой
Файлы сопоставляются по имени.
Проверки:
  1. Контрольная проверка расчета BER на парах матриц с известным числом различий.
  2. Для каждого из первых 100 изображений cover_samples: встраивание его ЦВЗ (в памяти),
     PSNR и SSIM, время встраивания и извлечения.
  3. Сохранение изображения с ЦВЗ в PNG и JPEG (ТЗ 4.1.3) и извлечение из файла;
     атаки JPEG QF 50 и 80, гауссовский шум, размытие по Гауссу 3 x 3 (ТЗ 3.1);
     извлечение из снимков attacked_screencam (атака съемкой с экрана, ТЗ 3.1).
  4. Сравнение результатов с требованиями ТЗ.
"""

import os

import numpy as np

import dwm
from dwm_test_utils import read_image, read_watermark, attack, report, write_csv, list_images

# Входные данные
data_folder = 'data'  # папка с наборами данных
cover_folder = os.path.join(data_folder, 'cover_samples')             # исходные изображения без ЦВЗ
screencam_folder = os.path.join(data_folder, 'attacked_screencam')    # после съемки с экрана камерой
watermark_folder = os.path.join(data_folder, 'watermarks')            # ЦВЗ в текстовых файлах
results_file = 'test_results.csv'   # путь для сохранения результатов по изображениям
n_test = 100                        # число изображений (ТЗ 4.1.2: не менее 100)
time_max = 1                        # время встраивания и извлечения, с (ТЗ 4.1.5)

# Воздействия: сохранение в файл (ТЗ 4.1.3) и атаки (ТЗ 3.1)
attacks = ['png', 'jpeg100', 'jpeg50', 'jpeg80', 'noise', 'blur']


def main():
    p = dwm.Params()

    # 1. Контрольная проверка расчета BER
    # Пары матриц 2 x 256 с известным числом различий k; ожидаемый BER = 100*k/512 %
    print('1. Контрольная проверка расчета BER')
    m_ref = np.tile(np.array([[0, 1], [1, 0]]), (1, 128))
    for k in [0, 128, 153, 154, 512]:
        m_test = m_ref.copy().reshape(-1, order='F')
        m_test[:k] = 1 - m_test[:k]  # инвертируются первые k бит
        m_test = m_test.reshape(m_ref.shape, order='F')
        BER = dwm.ber(m_ref, m_test)
        expected = 100 * k / 512
        print('Различий: %3d  BER = %8.4f %%  ожидается %8.4f %%  обнаружена ли метка при '
              'таком BER? %d' % (k, BER, expected, BER < p.BER_threshold))
        if abs(BER - expected) > 1e-9:
            raise dwm.DWMError('DWM:testBER', 'Ошибка расчета BER: %d различий, получено %.4f %%, '
                               'ожидается %.4f %%.' % (k, BER, expected))

    # 2-3. Испытания на наборе изображений
    encoder, decoder, c, device = dwm.load_nets(p)

    files = list_images(cover_folder)
    if len(files) < n_test:
        raise dwm.DWMError('DWM:testData', 'В папке %s %d изображений, нужно не менее %d.'
                           % (cover_folder, len(files), n_test))
    n = n_test
    na = len(attacks)
    rng = np.random.default_rng(0)  # воспроизводимость шума

    name = files[:n]
    PSNR = np.zeros(n)
    SSIM = np.zeros(n)
    time_embedding = np.zeros(n)
    time_extraction = np.zeros(n)
    BER_wm = np.zeros((n, na))       # BER после сохранения в файл и каждой атаки
    BER_screencam = np.zeros(n)      # BER после съемки с экрана (attacked_screencam)

    print('\n2-3. Испытания на наборе изображений: %d' % n)
    for k in range(n):
        base = os.path.splitext(name[k])[0]
        cover = read_image(os.path.join(cover_folder, name[k]), p.IMG_SIZE)
        message = read_watermark(os.path.join(watermark_folder, base + '.txt'))

        # 2. Встраивание (время замеряется внутри функции)
        stego, time_embedding[k] = dwm.embed(cover, message, encoder, c, p, rng)
        PSNR[k] = dwm.psnr(stego, cover)
        SSIM[k] = dwm.ssim(stego, cover)

        # 3. Сохранение в файл, атаки и извлечение; время извлечения - для файла PNG
        for a in range(na):
            m_ex, t = dwm.extract(attack(stego, attacks[a], rng), decoder, p)
            BER_wm[k, a] = dwm.ber(message, m_ex)
            if attacks[a] == 'png':
                time_extraction[k] = t

        # 3. Извлечение после съемки с экрана
        screencam = read_image(os.path.join(screencam_folder, name[k]), p.IMG_SIZE)
        BER_screencam[k] = dwm.ber(message, dwm.extract(screencam, decoder, p)[0])

        if (k + 1) % 10 == 0:
            print('%d/%d' % (k + 1, n))

    # Результаты по изображениям
    columns = {'name': name, 'PSNR': PSNR, 'SSIM': SSIM, 'time_embedding': time_embedding,
               'time_extraction': time_extraction, 'BER_screencam': BER_screencam}
    for a in range(na):
        columns['BER_' + attacks[a]] = BER_wm[:, a]
    write_csv(results_file, columns)

    # 4. Сводные показатели и соответствие ТЗ
    detected = 100 * np.mean(BER_wm < p.BER_threshold, axis=0)  # доля обнаруженных меток, %
    detected_screencam = 100 * np.mean(BER_screencam < p.BER_threshold)

    print('\nBER и доля обнаруженных меток (BER < 30 %):')
    print('%-10s %12s %14s' % ('Воздейст.', 'BER ср., %', 'Обнаружено, %'))
    for a in range(na):
        print('%-10s %12.2f %14.1f' % (attacks[a], BER_wm[:, a].mean(), detected[a]))
    print('%-10s %12.2f %14.1f' % ('экран', BER_screencam.mean(), detected_screencam))

    i_png = attacks.index('png')
    i_jpg = attacks.index('jpeg100')

    print('\nСоответствие требованиям ТЗ:')
    report('4.1.2 Объем набора не менее 100 изображений', n >= 100, '%d' % n)
    report('3.1 PSNR > 30 дБ (среднее)', PSNR.mean() > p.PSNR_min,
           'среднее %.2f дБ, мин. %.2f дБ, доля > 30 дБ: %.1f %%'
           % (PSNR.mean(), PSNR.min(), 100 * np.mean(PSNR > p.PSNR_min)))
    report('3.1 SSIM > 0,9 (среднее)', SSIM.mean() > p.SSIM_min,
           'среднее %.4f, мин. %.4f, доля > 0,9: %.1f %%'
           % (SSIM.mean(), SSIM.min(), 100 * np.mean(SSIM > p.SSIM_min)))
    report('4.1.5 Время встраивания не более 1 с', time_embedding.max() <= time_max,
           'среднее %.3f с, макс. %.3f с' % (time_embedding.mean(), time_embedding.max()))
    report('4.1.5 Время извлечения не более 1 с', time_extraction.max() <= time_max,
           'среднее %.3f с, макс. %.3f с' % (time_extraction.mean(), time_extraction.max()))
    report('4.1.3 Извлечение из сохраненного файла PNG (BER < 30 %)', detected[i_png] == 100,
           'обнаружено %.1f %%, BER ср. %.2f %%' % (detected[i_png], BER_wm[:, i_png].mean()))
    report('4.1.3 Извлечение из сохраненного файла JPEG (BER < 30 %)', detected[i_jpg] == 100,
           'обнаружено %.1f %%, BER ср. %.2f %%' % (detected[i_jpg], BER_wm[:, i_jpg].mean()))

    print('\nРезультаты по изображениям сохранены: %s' % results_file)


if __name__ == '__main__':
    main()
