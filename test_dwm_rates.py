"""Испытания по ТЗ 4.1.4: вероятность пропуска метки (FNR) и ложного срабатывания (FPR).

Данные:
  cover_samples/NNNNNN.jpg       - исходные изображения без ЦВЗ
  watermarks/NNNNNN.txt          - ЦВЗ (512 значений 0/1)
FNR: встраивание ЦВЗ, атаки JPEG QF 80 и
  размытие по Гауссу 3 x 3, извлечение; пропуск - BER >= 30 %.
FPR: извлечение из исходных изображений без ЦВЗ и сравнение с ЦВЗ того же номера;
  ложное срабатывание - BER < 30 %.
Требование считается выполненным, если верхняя граница вероятности с доверием 95 %
не превышает нормы ТЗ. Число изображений для FPR рассчитывается так, чтобы при
отсутствии ошибок подтвердить FPR <= 0,1 %; для FNR используется отдельный объем n_FNR.
При наличии GPU NVIDIA (CUDA) кодер и декодер выполняются на GPU.
"""

import math
import os

import numpy as np
from scipy.special import betaincinv

import dwm
from dwm_test_utils import read_image, read_watermark, attack, report, write_csv, list_images

# Входные данные
data_folder = 'data'  # папка с наборами данных
cover_folder = os.path.join(data_folder, 'cover_samples')    # исходные изображения без ЦВЗ
watermark_folder = os.path.join(data_folder, 'watermarks')   # ЦВЗ в текстовых файлах
results_FNR_file = 'test_FNR_results.csv'   # результаты по изображениям для FNR
results_FPR_file = 'test_FPR_results.csv'   # результаты по изображениям для FPR
n_FNR = 500                                 # число изображений с ЦВЗ для FNR

# Требования ТЗ 4.1.4:
FNR_max = 7          # вероятность пропуска при JPEG QF 80 и размытии 3 x 3, %
FPR_max = 0.1        # вероятность ложного срабатывания, %
confidence = 0.95    # доверительная вероятность
attacks = ['jpeg80', 'blur']  # атаки


def upper_bound(k, n, confidence):
    """Верхняя граница Клоппера - Пирсона: P(X <= k | n, p_up) = 1 - confidence,
    что равносильно betainc(k + 1, n - k, p_up) = confidence."""
    if k >= n:
        return 1.0
    return float(betaincinv(k + 1, n - k, confidence))


def check_rate(requirement, k, n, rate_max, confidence):
    """Наблюдаемая частота k/n и ее верхняя граница с заданным доверием."""
    upper = 100 * upper_bound(k, n, confidence)
    report(requirement, upper <= rate_max,
           '%d из %d (%.2f %%), верхняя граница %.3f %%' % (k, n, 100 * k / n, upper))


def main():
    p = dwm.Params()

    # Число изображений
    # Без ошибок норма p подтверждается при n >= ln(1 - confidence) / ln(1 - p):
    # для FPR <= 0,1 % это 2995 изображений
    n_FPR_required = math.ceil(math.log(1 - confidence) / math.log(1 - FPR_max / 100))

    files = list_images(cover_folder)
    n_FPR = min(len(files), n_FPR_required)
    n_fnr = min(len(files), n_FNR)
    print('Доступно изображений: %d; для FNR: %d; для FPR: %d (требуется %d)'
          % (len(files), n_fnr, n_FPR, n_FPR_required))
    if n_FPR < n_FPR_required:
        print('Внимание: изображений меньше, чем нужно для подтверждения FPR <= %g %% '
              'с доверием %g %%.' % (FPR_max, 100 * confidence))

    # Подготовка сетей (при наличии GPU - на GPU)
    encoder, decoder, c, device = dwm.load_nets(p, use_gpu=True)
    if device.type == 'cuda':
        print('Сети выполняются на GPU.')

    rng = np.random.default_rng(0)

    # FNR: встраивание ЦВЗ, атаки, извлечение
    na = len(attacks)
    BER_attack = np.zeros((n_fnr, na))
    print('\nFNR: %d изображений' % n_fnr)
    for k in range(n_fnr):
        base = os.path.splitext(files[k])[0]
        cover = read_image(os.path.join(cover_folder, files[k]), p.IMG_SIZE)
        message = read_watermark(os.path.join(watermark_folder, base + '.txt'))
        watermarked = dwm.embed(cover, message, encoder, c, p, rng)[0]
        for a in range(na):
            attacked = attack(watermarked, attacks[a], rng)
            BER_attack[k, a] = dwm.ber(message, dwm.extract(attacked, decoder, p)[0])
        if (k + 1) % 100 == 0 or k + 1 == n_fnr:
            print('%d/%d' % (k + 1, n_fnr))
    columns = {'name': files[:n_fnr]}
    for a in range(na):
        columns['BER_' + attacks[a]] = BER_attack[:, a]
    write_csv(results_FNR_file, columns)

    # FPR: исходные изображения без ЦВЗ
    BER_clean = np.zeros(n_FPR)
    print('\nFPR: %d изображений' % n_FPR)
    for k in range(n_FPR):
        base = os.path.splitext(files[k])[0]
        cover = read_image(os.path.join(cover_folder, files[k]), p.IMG_SIZE)
        message = read_watermark(os.path.join(watermark_folder, base + '.txt'))
        BER_clean[k] = dwm.ber(message, dwm.extract(cover, decoder, p)[0])
        if (k + 1) % 250 == 0 or k + 1 == n_FPR:
            print('%d/%d' % (k + 1, n_FPR))
    write_csv(results_FPR_file, {'name': files[:n_FPR], 'BER_clean': BER_clean})

    # Соответствие ТЗ
    print('\nСоответствие требованиям ТЗ 4.1.4 (доверие %g %%):' % (100 * confidence))
    for a in range(na):
        k_miss = int(np.sum(BER_attack[:, a] >= p.BER_threshold))
        check_rate('FNR при %s не более %g %%' % (attacks[a], FNR_max), k_miss, n_fnr,
                   FNR_max, confidence)
    k_false = int(np.sum(BER_clean < p.BER_threshold))
    check_rate('FPR не более %g %%' % FPR_max, k_false, n_FPR, FPR_max, confidence)

    print('\nРезультаты по изображениям сохранены: %s, %s' % (results_FNR_file, results_FPR_file))


if __name__ == '__main__':
    main()
