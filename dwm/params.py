"""Параметры программы, общие для main.py, test_dwm.py и test_dwm_rates.py."""

from dataclasses import dataclass


@dataclass
class Params:
    # Зависящие от сети:
    L: int = 2                              # число битов, встраиваемых в один блок
    SIZE: int = 32                          # размер блока (одна сторона квадрата)
    net_path: str = 'dwm_networks.mat'      # файл сетей (кодер, декодер, матрица c)

    # Встраивание:
    coef_up: float = 35                     # максимальный коэффициент наложения шаблона
    coef_down: float = 7                    # минимальный коэффициент наложения шаблона

    # Изображения и ЦВЗ (ТЗ 4.1.2, 4.1.3):
    IMG_SIZE: int = 512                     # размер изображений, пикселей

    # Пороговые значения (ТЗ 3.1, 4.1.4):
    BER_threshold: float = 30               # метка обнаружена, если BER < 30 %
    PSNR_min: float = 30                    # ожидаемое значение PSNR, дБ
    SSIM_min: float = 0.9                   # ожидаемое значение SSIM
