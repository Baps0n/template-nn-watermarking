"""Метрики видимости ЦВЗ (ТЗ 3.1): PSNR и SSIM."""

from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(a, b):
    """PSNR, дБ, для изображений uint8."""
    return peak_signal_noise_ratio(a, b, data_range=255)


def ssim(a, b):
    """SSIM для RGB-изображений uint8 (среднее по каналам, окно Гаусса с СКО 1,5)."""
    return structural_similarity(a, b, channel_axis=2, data_range=255,
                                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
