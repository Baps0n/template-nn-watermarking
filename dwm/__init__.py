"""Библиотека встраивания и извлечения цифровых водяных знаков (ЦВЗ) в изображения
на основе нейронных сетей.

Основные функции:
  load_nets  - загрузка и подготовка кодера и декодера;
  embed      - встраивание ЦВЗ (ТЗ 4.1.3, функция 1);
  extract    - извлечение ЦВЗ (ТЗ 4.1.3, функция 2);
  ber        - коэффициент битовых ошибок, %;
  psnr, ssim - метрики видимости ЦВЗ.
"""

from .errors import DWMError
from .params import Params
from .nets import load_nets
from .embed import embed
from .extract import extract, ber
from .metrics import psnr, ssim
from .files import (read_image, write_image, load_message, save_extracted,
                    bits_to_message, message_to_bits)
from .arbitrary import (pad_image,crop_image,text_to_payload,
                        embed_arbitrary,extract_arbitrary)

__version__ = '1.1'
