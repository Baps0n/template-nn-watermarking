import sys
from pathlib import Path
import numpy as np
from PIL import Image

import dwm

BASE = Path(__file__).resolve().parent
NETWORK_FILE = (BASE / "../dwm_networks.mat").resolve()
WATERMARK_TEXT = "PC-USER-0001"
WATERMARK_KEY = "SOME-SECRET-KEY"
IMAGE_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def verify(image_path):
    params = dwm.Params()
    params.net_path = str(NETWORK_FILE)
    _, decoder, _, _ = dwm.load_nets(params)
    image = np.asarray(Image.open(image_path).convert("RGB"),dtype=np.uint8)

    extracted, elapsed = dwm.extract_arbitrary(image, decoder, params)
    expected = dwm.text_to_payload(WATERMARK_TEXT,WATERMARK_KEY,extracted.shape[1],params.L)
    error_rate = dwm.ber(expected, extracted)

    print(f"Изображение: {image_path}")
    print(f"Размер: {image.shape[1]} x {image.shape[0]}")
    print(f"Извлечено бит: {extracted.size}")
    print(f"Извлечение ЦВЗ заняло: {elapsed:.3f}s")
    print(f"BER: {float(error_rate):.2f}%")
    print(f"Заданный порог BER: {params.BER_threshold}%")

if __name__ == "__main__":
    verify(IMAGE_PATH)
