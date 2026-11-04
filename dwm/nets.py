"""Кодер и декодер ЦВЗ (PyTorch).

Слои, веса и связи сетей хранятся в файле dwm_networks.mat; веса сверток в файле
записаны в порядке H x W x C x F. Сети используются только в режиме вывода
(нормализация по статистикам, сохраненным при обучении).

Формат данных сетей: блоки N x C x 32 x 32 (torch.float32);
строки блока - 3-я размерность, столбцы - 4-я.
"""

import os

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F

from .errors import DWMError


def _pad_symmetric(x, p):
    """Симметричное дополнение на p пикселей с повторением крайних пикселей."""
    h, w = x.shape[-2], x.shape[-1]
    ih = torch.tensor(list(range(p - 1, -1, -1)) + list(range(h)) +
                      list(range(h - 1, h - p - 1, -1)), device=x.device)
    iw = torch.tensor(list(range(p - 1, -1, -1)) + list(range(w)) +
                      list(range(w - 1, w - p - 1, -1)), device=x.device)
    return x.index_select(-2, ih).index_select(-1, iw)


class Conv(nn.Module):
    """Свертка с дополнением (0 или симметричным), батч-нормализацией и активацией."""

    def __init__(self, conv, bn, act, pad, symmetric):
        super().__init__()
        self.conv, self.bn, self.act = conv, bn, act
        self.pad, self.symmetric = pad, symmetric

    def forward(self, x):
        if self.pad and self.symmetric:
            x = _pad_symmetric(x, self.pad)
        elif self.pad:
            x = F.pad(x, (self.pad,) * 4)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x


def _conv(layer):
    """Слой свертки из файла -> nn.Conv2d (веса H x W x C x F -> F x C x H x W)."""
    w = np.asarray(layer.Weights, dtype=np.float64)
    fh, fw = [int(v) for v in np.atleast_1d(layer.FilterSize)]
    w = w.reshape(fh, fw, int(layer.NumChannels), int(layer.NumFilters), order='F')
    conv = nn.Conv2d(int(layer.NumChannels), int(layer.NumFilters), (fh, fw))
    conv.weight.data = torch.tensor(w.transpose(3, 2, 0, 1), dtype=torch.float32)
    conv.bias.data = torch.tensor(np.atleast_1d(layer.Bias), dtype=torch.float32)
    pad = int(np.atleast_1d(layer.PaddingSize)[0])
    symmetric = isinstance(layer.PaddingValue, str) and 'symmetric' in layer.PaddingValue
    return conv, pad, symmetric


def _bn(layer):
    """Слой батч-нормализации из файла -> nn.BatchNorm2d (режим вывода)."""
    n = int(layer.NumChannels)
    bn = nn.BatchNorm2d(n, eps=float(layer.Epsilon))
    bn.weight.data = torch.tensor(np.atleast_1d(layer.Scale), dtype=torch.float32)
    bn.bias.data = torch.tensor(np.atleast_1d(layer.Offset), dtype=torch.float32)
    bn.running_mean = torch.tensor(np.atleast_1d(layer.TrainedMean), dtype=torch.float32)
    bn.running_var = torch.tensor(np.atleast_1d(layer.TrainedVariance), dtype=torch.float32)
    return bn


class ClippedReLU(nn.Module):
    """ReLU с ограничением сверху (Clipped ReLU)."""

    def __init__(self, ceiling):
        super().__init__()
        self.ceiling = ceiling

    def forward(self, x):
        return torch.clamp(x, 0, self.ceiling)


class Encoder(nn.Module):
    """Кодер: блок изображения (N x 1 x 32 x 32, яркость 0..255) и ЦВЗ
    (N x 2 x 32 x 32) -> шаблон (N x 1 x 32 x 32, значения 0..1)."""

    def __init__(self, layers):
        super().__init__()
        L = {ly.Name: ly for ly in layers}
        self.in_min = float(L['in_E'].Min)
        self.in_max = float(L['in_E'].Max)

        def block(conv_name, bn_name):
            conv, pad, sym = _conv(L[conv_name])
            return Conv(conv, _bn(L[bn_name]), ClippedReLU(1.0), pad, sym)

        # Ветвь изображения
        self.e1 = block('conv_1', 'batch_1')
        self.e2 = block('conv_E1', 'batch_E1')
        self.e3 = block('conv_E2', 'batch_E2')
        # Ветвь ЦВЗ
        self.m1 = block('conv_m1', 'batch_m1')
        self.m2 = block('conv_m3', 'batch_m3')
        self.m3 = block('conv_m2', 'batch_m2')
        # Объединение
        self.f1 = block('Norma', 'batch_f1')
        self.f2 = block('conv_f3', 'batch_f3')
        self.f3 = block('conv_f2', 'batch_f2')
        # Транспонированная свертка 1 x 1 эквивалентна свертке 1 x 1
        t = L['conv_6']
        self.out = nn.Conv2d(int(t.NumChannels), 1, 1)
        self.out.weight.data = torch.tensor(
            np.asarray(t.Weights, dtype=np.float64).reshape(1, -1, 1, 1), dtype=torch.float32)
        self.out.bias.data = torch.tensor(np.atleast_1d(t.Bias), dtype=torch.float32)
        # Взвешенные сложения (weightedAdditionLayer): in1 * w1 + in2 * w2
        self.w_conc = [float(v) for v in L['conc'].Weights]
        self.w_add16 = [float(v) for v in L['add16'].Weights]
        self.w_add8 = [float(v) for v in L['add8'].Weights]
        self.w_add = [float(v) for v in L['add'].Weights]

    def forward(self, x, m):
        x = (x - self.in_min) / (self.in_max - self.in_min)  # приведение яркости к [0, 1]
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        m3 = self.m3(self.m2(self.m1(m)))
        y = self.w_conc[0] * e3 + self.w_conc[1] * m3
        y = self.w_add16[0] * self.f1(y) + self.w_add16[1] * e2
        y = self.w_add8[0] * self.f2(y) + self.w_add8[1] * e1
        y = self.out(self.f3(y))
        y = self.w_add[0] * y + self.w_add[1] * x
        return torch.sigmoid(y)


class Decoder(nn.Module):
    """Декодер: блок изображения (N x 1 x 32 x 32, яркость 0..255) ->
    вероятности битов (N x 2)."""

    def __init__(self, layers):
        super().__init__()
        L = {ly.Name: ly for ly in layers}
        convs = []
        for i in range(1, 7):
            conv, pad, sym = _conv(L['conv_%d' % i])
            act = nn.ReLU() if i < 6 else None  # после batch_6 активации нет
            convs.append(Conv(conv, _bn(L['batch_%d' % i]), act, pad, sym))
        conv, pad, sym = _conv(L['conv_L'])
        convs.append(Conv(conv, _bn(L['batch_L']), None, pad, sym))
        self.convs = nn.Sequential(*convs)
        fc = L['fc']
        self.fc = nn.Linear(int(fc.InputSize), int(fc.OutputSize))
        self.fc.weight.data = torch.tensor(np.asarray(fc.Weights), dtype=torch.float32)
        self.fc.bias.data = torch.tensor(np.atleast_1d(fc.Bias), dtype=torch.float32)

    def forward(self, x):
        y = F.max_pool2d(self.convs(x), 2, 2)
        # Порядок входов полносвязного слоя: строка, затем столбец, затем канал
        y = y.permute(0, 1, 3, 2).reshape(y.shape[0], -1)
        return torch.sigmoid(self.fc(y))


def load_nets(p, use_gpu=False):
    """Загрузка сетей и матрицы c из файла p.net_path.

    Проверяет содержимое файла (кодер, декодер, бинарная матрица c 32 x 32).
    При use_gpu=True и наличии CUDA сети выполняются на GPU.
    Выполняет первые (прогревочные) вызовы каждой сети - он не входит в замеры времени.
    Возвращает (encoder, decoder, c, device).
    """
    if not os.path.isfile(p.net_path):
        raise DWMError('DWM:fileNotFound', 'Не найден файл сетей: %s. Проверьте путь и '
                       'повторите запуск.' % p.net_path)
    try:
        S = sio.loadmat(p.net_path, squeeze_me=True, struct_as_record=False)
    except Exception:
        raise DWMError('DWM:netFile', 'Файл %s не удалось прочитать как .mat-файл.'
                       % p.net_path) from None
    if not all(k in S for k in ('dlnetEncoder', 'dlnetDecoder', 'c')):
        raise DWMError('DWM:netFile', 'Файл %s должен содержать переменные dlnetEncoder, '
                       'dlnetDecoder и c.' % p.net_path)
    c = np.asarray(S['c'], dtype=np.float64)
    if c.shape != (p.SIZE, p.SIZE) or not np.isin(c, [0, 1]).all():
        raise DWMError('DWM:netFile', 'Матрица c в файле %s должна быть бинарной матрицей '
                       '%dx%d.' % (p.net_path, p.SIZE, p.SIZE))

    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
    try:
        encoder = Encoder(S['dlnetEncoder'].layers).to(device).eval()
        decoder = Decoder(S['dlnetDecoder'].layers).to(device).eval()
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        raise DWMError('DWM:netFile', 'Файл %s не содержит кодер и декодер в ожидаемом формате '
                       '(слои и веса).' % p.net_path) from None

    # Первые вызовы сетей - так же, как при работе (пакетами)
    N = (p.IMG_SIZE // p.SIZE) ** 2
    blocks = np.zeros((N, 1, p.SIZE, p.SIZE), dtype=np.float32)
    for _ in range(2):
        run_net(encoder, blocks, np.zeros((N, p.L, p.SIZE, p.SIZE), dtype=np.float32), device=device)
        run_net(decoder, blocks, device=device)
    return encoder, decoder, c, device


def run_net(net, *inputs, device=None, batch_size=64):
    """Проход сети по блокам (numpy N x C x 32 x 32) пакетами по batch_size;
    на GPU - одним пакетом. Возвращает numpy-массив."""
    if device is None:
        device = next(net.parameters()).device
    n = inputs[0].shape[0]
    if device.type == 'cuda':
        batch_size = n
    parts = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = [torch.as_tensor(np.ascontiguousarray(x[i:i + batch_size]),
                                     dtype=torch.float32, device=device) for x in inputs]
            parts.append(net(*batch).cpu().numpy())
    return np.concatenate(parts, axis=0)
