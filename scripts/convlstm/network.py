"""Small spatial recurrent displacement model, units cm/s on the NSIDC grid."""

import numpy as np
import torch
from torch import nn

SCALE = 10.0


def frame_features(ns, dates, sar=None):
    dates = np.asarray(dates, dtype="datetime64[D]")
    y = dates.astype("datetime64[Y]")
    dt = (dates - y.astype("datetime64[D]")).astype(float)
    days = ((y + 1).astype("datetime64[D]") - y.astype("datetime64[D]")).astype(float)
    angle = 2 * np.pi * dt / days
    t, _, h, w = ns.shape
    arr = np.zeros((t, 16, h, w), "f4")
    arr[:, :6] = ns
    arr[:, [0, 1, 3, 4]] /= SCALE
    arr[:, 6] = np.sin(angle)[:, None, None]
    arr[:, 7] = np.cos(angle)[:, None, None]
    arr[:, 8] = np.linspace(-1, 1, h)[None, :, None]
    arr[:, 9] = np.linspace(-1, 1, w)[None, None, :]
    if sar is not None:
        arr[:, 10:] = sar
        arr[:, [10, 11, 13, 14]] /= SCALE
    return arr


class IceConvLSTM(nn.Module):
    """Convolutional LSTM with a spatial readout and a local shortcut."""

    def __init__(self, width=16, kernel=3):
        super().__init__()
        self.width = width
        self.gates = nn.Conv2d(16 + width, 4 * width, kernel, padding=kernel // 2)
        self.context = nn.Sequential(
            nn.Conv2d(width + 16, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )
        self.shortcut = nn.Conv2d(16, 2, 1, bias=False)
        with torch.no_grad():
            self.gates.bias[width : 2 * width].fill_(0.7)
            self.shortcut.weight.zero_()
            for k in range(2):
                self.shortcut.weight[k, k] = 0.28

    def forward(self, x):
        h = x.new_zeros((x.size(0), self.width, x.size(-2), x.size(-1)))
        c = h
        for frame in x.unbind(1):
            i, f, g, o = self.gates(torch.cat((frame, h), 1)).chunk(4, 1)
            c = f.sigmoid() * c + i.sigmoid() * g.tanh()
            h = o.sigmoid() * c.tanh()
        return self.shortcut(frame) + self.context(torch.cat((frame, h), 1))


def load_net(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = IceConvLSTM(**ck["config"])
    net.load_state_dict(ck["weights"])
    return net.to(device).eval(), ck["history"]
