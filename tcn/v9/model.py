"""V9 网络：纯波动率/活跃度预测器（MT5 ONNX 友好：Conv/BN/GELU/Linear/LayerNorm）。

  输入 [B, 128, 66] → 因果 TCN（5 层，dilation 1~16，感受野 125）→ 末端状态 ⊕ 注意力汇聚 → 96 维
  输出：
    1) active_logit [B]：未来 HORIZON 根内单边最大波幅 >= ACTIVE_ATR * ATR(60) 的 logit；
    2) vol_pred     [B]：未来 HORIZON 根已实现波动率相对当前波动率的对数倍率 log(fut_rv / cur_rv)。
"""
import torch
from torch import nn
import torch.nn.functional as F

import config


class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, kernel, dilation):
        super().__init__()
        self.left = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel_size=kernel, dilation=dilation, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, ch, kernel, dilation, dropout):
        super().__init__()
        self.c1 = CausalConv1d(ch, ch, kernel, dilation)
        self.n1 = nn.BatchNorm1d(ch)
        self.c2 = CausalConv1d(ch, ch, kernel, dilation)
        self.n2 = nn.BatchNorm1d(ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.drop(self.act(self.n1(self.c1(x))))
        y = self.drop(self.act(self.n2(self.c2(y))))
        return self.act(x + y)


class SeqEncoder(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.in_drop = nn.Dropout1d(config.INPUT_FEATURE_DROPOUT)
        self.proj = nn.Conv1d(n_in, hidden, kernel_size=1)
        self.blocks = nn.Sequential(*[TemporalBlock(hidden, config.KERNEL_SIZE, d, config.DROPOUT)
                                      for d in config.DILATIONS])
        self.attn = nn.Conv1d(hidden, 1, kernel_size=1)
        self.out_dim = 2 * hidden

    def forward(self, x):                       # [B, T, F]
        z = self.blocks(self.proj(self.in_drop(x.transpose(1, 2))))
        w = torch.softmax(self.attn(z), dim=-1)
        return torch.cat([z[:, :, -1], (z * w).sum(dim=-1)], dim=1)


class TCNv9(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.gold = SeqEncoder(n_features, config.GOLD_HIDDEN)
        feat_dim = self.gold.out_dim
        self.head = nn.Sequential(
            nn.Linear(feat_dim, config.HEAD_HIDDEN),
            nn.LayerNorm(config.HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HEAD_HIDDEN, 1),
        )
        self.vol_head = nn.Sequential(
            nn.Linear(feat_dim, config.HEAD_HIDDEN),
            nn.LayerNorm(config.HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HEAD_HIDDEN, 1),
        )

    def forward(self, x):
        h = self.gold(x)
        return self.head(h).squeeze(-1), self.vol_head(h).squeeze(-1)
