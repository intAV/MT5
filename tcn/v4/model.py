import torch
from torch import nn
import torch.nn.functional as F
import config

class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, kernel, dilation):
        super().__init__()
        self.left_padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel_size=kernel, padding=0, dilation=dilation)

    def forward(self, x):
        # Pad only on the left: output at t cannot depend on input after t.
        return self.conv(F.pad(x, (self.left_padding, 0)))
class Block(nn.Module):
    def __init__(self,cin,cout,kernel,dilation,drop):
        super().__init__()
        self.c1=CausalConv1d(cin,cout,kernel,dilation); self.n1=nn.BatchNorm1d(cout)
        self.c2=CausalConv1d(cout,cout,kernel,dilation); self.n2=nn.BatchNorm1d(cout)
        self.drop=nn.Dropout(drop); self.act=nn.GELU()
        self.skip=nn.Conv1d(cin,cout,1) if cin!=cout else nn.Identity()
    def forward(self,x):
        y=self.drop(self.act(self.n1(self.c1(x))))
        y=self.drop(self.act(self.n2(self.c2(y))))
        return self.act(y+self.skip(x))

class TCNClassifier(nn.Module):
    def __init__(self,n_features):
        super().__init__()
        layers=[]; cin=n_features
        for i,cout in enumerate(config.CHANNELS):
            layers.append(Block(cin,cout,config.KERNEL_SIZE,2**i,config.DROPOUT)); cin=cout
        self.tcn=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Linear(cin,64),nn.LayerNorm(64),nn.GELU(),
                                 nn.Dropout(config.DROPOUT),nn.Linear(64,config.NUM_CLASSES))
    def forward(self,x):
        # Only last causal time-step is used for classification.
        z=self.tcn(x.transpose(1,2))
        return self.head(z[:,:,-1])
