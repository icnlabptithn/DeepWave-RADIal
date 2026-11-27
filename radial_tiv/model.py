"""Compact three-stage U-Net, explicit implementation choice where paper silent."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True),
                               nn.Conv2d(co,co,3,padding=1,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True))
    def forward(self,x):return self.net(x)
class Up(nn.Module):
    def __init__(self,ci,cs,co):
        super().__init__();self.up=nn.ConvTranspose2d(ci,co,2,stride=2);self.conv=ConvBlock(co+cs,co)
    def forward(self,x,skip):
        x=self.up(x)
        if x.shape[-2:]!=skip.shape[-2:]:x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return self.conv(torch.cat([x,skip],dim=1))
class CompactUNet(nn.Module):
    def __init__(self,in_channels=4,base_channels=24):
        super().__init__();b=base_channels
        self.e1=ConvBlock(in_channels,b);self.e2=ConvBlock(b,2*b);self.e3=ConvBlock(2*b,4*b)
        self.pool=nn.MaxPool2d(2);self.mid=ConvBlock(4*b,8*b)
        self.u3=Up(8*b,4*b,4*b);self.u2=Up(4*b,2*b,2*b);self.u1=Up(2*b,b,b)
        self.head=nn.Conv2d(b,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(self.pool(a));c=self.e3(self.pool(b));m=self.mid(self.pool(c))
        return self.head(self.u1(self.u2(self.u3(m,c),b),a))
