import torch
import torch.nn as nn
import torch.nn.functional as F

class RecurrentBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t=2):
        super(RecurrentBlock, self).__init__()
        self.t = t
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        x = self.conv1x1(x)
        for i in range(self.t):
            x = self.conv(x) + x
        return x

class RRCNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t=2):
        super(RRCNNBlock, self).__init__()
        self.RCNN = nn.Sequential(
            RecurrentBlock(in_channels, out_channels, t=t),
            RecurrentBlock(out_channels, out_channels, t=t)
        )
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)  
        
    def forward(self, x):
        x_res = self.conv1x1(x)  
        return self.RCNN(x) + x_res

class R2U_Net(nn.Module):
    def __init__(self, img_ch=3, output_ch=1, t=2):
        super(R2U_Net, self).__init__()
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)

        self.RRCNN1 = RRCNNBlock(img_ch, 64, t=t)
        self.RRCNN2 = RRCNNBlock(64, 128, t=t)
        self.RRCNN3 = RRCNNBlock(128, 256, t=t)
        self.RRCNN4 = RRCNNBlock(256, 512, t=t)
        self.RRCNN5 = RRCNNBlock(512, 1024, t=t)

        self.Up5 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN5 = RRCNNBlock(1024, 512, t=t)
        
        self.Up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN4 = RRCNNBlock(512, 256, t=t)
        
        self.Up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN3 = RRCNNBlock(256, 128, t=t)
        
        self.Up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN2 = RRCNNBlock(128, 64, t=t)
        
        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1)

    def forward(self, x):
        x1 = self.RRCNN1(x)
        x2 = self.Maxpool(x1)
        x2 = self.RRCNN2(x2)
        
        x3 = self.Maxpool(x2)
        x3 = self.RRCNN3(x3)
        
        x4 = self.Maxpool(x3)
        x4 = self.RRCNN4(x4)
        
        x5 = self.Maxpool(x4)
        x5 = self.RRCNN5(x5)

        d5 = self.Up5(x5)
        d5 = F.pad(d5, (0, x4.shape[2] - d5.shape[2], 0, x4.shape[3] - d5.shape[3]))
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_RRCNN5(d5)
        
        d4 = self.Up4(d5)
        d4 = F.pad(d4, (0, x3.shape[2] - d4.shape[2], 0, x3.shape[3] - d4.shape[3]))
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_RRCNN4(d4)
        
        d3 = self.Up3(d4)
        d3 = F.pad(d3, (0, x2.shape[2] - d3.shape[2], 0, x2.shape[3] - d3.shape[3]))
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_RRCNN3(d3)
        
        d2 = self.Up2(d3)
        d2 = F.pad(d2, (0, x1.shape[2] - d2.shape[2], 0, x1.shape[3] - d2.shape[3]))
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_RRCNN2(d2)
        
        out = self.Conv_1x1(d2)
        return out
