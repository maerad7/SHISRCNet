import torch
import torch.nn as nn


class DelationConv2d(nn.Module):
    def __init__(self,in_channel, out_channel, dilation_rate):
        super(DelationConv2d,self).__init__()
        self.conv2d = nn.Conv2d(in_channel, out_channel, (3,3),dilation=dilation_rate)
        self.batch_normal2d = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv2d(x)
        x = self.batch_normal2d(x)
        x = self.relu(x)
        return x

class MSF(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(MSF,self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=2)
        self.conv1 = nn.Conv2d(in_channel,in_channel,(1,1))
        self.conv2 = nn.Conv2d(in_channel,in_channel,(1,1))
        self.conv3 = nn.Conv2d(in_channel,in_channel,(1,1))
        self.conv4 = nn.Conv2d(in_channel,in_channel,(1,1))

    def foward(self,d1,d2,d3,d4):
        d1 = self.gap(d1)
        d2 = self.gap(d2)
        d3 = self.gap(d3)
        d4 = self.gap(d4)
        d1 = self.conv1(d1)
        d2 = self.conv2(d2)
        d3 = self.conv3(d3)
        d4 = self.conv4(d4)
        all_w = torch.concat([d1,d2,d3,d4])
        return all_w


class MFEblock(nn.Module):
    def __init__(self,in_channel,out_channel):
        super(MFEblock,self).__init__()
        self.conv1 = nn.Conv2d(in_channel,out_channel,(3,3))
        self.delation_conv1 = DelationConv2d(in_channel,out_channel,2)
        self.delation_conv2 = DelationConv2d(in_channel,out_channel,4)
        self.delation_conv3 = DelationConv2d(in_channel,out_channel,8)




class SuperReoslutionModule(nn.Module):
    def __init__(self):
        super(SuperReoslutionModule, self).__init__()
        self.conv1 = nn.Conv2d(3,128,(3,3))
