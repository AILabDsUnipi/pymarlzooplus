import torch as th
import torch.nn as nn


class vdnMixer(nn.Module):
    def __init__(self):
        super(vdnMixer, self).__init__()

    def forward(self, agent_qs, batch):
        return th.sum(agent_qs, dim=2, keepdim=True)
