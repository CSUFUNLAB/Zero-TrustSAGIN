from math import gamma
import random
import logging
from collections import deque
import numpy as np

from pypoc.SumTree import SumTree

import torch
from torch import tensor
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as T

import logging

LOGGER = logging.getLogger(__name__)


class PyTorchQNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Define NN here
        self.fc1 = nn.Linear(16, 12)
        self.fc2 = nn.Linear(12, 8)
        self.fc3 = nn.Linear(8, 4)
        self.fc4 = nn.Linear(4, 2)

    # This could be called with either one element, or with a batch (for optimization)
    # so, it will return a tensor [[q-values], [q-values2],...]
    def forward(self, x):
        # Define flow here
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        return x


class ReplayMemory:
    def __init__(self, capacity):
        # self.memory = deque(maxlen=capacity)
        self.memory = []
        self.counter = 0

    def append(self, element):
        self.memory.append(element)
        self.counter += 1

    # def sample(self, sample_count):
    #     '''
    #     Sample replays that have been fully filled out
    #     (no None values, etc)
    #     '''
    #     LOGGER.debug(f'Current samples: {self.memory}')
    #     sample_list = random.sample(self.memory, sample_count)
    #     samples = []
    #     count = 0
    #     for s in sample_list:
    #         if s['next_state'] is None or s['reward'] is None:
    #             continue
    #         else:
    #             samples.append(s)

    #     return samples
    def sample2(self, batch_size):
        samples = []
        cur_length = len(self.memory)
        sample_list = self.memory
        if cur_length >= batch_size:
            sample_list = random.sample(self.memory, batch_size)
        for s in sample_list:
            if s['next_state'] is None or s['reward'] is None:
                continue
            else:
                samples.append(s)
        return samples

    def sample(self, sample_count):
        '''
        Sample replays that have been fully filled out
        (no None values, etc)
        '''
        samples = []
        sample_count = int(sample_count)
        cur_length = len(self.memory)

        if cur_length < sample_count:
            return samples

        start = random.randint(0, cur_length - sample_count)
        sample_list = self.memory[start: start + sample_count]
        for s in sample_list:
            if s['next_state'] is None or s['reward'] is None:
                continue
            else:
                samples.append(s)

        return samples

    def __len__(self):
        return len(self.memory)


class ReplayMemoryPER:
    def __init__(self, memory_size=3000) -> None:
        self.tree = SumTree(memory_size)
        self.memory_size = memory_size

    def push_data(self, data, delay):
        r_delay = 100 / np.abs(delay)
        p = np.tanh(r_delay)
        self.tree.add(p, data)

    def sample(self, batch_size):
        res = []
        idxs = []

        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            idx, p, data = self.tree.get(s)

            if data['next_state'] is None or data['reward'] is None:
                continue

            idxs.append(idx)
            res.append(data)

        return res

    def size(self):
        return self.tree.n_entries


# Modle A3C
class PyTorchA3CNetwork(nn.Module):
    def set_init(self, layers):
        for layer in layers:
            nn.init.normal_(layer.weight, mean=0., std=0.1)
            nn.init.constant_(layer.bias, 0.)

    def __init__(self):
        super().__init__()
        self.s_dim = 5  # 状态空间维度
        self.a_dim = 4  # 动作空间维度
        self.pi1 = nn.Linear(self.s_dim, self.s_dim * self.a_dim)
        self.pi2 = nn.Linear(self.s_dim * self.a_dim, self.a_dim)
        self.v1 = nn.Linear(self.s_dim, self.s_dim * self.a_dim)
        self.v2 = nn.Linear(self.s_dim * self.a_dim, 1)
        self.set_init([self.pi1, self.pi2, self.v1, self.v2])
        self.distribution = torch.distributions.Categorical

    def forward(self, x):
        pi1 = torch.tanh(self.pi1(x))
        logits = self.pi2(pi1)
        v1 = torch.tanh(self.v1(x))
        values = self.v2(v1)
        return logits, values

    def choose_action(self, s):
        self.eval()
        logits, _ = self.forward(s)
        prob = F.softmax(logits, dim=1).data
        m = self.distribution(prob)
        return m.sample().numpy()[0]

    def loss_func(self, s, a, v_t):
        self.train()
        logits, values = self.forward(s)
        td = v_t - values
        c_loss = td.pow(2)

        probs = F.softmax(logits, dim=1)
        m = self.distribution(probs)
        exp_v = m.log_prob(a) * td.detach().squeeze()
        a_loss = -exp_v
        total_loss = (c_loss + a_loss).mean()
        return total_loss


# Modle A3CBC
class PyTorchA3CBCNetwork(nn.Module):
    def set_init(self, layers):
        for layer in layers:
            nn.init.normal_(layer.weight, mean=0., std=0.1)
            nn.init.constant_(layer.bias, 0.)

    def __init__(self):
        super().__init__()
        self.s_dim = 7  # 状态空间维度
        self.a_dim = 5  # 动作空间维度
        self.pi1 = nn.Linear(self.s_dim, self.s_dim * self.a_dim)
        self.pi2 = nn.Linear(self.s_dim * self.a_dim, self.a_dim)
        self.v1 = nn.Linear(self.s_dim, self.s_dim * self.a_dim)
        self.v2 = nn.Linear(self.s_dim * self.a_dim, 1)
        self.set_init([self.pi1, self.pi2, self.v1, self.v2])
        self.distribution = torch.distributions.Categorical

    def forward(self, x):
        pi1 = torch.tanh(self.pi1(x))
        logits = self.pi2(pi1)
        v1 = torch.tanh(self.v1(x))
        values = self.v2(v1)
        return logits, values

    def choose_action(self, s):
        self.eval()
        logits, _ = self.forward(s)
        prob = F.softmax(logits, dim=1).data
        m = self.distribution(prob)
        return m.sample().numpy()[0]

    def loss_func(self, s, a, v_t):
        self.train()
        logits, values = self.forward(s)
        td = v_t - values
        c_loss = td.pow(2)

        probs = F.softmax(logits, dim=1)
        m = self.distribution(probs)
        exp_v = m.log_prob(a) * td.detach().squeeze()
        a_loss = -exp_v
        total_loss = (c_loss + a_loss).mean()
        return total_loss
