import random
import numpy as np
import collections

import torch
from torch import tensor
import torch.nn as nn
from torch.optim.adam import Adam
import torch.nn.functional as F
from torch.distributions import Categorical
import torchvision.transforms as T




class ReplayBuffer():
    def __init__(self, buffer_limit):
        self.buffer = collections.deque(maxlen=buffer_limit)

    def append(self, transition):
        self.buffer.append(transition)
    
    def sample(self, n):
        mini_batch = random.sample(self.buffer, n)
        s_lst, a_lst, r_lst, s_prime_lst = [], [], [], []

        for transition in mini_batch:
            if transition['next_state'] is None or transition['reward'] is None: 
                continue
            else: 
                s_lst.append(transition['state'].numpy())
                a_lst.append(transition['action'].numpy())
                r_lst.append(transition['reward'].numpy())
                s_prime_lst.append(transition['next_state'].numpy())
        
        return torch.tensor(s_lst, dtype=torch.float), torch.tensor(a_lst, dtype=torch.long), \
                torch.tensor(r_lst, dtype=torch.float), torch.tensor(s_prime_lst, dtype=torch.float) 
    
    def size(self):
        return len(self.buffer)

    def __len__(self):
        return len(self.buffer)

class PolicyNet(nn.Module):
    def __init__(self):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(16, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 4)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        probs = self.softmax(self.fc3(x))
        z = probs == 0.0 
        z = z.float() * 1e-8
        return Categorical(probs), probs + z 

class QNet(nn.Module):
    def __init__(self):
        super(QNet, self).__init__()
        self.fc1 = nn.Linear(16, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 4)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        return self.fc3(x)