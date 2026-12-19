import torch
import torch.nn as nn
from opacus import PrivacyEngine
import torch.nn.functional as F


class LeNet5(nn.Module):

    def __init__(self, in_channel, n_class):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc_shape = 16 * 4 * 4
        self.fc1 = nn.Linear(self.fc_shape, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, n_class)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, self.fc_shape)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class MLP(nn.Module):

    def __init__(self, n_class):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(784, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, n_class)

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class CNN1(nn.Module):

    def __init__(self, in_channel, n_class):
        super(CNN1, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, 6, 3)
        self.conv2 = nn.Conv2d(6, 16, 3)
        # reshape for both MNIST and CIFAR based on # of channels
        self.fc_shape = 16 * int(4.5 + in_channel * 0.5) * int(4.5 + in_channel * 0.5)
        self.fc1 = nn.Linear(self.fc_shape, 64)
        self.fc2 = nn.Linear(64, n_class)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, self.fc_shape)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CNN2(nn.Module):

    def __init__(self, in_channel, n_class):
        super(CNN2, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, 128, 3)
        self.conv2 = nn.Conv2d(128, 128, 3)
        self.fc_shape = 128 * int(4.5 + in_channel * 0.5) * int(4.5 + in_channel * 0.5)
        self.fc = nn.Linear(self.fc_shape, n_class)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, self.fc_shape)
        x = self.fc(x)
        return x


def init_model(model_type, in_channel, n_class):
    if model_type == 'LeNet5':
        model = LeNet5(in_channel, n_class)
    elif model_type == 'MLP':
        model = MLP(n_class)
    elif model_type == 'CNN1':
        model = CNN1(in_channel, n_class)
    elif model_type == 'CNN2':
        model = CNN2(in_channel, n_class)
    else:
        raise ValueError(f"Unknown model type {model_type}")

    return model


def init_optimizer(model, args):
    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(),
                                    lr=args.lr,
                                    momentum=args.momentum,
                                    weight_decay=5e-4)
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=args.lr,
                                     weight_decay=1e-4)
    else:
        raise ValueError("Unknown optimizer")

    return optimizer


def init_dp_optimizer(model, data_size, args):
    opt = init_optimizer(model, args)
    orders = [1 + x / 10. for x in range(1, 100)] + list(range(12, 64))
    privacy_engine = PrivacyEngine(
        model,
        sample_rate=args.batch_size / data_size,
        alphas=orders,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.l2_norm_clip,
    )
    # print(f"Using DP-SGD with sigma={args.noise_multiplier} and clipping norm max={args.l2_norm_clip}")
    privacy_engine.attach(opt)
    return opt


def init_dp_shared_dfl_adam(opt, model):
    orders = [1 + x / 10. for x in range(1, 100)] + list(range(12, 64))
    privacy_engine = PrivacyEngine(
        model,
        sample_rate=0.25,
        alphas=orders,
        noise_multiplier=1.0,
        max_grad_norm=1.0,
    )
    # print(f"Using DP-SGD with sigma={args.noise_multiplier} and clipping norm max={args.l2_norm_clip}")
    privacy_engine.attach(opt)
    return opt


class SharedDFLAdam(torch.optim.Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8,
                 weight_decay=0):
        super(SharedDFLAdam, self).__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        # State initialization
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p.data)
                state['exp_avg_sq'] = torch.zeros_like(p.data)


class PyTorchDFLA3CBCNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        self.s_dim = 7  # 状态空间维度
        self.a_dim = 5  # 动作空间维度
        self.pi1 = nn.Linear(self.s_dim, self.s_dim * self.a_dim)
        self.pi2 = nn.Linear(self.s_dim * self.a_dim, self.a_dim)  # Action
        self.v1 = nn.Linear(self.s_dim, self.s_dim * self.a_dim)
        self.v2 = nn.Linear(self.s_dim * self.a_dim, 1)  # Value
        self.set_init([self.pi1, self.pi2, self.v1, self.v2])
        self.distribution = torch.distributions.Categorical

    def set_init(self, layers):
        for layer in layers:
            nn.init.normal_(layer.weight, mean=0., std=0.1)
            nn.init.constant_(layer.bias, 0.)

    def forward(self, x):
        pi1 = torch.tanh(self.pi1(x))
        logits = self.pi2(pi1)  # A
        v1 = torch.tanh(self.v1(x))
        values = self.v2(v1)
        return logits, values

    def choose_action(self, s):
        self.eval()
        logits, _ = self.forward(s)
        prob = F.softmax(logits, dim=1).data  # A
        m = self.distribution(prob)
        numpy = m.sample().cpu().numpy()
        return numpy[0]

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
        return total_loss, c_loss.mean(), exp_v.mean()


class Client(nn.Module):

    def __init__(self, device):
        super(Client, self).__init__()

        self.proxy_model = PyTorchDFLA3CBCNetwork().to(device)
        self.private_model = PyTorchDFLA3CBCNetwork().to(device)

        self.private_opt = SharedDFLAdam(self.private_model.parameters(), lr=1e-4, betas=(0.92, 0.99))
        self.proxy_opt = init_dp_shared_dfl_adam(
            SharedDFLAdam(self.proxy_model.parameters(), lr=1e-4, betas=(0.92, 0.99)), self.proxy_model)

    def forward_pri(self, x):
        return self.private_model.forward(x)

    def forward_pro(self, x):
        return self.proxy_model.forward(x)

    def loss_func_pri(self, buffer_s, buffer_a, buffer_v_target_pri):
        return self.private_model.loss_func(buffer_s, buffer_a, buffer_v_target_pri)

    def loss_func_pro(self, buffer_s, buffer_a, buffer_v_target_pro):
        return self.proxy_model.loss_func(buffer_s, buffer_a, buffer_v_target_pro)

    def choose_action(self, s):
        return self.private_model.choose_action(s)
