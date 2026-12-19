from hashlib import new
import imp
import os
import logging
from struct import pack
import config
import time
import math
import random

import a3cbc_pypoc.models as models
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
import networkx as nx
from a3cbc_pypoc.node import RestrictedNode

import a3cbc_pypoc.topology as tp

import atexit
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.ERROR)
LOGGER = logging.getLogger(__name__)


class SharedAdam(torch.optim.Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8,
                 weight_decay=0):
        super(SharedAdam, self).__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        # State initialization
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p.data)
                state['exp_avg_sq'] = torch.zeros_like(p.data)

                # share in memory
                # state['exp_avg'].share_memory_()
                # state['exp_avg_sq'].share_memory_()


gnet = models.PyTorchA3CNetwork()
g_opt = SharedAdam(gnet.parameters(), lr=1e-4, betas=(0.92, 0.99))


class A3CNode(RestrictedNode):
    '''
    This node will define all training, recording and updating methods
    for a Q-Network implementation.
    '''

    def __init__(self, node_type, step_value, mobility_model, packet_size, gen_rate, max_buffer_size):
        """ Initialize model training parameters and model itself

        """
        super().__init__(node_type, step_value, mobility_model, packet_size, gen_rate, max_buffer_size)

        atexit.register(self.saveModels)

        self.TRAINING_RUN = True

        configuration = config.a3c_model
        capacity = configuration['capacity']
        self.max_neighbors = configuration['max_neighbors']
        self.GAMMA = configuration['gamma']
        self.UPDATE_GLOBAL_ITER = configuration['update_global_iter']
        self.BATCH_SIZE = configuration['batch_size']

        self.steps_done = 0

        self.replay_memory = models.ReplayMemory(capacity)
        self.lnet = models.PyTorchA3CNetwork()

        self.train = 0

        # self.lnet.load_state_dict(torch.load('output/models/gnet.pt'))

        global gnet
        global g_opt

    def initalize_data(self):
        super().initalize_data()
        self.data.update({'memory_set': []})
        self.data.update({'loss': []})
        self.data.update({'q-values': []})

    def relay(self, network):
        # print("q")
        def get_geo_node():
            sat_nodes = []
            for node in network.nodes:
                if node.name == 'geo-satellites':
                    sat_nodes.append(node)
            if len(sat_nodes) == 0:
                return -1
            sat_node = random.choice(sat_nodes)
            return sat_node

        def get_leo_node():
            sat_nodes = []
            for node in network.nodes:
                if node.name == 'leo-satellites':
                    sat_nodes.append(node)
            if len(sat_nodes) == 0:
                return -2
            sat_node = random.choice(sat_nodes)
            return sat_node

        def get_uav_node():
            uav_nodes = []
            for node in network.nodes:
                if node.name == 'uav-base-stations' and tp.is_distance_ok(self, node):
                    uav_nodes.append(node)
            if len(uav_nodes) == 0:
                return -3
            uav_node = random.choice(uav_nodes)
            return uav_node

        def get_ground_node():
            uav_nodes = []
            for node in network.nodes:
                if node.node_type == 3 and tp.is_distance_ok(self, node):
                    uav_nodes.append(node)
            if len(uav_nodes) == 0:
                return -4
            uav_node = random.choice(uav_nodes)
            return uav_node

        def get_offload_node(selected_action):
            if selected_action == 1:
                # print(111)
                offload_node = get_uav_node()
            elif selected_action == 2:
                # print(222)
                offload_node = get_leo_node()
            elif selected_action == 3:
                offload_node = get_geo_node()
            elif selected_action == 4:
                offload_node = get_ground_node()
            else:
                print("action wrong!")
            return offload_node

        def search_new_path(next_node, offload_node, destination):
            shortest_path = []
            shortest_len = 10000
            ground_nodes = nx.neighbors(network, offload_node)
            for neighbor in ground_nodes:
                if neighbor != 'geo-satellites' and neighbor != 'leo-satellites':
                    try:
                        path = nx.shortest_path(network, neighbor, destination, weight='Channel')
                        # print(path, self, next_node, offload_node, destination)
                        if self not in path and next_node not in path:
                            lenth = len(path)
                            if shortest_len > lenth:
                                shortest_len = lenth
                                shortest_path = path
                    except:
                        continue
            if shortest_path:
                shortest_path.insert(0, offload_node)
            return shortest_path

        def train_relay():

            if not self.neighbor_edge_list_updated:
                self.update_neighbor_edge_list(network)

            self.state = self.get_state(network)
            new_queue = []
            for packet in self.queue:
                if packet.next_node in self.next_ok_tick_for and network.tick < self.next_ok_tick_for[packet.next_node]:
                    new_queue.append(packet)
                    continue

                kind = self.malicious_action(network, packet)
                if kind == 1:
                    continue

                selected_action = self.lnet.choose_action(self.v_wrap(self.state.numpy()[None, :]))
                # selected_action = 0
                if selected_action != 0 and packet.next_node.id != packet.destination.id:
                    offload_node = get_offload_node(selected_action)
                    if type(offload_node) != int and offload_node not in packet.path_nodes['past']:
                        new_path = search_new_path(packet.next_node, offload_node, packet.destination)
                        # other nodes will follow the shortest path, and result in loop transmission, so don't offload
                        if new_path:
                            packet.recal_path(new_path)

                network.push_into_network(self, packet)
                self.data['relayed_packets'].append(packet)

                gamma = self.GAMMA
                memory_set = {'tick': torch.tensor([network.tick]), 'state': self.state,
                              'action': torch.tensor([[selected_action]]),
                              'reward': None, 'next_state': None}

                if kind == 2:
                    # todo
                    # print(111)
                    wrong_action = 2
                    # malicious action
                    # for i in range(len(self.state)):
                    #    wrong_state[i] = random.random()
                    memory_set = {'tick': torch.tensor([network.tick]), 'state': self.state,
                                  'action': torch.tensor([[wrong_action]]),
                                  'reward': None, 'next_state': None}
                    gamma = random.random()

                self.steps_done += 1
                self.replay_memory.append(memory_set)
                network.request_state(self, memory_set)
                packet.reward_request(memory_set)
                self.data['memory_set'].append(memory_set)

                if self.steps_done % self.UPDATE_GLOBAL_ITER == 0:

                    samples = self.replay_memory.sample(self.BATCH_SIZE)
                    if len(samples) != 0:
                        s_ = samples[-1]['next_state'].numpy()
                        # s_ = [ e['next_state'].numpy() for e in samples ]
                        buffer_a = [e['action'].numpy() for e in samples]
                        buffer_s = [e['state'].numpy() for e in samples]
                        buffer_r = [e['reward'].numpy() for e in samples]

                        self.push_and_pull(g_opt, self.lnet, gnet, s_, buffer_s, buffer_a, buffer_r, gamma)

            self.queue = new_queue

        if self.train == 1:
            train_relay()
        else:
            super().relay(network)

    def transmit(self, network):
        raise Exception('A3C IMPLEMENTATION ONLY FOR RELAYING')

    # def optimize_model(self):
    #     pass

    def get_state(self, network):
        """
        """

        LOGGER.debug(f'Getting state for node {self}')
        state = np.zeros(5)  # Array consists of neighbors and their neighbors as well
        # Collect packet size info for all neighbors, and neighbor of neighbors

        # state = np.zeros(self.max_neighbors ** 2 + self.max_neighbors + 3)  # Array consists of neighbors and their neighbors as well
        # Collect packet size info for all neighbors, and neighbor of neighbors

        uav_queue = 0
        uav_num = 0
        leo_queue = 0
        leo_num = 0
        geo_queue = 0
        geo_num = 0
        for node in network.nodes:
            if node.name == 'uav-base-stations' and tp.is_distance_ok(self, node):
                uav_num += 1
                queue_size = 0
                for packet in node.queue:
                    queue_size += packet.size
                uav_queue += queue_size / node.max_buffer_size
            if node.name == 'leo-satellites':
                leo_num += 1
                queue_size = 0
                for packet in node.queue:
                    queue_size += packet.size
                leo_queue += queue_size / node.max_buffer_size
            if node.name == 'geo-satellites':
                geo_num += 1
                queue_size = 0
                for packet in node.queue:
                    queue_size += packet.size
                geo_queue += queue_size / node.max_buffer_size

        state[0] = uav_queue / uav_num if uav_num != 0 else 1
        state[1] = leo_queue / leo_num if leo_num != 0 else 1
        state[2] = geo_queue / geo_num if geo_num != 0 else 1

        '''
        i = 0
        for neighbor in nx.neighbors(network, self):
            if neighbor.node_type == 3 and i < self.max_neighbors:
                queue_size = 0
                for packet in neighbor.queue:
                    queue_size += packet.size
                state[i * (self.max_neighbors + 1) + 3] =  queue_size / neighbor.max_buffer_size
                j = 0
                for neighbor_in_law in nx.neighbors(network, neighbor):
                    if neighbor_in_law.node_type == 3 and j < self.max_neighbors:
                        j += 1
                        queue_size = 0
                        for packet in neighbor_in_law.queue:
                            queue_size += packet.size
                        state[i * (self.max_neighbors + 1) + j + 3] =  queue_size / neighbor_in_law.max_buffer_size
                i += 1
        
        '''
        # todo
        max_neighbor_num = 4
        neighbor_num = 0
        neighbor_in_law_num = 0
        neighbor_queue = 0
        neighbor_in_law_queue = 0

        i = max_neighbor_num
        for neighbor in nx.neighbors(network, self):
            if neighbor.node_type == 3 and i > 0:
                i -= 1
                neighbor_num += 1
                queue_size = 0
                for packet in neighbor.queue:
                    queue_size += packet.size
                neighbor_queue += queue_size / neighbor.max_buffer_size
                j = max_neighbor_num
                for neighbor_in_law in nx.neighbors(network, neighbor):
                    if (neighbor.name == "base-stations" or neighbor.name == "a3c-stations") and j > 0:
                        j -= 1
                        neighbor_in_law_num += 1
                        queue_size = 0
                        for packet in neighbor_in_law.queue:
                            queue_size += packet.size
                        neighbor_in_law_queue += queue_size / neighbor_in_law.max_buffer_size

        state[3] = neighbor_queue / neighbor_num if neighbor_num != 0 else 1
        state[4] = neighbor_in_law_queue / neighbor_in_law_num if neighbor_in_law_num != 0 else 1

        # state[2] = neighbor_trust / neighbor_num
        # state[3] = neighbor_in_law_trust / neighbor_in_law_num
        # print(state[0], state[1], state[2], state[3], state[4])

        LOGGER.debug(f'State for {self} at tick {network.tick}: {state}')
        state = torch.from_numpy(state)
        return state

    def v_wrap(self, np_array, dtype=np.float32):
        if np_array.dtype != dtype:
            np_array = np_array.astype(dtype)
        return torch.from_numpy(np_array)

    def push_and_pull(self, opt, lnet, gnet, s_, bs, ba, br, gamma):

        v_s_ = lnet.forward(self.v_wrap(s_[None, :]))[-1].data.numpy()[0, 0]
        buffer_v_target = []
        for r in br[::-1]:  # reverse buffer r
            v_s_ = r + gamma * v_s_
            buffer_v_target.append(v_s_)
        buffer_v_target.reverse()

        # lnet.train()
        # _, v_s_ = lnet.forward(self.v_wrap(np.vstack(s_)))
        # buffer_v_target = gamma * v_s_ + torch.from_numpy(np.array(br))

        loss = lnet.loss_func(
            self.v_wrap(np.vstack(bs)),
            self.v_wrap(np.array(ba), dtype=np.int64) if ba[0].dtype == np.int64 else self.v_wrap(np.vstack(ba)),
            self.v_wrap(np.array(buffer_v_target)[:, None]))

        self.data['loss'].append(loss.tolist())

        # loss = lnet.loss_func(
        #     self.v_wrap(np.vstack(bs)),
        #     self.v_wrap(np.array(ba), dtype=np.int64) if ba[0].dtype == np.int64 else self.v_wrap(np.vstack(ba)),
        #     buffer_v_target)

        # calculate local gradients and push local parameters to global
        opt.zero_grad()
        loss.backward()
        for lp, gp in zip(lnet.parameters(), gnet.parameters()):
            gp._grad = lp.grad
        opt.step()

        # pull global parameters
        lnet.load_state_dict(gnet.state_dict())

    def saveModels(self):
        pass
        # torch.save(gnet.state_dict(), 'output/models/gnet.pt')
