import logging
import config
import random

import a3cbc_pypoc.SACmodels as models
import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
from a3cbc_pypoc.node import RestrictedMovingNode

from torch.optim.adam import Adam

logging.basicConfig(level=logging.DEBUG)
LOGGER = logging.getLogger(__name__)


g_q_value_target_network1 = models.QNet() 
g_q_value_target_network2 = models.QNet() 

class SACNode(RestrictedMovingNode):
    '''
    This node will define all training, recording and updating methods
    for a Q-Network implementation.
    '''

    def __init__(self, node_type, step_value, mobility_model, packet_size, gen_rate, max_buffer_size):
        """ Initialize model training parameters and model itself

        """
        super().__init__(node_type, step_value, mobility_model, max_buffer_size)

        self.TRAINING_RUN = True

        configuration = config.sac_model
        capacity = configuration['capacity']
        self.max_neighbors = configuration['max_neighbors']
        self.GAMMA = configuration['gamma']
        self.BATCH_SIZE = configuration['batch_size']
        self.min_memory_size = configuration['min_memory_size']
        self.tau = configuration['tau']
        self.target_entropy = configuration['target_entropy']

        self.steps_done = 0
        self.action_space = [0, 1, 2, 3]
        self.action_space_size = len(self.action_space)

        self.replay_memory = models.ReplayBuffer(capacity)
        
        self.policy_network = models.PolicyNet()
        self.q_value_network1 = models.QNet()
        self.q_value_network2 = models.QNet()
        # self.q_value_target_network1 = models.QNet()
        # self.q_value_target_network2 = models.QNet()

        self.q_value_network1.load_state_dict(g_q_value_target_network1.state_dict())

        self.q_value_network2.load_state_dict(g_q_value_target_network2.state_dict())

        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.alpha = self.log_alpha.exp().detach()

        self.q_value1_opt = Adam(self.q_value_network1.parameters(), lr=configuration['lr_q'])
        self.q_value2_opt = Adam(self.q_value_network2.parameters(), lr=configuration['lr_q'])
        self.policy_opt = Adam(self.policy_network.parameters(), lr=configuration['lr_pi'])
        self.alpha_opt = Adam([self.log_alpha], lr=configuration['lr_alpha'])



    def initalize_data(self):
        super().initalize_data()
        self.data.update({'memory_set': []})
        self.data.update({'alpha': []})
        self.data.update({'alpha_loss': []})
        self.data.update({'q_loss': []})
        self.data.update({'policy_loss': []})

    def relay(self, network):
        
        def get_geo_node(self):
            sat_nodes = []
            for node in network.nodes:
                if node.name == 'geo-satellites':
                    sat_nodes.append(node)
            sat_node = random.choice(sat_nodes)
            return sat_node

        def get_leo_node(self):
            sat_nodes = []
            for node in network.nodes:
                if node.name == 'leo-satellites':
                    is_distance_ok = np.linalg.norm(np.array(self.position) - np.array(node.position)) < 2000
                    if is_distance_ok:
                        sat_nodes.append(node)
            if len(sat_nodes) == 0:
                return -1
            sat_node = random.choice(sat_nodes)
            return sat_node
        
        def get_uav_node(self):
            uav_nodes = []
            for node in network.nodes:
                if node.name == 'uav-base-stations':
                    uav_nodes.append(node)
            while True:
                uav_node = random.choice(uav_nodes)
                return uav_node

        self.state = self.get_state(network)
        
        if self.queue: 
            packet = self.queue.pop()

            selected_action = self.choose_action( self.state.to(torch.float32) ).item()

            if selected_action == 0:
                packet.next_node.receive(network, packet)
                self.data['relayed_packets'].append(packet)
            else: 
                if selected_action == 1:
                    the_next_node = get_geo_node(self)
                elif selected_action == 2:
                    the_next_node = get_leo_node(self)
                    if the_next_node == -1:
                        the_next_node = get_geo_node(self)
                else:
                    the_next_node = get_uav_node(self)

                try:
                    new_path = random.choice(
                        list(nx.all_shortest_paths(
                            network, the_next_node, packet.destination, weight="Channel")))
                except nx.exception.NetworkXNoPath:

                    raise
                packet.recal_path(new_path)
                the_next_node.receive(network, packet)

            memory_set = {'tick': torch.tensor([network.tick]), 'state': self.state,
                          'action': torch.tensor([selected_action]),
                          'reward': None, 'next_state': None}
            self.steps_done += 1
            self.replay_memory.append(memory_set)
            network.request_state(self, memory_set)
            packet.reward_request(memory_set)

            self.data['memory_set'].append(memory_set)

        alpha, alpha_loss, q_loss, policy_loss = self.train()
        if alpha != -1: 
            self.data['alpha'].append(alpha)
            self.data['alpha_loss'].append(alpha_loss)
            self.data['q_loss'].append(q_loss)
            self.data['policy_loss'].append(policy_loss)

    def transmit(self, network):
        raise Exception('SAC IMPLEMENTATION ONLY FOR RELAYING')

    def train(self): 
        if self.replay_memory.size() < self.min_memory_size: 
            return -1, -1, -1, -1 
        
        batch = self.replay_memory.sample(self.BATCH_SIZE) 
        if len(batch[0]) == 0: 
            return -1, -1, -1, -1
        states, actions, rewards, next_states = batch 

        # Calculating the Q-Value target
        with torch.no_grad():
            _, next_probs = self.policy_network(next_states)
            next_log_probs = torch.log(next_probs)
            next_q1 = g_q_value_target_network1(next_states)
            next_q2 = g_q_value_target_network2(next_states)
            next_q = torch.min(next_q1, next_q2)
            next_v = (next_probs * (next_q - self.alpha * next_log_probs)).sum(-1).unsqueeze(-1)
            target_q = rewards + self.GAMMA * next_v

        q1 = self.q_value_network1(states).gather(1, actions)
        q2 = self.q_value_network2(states).gather(1, actions)
        q1_loss = 0.5 * F.mse_loss(q1, target_q)
        q2_loss = 0.5 * F.mse_loss(q2, target_q)

        # Calculating the Policy target
        _, probs = self.policy_network(states)
        log_probs = torch.log(probs)
        with torch.no_grad():
            q1 = self.q_value_network1(states)
            q2 = self.q_value_network2(states)
            q = torch.min(q1, q2)

        policy_loss = (probs * (self.alpha.detach() * log_probs - q)).sum(-1).mean()

        self.q_value1_opt.zero_grad()
        q1_loss.backward()
        self.q_value1_opt.step()

        self.q_value2_opt.zero_grad()
        q2_loss.backward()
        self.q_value2_opt.step()

        self.policy_opt.zero_grad()
        policy_loss.backward()
        self.policy_opt.step()

        log_probs = (probs * log_probs).sum(-1)
        alpha_loss = -(self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        self.alpha = self.log_alpha.exp().detach()

        self.soft_update_target_network()

        return self.alpha.item(), alpha_loss.item(), 0.5 * (q1_loss + q2_loss).item(), policy_loss.item()

    def get_state(self, network):
        """
        """
        LOGGER.debug(f'Getting state for node {self}')
        state = np.zeros(self.max_neighbors ** 2)  # Array consists of neighbors and their neighbors as well
        # Collect packet size info for all neighbors, and neighbor of neighbors
        index = 0
        for neighbor in nx.neighbors(network, self):
            if index >= len(state):
                break
            state[index] = len(neighbor.queue)
            for neighbor_in_law in nx.neighbors(network, neighbor):
                if index >= len(state) - 1:
                    break
                index += 1
                state[index] = len(neighbor_in_law.queue)
            index += 1

        LOGGER.debug(f'State for {self} at tick {network.tick}: {state}')
        state = torch.from_numpy(state)
        return state

    def soft_update_target_network(self):
        for param_target, param in zip(g_q_value_target_network1.parameters(), self.q_value_network1.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)
        for param_target, param in zip(g_q_value_target_network2.parameters(), self.q_value_network2.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)

    def choose_action(self, states, do_greedy=False):
        with torch.no_grad():
            dist, p = self.policy_network(states)
            if do_greedy:
                action = p.argmax(-1)
            else:
                action = dist.sample()
        return action.detach()

    def set_to_eval_mode(self):
        self.policy_network.eval()

    def saveModels(self):
        pass
        # torch.save(gnet.state_dict(), 'output/models/gnet.pt')
