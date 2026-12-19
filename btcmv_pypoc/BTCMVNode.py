import logging
from torch import nn
import config
import random
import btcmv_pypoc.models as models
import numpy as np
import torch
import networkx as nx

from btcmv_pypoc.btcm_trust import calculate_integrated_trust
from btcmv_pypoc.node import RestrictedNode, Packet
import btcmv_pypoc.topology as tp
import atexit

logging.basicConfig(level=logging.ERROR)
LOGGER = logging.getLogger(__name__)

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
# device = torch.device("cpu")
print('device =', device)


class BTCMNode(RestrictedNode):

    def __init__(self, node_type, step_value, mobility_model, packet_size, gen_rate, max_buffer_size):
        """ Initialize model training parameters and model itself

        """
        super().__init__(node_type, step_value, mobility_model, packet_size, gen_rate, max_buffer_size)

        self.train = 0

    def initalize_data(self):
        super().initalize_data()
        self.data.update({'memory_set': []})

    def relay(self, network):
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
            # TODO train_relay
            if not self.neighbor_edge_list_updated:
                self.update_neighbor_edge_list(network)

            new_queue = []
            for packet in self.queue:

                if packet.next_node in self.next_ok_tick_for and network.tick < self.next_ok_tick_for[packet.next_node]:
                    # self.handle_packet_jiami(packet, packet.next_node)
                    new_queue.append(packet)
                    continue

                kind = self.malicious_action(network, packet)
                if kind == 1:
                    continue

                # selected_action: 0=不更新路径 1=uav 2=leo 3=geo 4=bs 5=drop packet
                offload_node = self.btcmv_choose_action(
                    [packet.next_node, get_uav_node(), get_leo_node(), get_geo_node(), get_ground_node()])

                if type(offload_node) != int and offload_node not in packet.path_nodes['past']:
                    new_path = search_new_path(packet.next_node, offload_node, packet.destination)
                    # other nodes will follow the shortest path, and result in loop transmission, so don't offload
                    if new_path:
                        packet.recal_path(new_path)
                    network.push_into_network(self, packet)  # 必须有的一步
                    self.data['relayed_packets'].append(packet)  # 必须有的一步
                else:
                    packet.dropped(network.tick)
                    self.data['dropped_packets'].append(packet)

                memory_set = {'from': packet.path_nodes['past'][len(packet.path_nodes['past']) - 1].id, 'to': self.id,
                              'success': True, 'timestamp': network.tick,
                              'id': Packet.generated_count}

                if kind == 2:
                    memory_set = {'from': packet.path_nodes['past'][len(packet.path_nodes['past']) - 1].id,
                                  'to': self.id, 'success': False, 'timestamp': network.tick,
                                  'id': Packet.generated_count}
                self.data['memory_set'].append(memory_set)

            self.queue = new_queue  # 必须有的一步

        train_relay()
        # if self.train == 1:
        #     train_relay()
        # else:
        #     super().relay(network)

    def transmit(self, network):
        raise Exception('BTCMV IMPLEMENTATION ONLY FOR RELAYING')

    def set_train(self):
        self.train = 1
        # ...

    def saveModels(self):
        pass

    def btcmv_choose_action(self, candidate_nodes):
        candidate_nodes = [node for node in candidate_nodes if not isinstance(node, int)]

        len_arr = len(self.data['memory_set'])
        if len_arr < 40:
            return candidate_nodes[random.randint(0, len(candidate_nodes) - 1)]

        interaction_records = self.data['memory_set'][len_arr - 40:]
        interaction_records.sort(key=lambda x: x['timestamp'])
        tmp = []
        for node_j in candidate_nodes:
            integrated_trust_value = calculate_integrated_trust(
                records=interaction_records,
                Node_i=self.id,
                Node_j=node_j.id,
                uu=0.02,  # 失败交互的敏感度
                confidence_threshold=0.75,  # 置信阈值
                TT=6,  # 滑动窗口长度
                n=10,  # number of time periods (n)
                alpha_Nd=0.5,  # assignment weight
                tr=0.7,  # trust threshold
                rate_regulatory_factor=0.8  # 0 - 1
            )
            tmp.append((integrated_trust_value, node_j))
        tmp.sort(key=lambda x: x[0], reverse=True)
        return tmp[0][1]
