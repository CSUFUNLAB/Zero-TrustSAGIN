'''
Defines core Node and Packet classes.
'''

__author__ = 'Hans Hofner'

import hashlib
from collections import deque, defaultdict
import copy
import mailbox
from platform import node
import time
import matplotlib.pyplot as plt
import numpy as np
import math
import random
import itertools
import logging
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.backends import default_backend

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

import os
import pypoc.models as models
import networkx as nx
import torch

logging.basicConfig(level=logging.ERROR)
LOGGER = logging.getLogger(__name__)

np.random.seed(13)


class Packet:
    arrived_count = 0
    dropped_count = 0
    generated_count = 0
    attack_packet_count = 0
    infect_attack_packet_count = 0

    @staticmethod
    def reset():
        Packet.arrived_count = 0
        Packet.dropped_count = 0
        Packet.generated_count = 0
        Packet.attack_packet_count = 0
        Packet.infect_attack_packet_count = 0

    @staticmethod
    def reset_attack():
        Packet.attack_packet_count = 0
        Packet.infect_attack_packet_count = 0

    def __init__(self, path, tick_time, size=1):
        '''
        Increments the Packet class-wide generated_count variable and
        assigns object attributes.

        :param path: List of Node objects representing a path from src to dest.
        :param size: Integer representing an arbitrary size of the Packet.
        '''
        self.size: int = size

        self._has_arrived = False
        self._has_dropped = False
        self.id = Packet.generated_count
        Packet.generated_count += 1

        self.destination = path[-1]
        self.path_nodes = {'past': [], 'future': []}
        self.path_nodes['past'].append(path[0])
        self.path_nodes['future'].extend(path[1:])

        # The `tick` at which the packet object was instanitated
        self.born_tick = tick_time
        self.died_tick = None

        self.memory_sets = []

        self.replay_memory_PERs = []

        self.sender = None
        self.nonce = None
        self.encrypted_data = None

        self.is_infect = 0

        LOGGER.debug(f'Created packet {self} with path {self.path_nodes}')

    def check_and_update_path(self, arrived_node, tick):
        '''
        Check if the Node that received `this` packet aligns with
        the path, and if so, update. If path empty, it means it
        arrived at destination node.

        :param arrived_node: Node object
        '''
        if arrived_node is self.path_nodes['future'][0]:
            arrived_node = self.path_nodes['future'][0]
            self.path_nodes['past'].append(arrived_node)
            self.path_nodes['future'].remove(arrived_node)
        else:
            raise Exception(f'Next node in path does not match! '
                            f'{arrived_node} =/= '
                            f'{self.path_nodes["future"][0]}')

        # If empty no more future
        if not self.path_nodes['future']:
            self.arrived(tick)
            arrived_node.data['arrived_packets'].append(self)

    def recal_path(self, path):
        if path[-1] != self.destination:
            raise Exception(f"Packet-{self} destination ({self.destination}) "
                            f"does not match new path destination ({path[-1]})")

        self.path_nodes['future'].clear()
        self.path_nodes['future'].extend(path)

    def arrived(self, tick):
        if self._has_dropped:
            raise Exception(f'Packet can not have arrived AND be dropped!!!'
                            f' info from Packet {self} arrived method')
        if not self._has_arrived:
            Packet.arrived_count += 1
            self.died_tick = tick
            self.delay = self.died_tick - self.born_tick
        self._has_arrived = True
        # Update average delay

        self._record_reward()

    def dropped(self, tick):
        if self._has_arrived:
            raise Exception(f'Packet can not have arrived AND be dropped!!!'
                            f' info from Packet {self} dropped method')
        if not self._has_dropped:
            Packet.dropped_count += 1
            self.died_tick = tick
            self.delay = self.died_tick - self.born_tick
        self._has_dropped = True

        self._record_reward()

    def reward_request(self, memory_set):
        '''
        Record all memory sets that need to be updated when packet
        arrives. Collect references to "memory_set" objects that 
        can be directly updated by this node.
        '''
        self.memory_sets.append(memory_set)

    def reward_request_PER(self, memory_set, replay_memory_PER):
        '''
        Record all memory sets that need to be updated when packet
        arrives. Collect references to "memory_set" objects that 
        can be directly updated by this node.
        '''
        self.memory_sets.append(memory_set)
        self.replay_memory_PERs.append(replay_memory_PER)

    def _record_reward(self):
        if self._has_arrived and self._has_dropped:
            raise Exception('Something is off, both has_arrived AND has_dropped are marked true')
        else:
            if not self.memory_sets:
                pass
            else:
                # Start updating all memory sets
                if not self.replay_memory_PERs:
                    for memory_set in self.memory_sets:
                        if self._has_arrived:
                            memory_set['reward'] = torch.tensor([1 / self.delay])
                        else:
                            memory_set['reward'] = torch.tensor([-self.delay])
                else:
                    for memory_set, replay_memory in zip(self.memory_sets, self.replay_memory_PERs):
                        if self._has_arrived:
                            memory_set['reward'] = torch.tensor([1 / self.delay])
                        else:
                            memory_set['reward'] = torch.tensor([-self.delay])
                        replay_memory.push_data(memory_set, self.delay)
            self.memory_sets.clear()

    @property
    def next_node(self):
        return self.path_nodes['future'][0]

    @property
    def last_node(self):
        return self.path_nodes['past'][-1]

    def __str__(self):
        return f'packet_{self.id}'

    def __repr__(self):
        return f'Packet(ID:{self.id}, SIZE:{self.size})'


def get_public_key_hash(public_key_a):
    # 将公钥对象序列化为字节串
    public_key_bytes = public_key_a.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )
    # 计算哈希值
    hash_object = hashlib.sha256()
    hash_object.update(public_key_bytes)
    return hash_object.hexdigest()


class Node:
    count = 0
    count_dict = {}

    def __init__(self, node_type, step_value, dh_parameters):
        '''
        Increment Node class `count` attribute and assign it to
        Node instance id attribute. Create data element.

        :param type: Integer corresponding to predefined integer types,
            i.e. Source node, Relay node or Destination node.
        :param step_value:
        '''
        self.id = Node.count
        Node.count += 1
        self.dict_id = 0
        self.dest_node_list = []
        self.wait_queue = []
        self.queue = []

        if not isinstance(node_type, int):
            raise TypeError(f'Invalid type for Node.node_type {self.node_type}')
        self.node_type = node_type
        self.time = 1
        self.packet_size = 1
        self.step_value = step_value

        self.edges = defaultdict(lambda: None)

        self.malicious = 0  # not malicious
        self.supervisor = 0  # not supervisor

        self.last_route_wrong = {}
        self.last_route_total = {}

        self.last_model_wrong = {}
        self.last_model_total = {}

        # 篡改packet数据
        self.last_falsify_data_total = {}
        self.last_falsify_data_wrong = {}

        # 验证失败
        self.last_fail_validate_total = {}
        self.last_fail_validate_wrong = {}

        self.send_num = {}
        self.receive_num = {}

        self.next_ok_tick_for = {}

        self.initalize_data()
        # 生成Diffie-Hellman参数
        # 节点A生成密钥对并注册公钥
        self.private_key = dh_parameters.generate_private_key()
        self.public_key = self.private_key.public_key()
        self.public_key_hash = get_public_key_hash(self.public_key)

        LOGGER.debug(f'Setting up node {self}')
        LOGGER.debug(f'Node Type: {self.node_type}')
        LOGGER.debug(f'Destination node list: {self.dest_node_list}')
        LOGGER.debug(f'Edges: {self.edges}')

    def generate_shared_key(self, other_public_key):
        # 生成与另一个节点的共享密钥
        shared_key = self.private_key.exchange(other_public_key)
        # 派生出加密密钥
        derived_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b'handshake data',
                           backend=default_backend()).derive(shared_key)
        return derived_key

    def handle_packet_jiami(self, packet, next_node):
        # TODO handle_packet_jiami
        # 节点A和B通过对方的公钥生成共享密钥
        derived_key = self.generate_shared_key(next_node.public_key)
        aead = ChaCha20Poly1305(derived_key)
        nonce = os.urandom(12)  # 随机生成Nonce
        data = b"Hello, Node B!"
        try:
            encrypted_data = aead.encrypt(nonce, data, None)  # 加密数据
            packet.encrypted_data = encrypted_data
            packet.nonce = nonce
            packet.sender = self.public_key_hash
            LOGGER.debug(f"节点{self.id}：加密成功")
        except Exception as e:  # 这里应该捕获更具体的异常
            raise Exception(f"节点{self.id}：加密消息失败: {e}")

    def handle_packet_jiemi(self, network, packet):
        if self.public_key_hash not in network.node_public_key.keys():
            if network.blockchain_buffer_cur < network.blockchain_buffer_size:
                network.node_public_key[self.public_key_hash] = self.public_key
                LOGGER.debug(
                    f"节点{self.id}发生错误：接收者公钥未在区块链中注册。该次解密默认成功，并将公钥注册到区块链中。")
                network.blockchain_buffer_cur += 1
            return True
        # TODO handle_packet_jiemi
        supervisors = []
        for node in network.nodes:
            if node.supervisor == 1:
                supervisors.append(node)
        check_node = random.choice(supervisors)
        if self.id in check_node.last_fail_validate_total:
            check_node.last_fail_validate_total[self.id] += 1
        else:
            check_node.last_fail_validate_total[self.id] = 1

        if self.id in check_node.last_falsify_data_total:
            check_node.last_falsify_data_total[self.id] += 1
        else:
            check_node.last_falsify_data_total[self.id] = 1

        packet_sender = packet.sender
        if packet_sender not in network.node_public_key.keys():
            # 找出发送者节点并将其公钥注册到区块链中 处理技巧-默认解密成功
            if network.blockchain_buffer_cur < network.blockchain_buffer_size:  # TODO 区块链(network)最大处理能力
                last_node = packet.path_nodes['past'][len(packet.path_nodes['past']) - 2]
                network.node_public_key[last_node.public_key_hash] = last_node.public_key
                LOGGER.debug(
                    f"节点{self.id}发生错误：发送者身份验证失败，发送者公钥未在区块链中注册。该次解密默认成功，并将公钥注册到区块链中。")
                # raise Exception(f"节点{self.id}发生错误：发送者身份验证失败，发送者公钥未在区块链中注册。")
                network.blockchain_buffer_cur += 1
            return True

        sender_public_key = network.node_public_key[packet_sender]
        derived_key = self.generate_shared_key(sender_public_key)
        aead_b = ChaCha20Poly1305(derived_key)
        # 解密数据
        try:
            decrypted_data = aead_b.decrypt(packet.nonce, packet.encrypted_data, None)
            # print(f"节点{self.id}：解密成功，消息内容：{decrypted_data.decode()}")
            LOGGER.debug(f"节点{self.id}：解密成功，消息内容：{decrypted_data.decode()}")
        except InvalidTag:
            # 如果抛出InvalidTag异常，表示认证标签不匹配，数据可能被篡改
            packet.dropped(network.tick)
            self.data['dropped_packets'].append(packet)
            # print(f"节点{self.id}：数据验证失败：认证标签不匹配，数据可能被篡改，操作丢掉该包")
            LOGGER.debug(f"节点{self.id}：数据验证失败：认证标签不匹配，数据可能被篡改，操作丢掉该包")
            if self.id in check_node.last_fail_validate_wrong:
                check_node.last_fail_validate_wrong[self.id] += 1
            else:
                check_node.last_fail_validate_wrong[self.id] = 1
            return False
        except Exception as e:
            # 其他解密错误
            packet.dropped(network.tick)
            self.data['dropped_packets'].append(packet)
            # print(f"节点{self.id}：解密失败：{e}，操作丢掉该包")
            LOGGER.debug(f"节点{self.id}：解密失败：{e}，操作丢掉该包")
            if self.id in check_node.last_falsify_data_wrong:
                check_node.last_falsify_data_wrong[self.id] += 1
            else:
                check_node.last_falsify_data_wrong[self.id] = 1
            return False
        return True

    def cal_trust(self, nodes_trust):
        # TODO 计算恶意节点评估结果 cal_trust
        node_trust = nodes_trust[self.id]

        '''
        if self.malicious == 0:
            self.data["trust"].append(1)
            return 1
        else:
            self.data["trust"].append(0)
            return 0
        '''
        if self.node_type == 3 or self.node_type == 1:
            # trust = node_trust.accuracy
            # if self.malicious:    ((node_trust.check_route_wrong + 1) / (node_trust.check_route_total + 1)
            trust = node_trust.accuracy \
                    * (1 - node_trust.check_route_wrong / node_trust.check_route_total) \
                    * (1 - node_trust.check_model_wrong / node_trust.check_model_total) \
                    * (1 - node_trust.check_falsify_data_wrong / node_trust.check_falsify_data_total) \
                    * (1 - node_trust.check_fail_validate_wrong / node_trust.check_fail_validate_total)

            # print((1 - node_trust.check_route_wrong / node_trust.check_route_total ), (1 - node_trust.check_model_wrong / node_trust.check_model_total))
            self.data["trust"].append(trust)
            return trust
        else:
            self.data["trust"].append(1)
            return 1

    def transmit(self, network):
        """abstract metho
        """
        LOGGER.error('No transmit method implemented!')

    def relay(self, network):
        """abstract method
        """
        LOGGER.error('No transmit method implemented!')

    def receive(self, node_from, network, received_packet):
        '''
        Update packet path and append to node queue.
        '''
        len_past = len(received_packet.path_nodes['past'])  # to old to receive
        # TODO 恶意节点向已建立链路或恶意偏离定义路径的邻居节点任意传输数据包以进行远距离传输
        if len_past > 18:
            received_packet.dropped(network.tick)
            self.data['dropped_packets'].append(received_packet)
            return

        if network.blockchain > 0:
            last_node = received_packet.path_nodes['past'][len_past - 1]
            self.check_last_node(network, last_node, received_packet)

        self.record_receive(node_from)
        node_from.record_send(self)

        received_packet.check_and_update_path(self, network.tick)
        self.wait_queue.append(received_packet)
        if self.node_type == 2:
            network.update_byte_count(received_packet)
            if received_packet.is_infect == 1:
                Packet.infect_attack_packet_count += 1
        self.data['received_packets'].append(received_packet)

    def record_receive(self, node_from):
        '''
        Update packet path and append to node queue.
        '''
        # if network.malicious_count == 0:
        #    print("Safe Env!")
        #    return
        # print(node_from.id, self.id)

        if node_from.id in self.receive_num:
            self.receive_num[node_from.id] += 1
        else:
            self.receive_num[node_from.id] = 1

    def record_send(self, node_to):
        '''
        Update packet path and append to node queue.
        '''

        # print(self.id, node_to.id)
        if node_to.id in self.send_num:
            self.send_num[node_to.id] += 1
        else:
            self.send_num[node_to.id] = 1

    def set_dict_id(self, name_of_node):
        self.dict_id = Node.count_dict.get(name_of_node, 0)
        Node.count_dict[name_of_node] = self.dict_id + 1

    def malicious_action(self, network, packet):
        rand_act = random.random()
        if self.malicious == 0:
            return 0
        elif rand_act < 0.3:
            # TODO 恶意丢包行为
            # Packet.attack_packet_count += 1
            packet.dropped(network.tick)
            self.data['dropped_packets'].append(packet)
            return 1
        elif rand_act < 0.6:
            # TODO 恶意报文传输行为
            nodes = []
            for node in nx.neighbors(network, self):
                nodes.append(node)
            ran_node = random.choice(nodes)
            try:
                Packet.attack_packet_count += 1
                packet.is_infect = 1
                new_path = nx.shortest_path(network, ran_node, packet.destination, weight='Channel')
                packet.recal_path(new_path)
                network.push_into_network(self, packet)
                self.data['relayed_packets'].append(packet)
            except nx.exception.NetworkXNoPath:
                # print('malicious2')
                # print(4, packet)
                packet.dropped(network.tick)
                self.data['dropped_packets'].append(packet)
            return 1
        elif (self.node_type == 3 or self.node_type == 1) and rand_act < 0.9 and network.blockchain:
            # todo: actually check the model  恶意模型上传行为
            supervisors = []
            for node in network.nodes:
                if node.supervisor == 1:
                    supervisors.append(node)
            check_node = random.choice(supervisors)
            # TODO last_model_wrong
            if self.id in check_node.last_model_total:
                check_node.last_model_total[self.id] += 1
            else:
                check_node.last_model_total[self.id] = 1
            if self.id in check_node.last_model_wrong:
                check_node.last_model_wrong[self.id] += 1
            else:
                check_node.last_model_wrong[self.id] = 1

            return 2
        else:
            return 0

    def check_last_node(self, network, last_node, packet):
        # check if last node send the packet to wrong direction

        supervisors = []
        for node in network.nodes:
            if node.supervisor == 1:
                supervisors.append(node)

        check_node = random.choice(supervisors)

        if last_node.id in check_node.last_route_total:
            check_node.last_route_total[last_node.id] += 1
        else:
            check_node.last_route_total[last_node.id] = 1

        # check if train node find the right path
        '''
        if self.name == 'a3cbc-stations':
            selected_action = last_node.lnet.choose_action( last_node.v_wrap(last_node.state.numpy()[None, :]) )
            right_path = nx.shortest_path(network, last_node, packet.destination, weight='Channel') 
            if right_path[1].id != self.id and selected_action == 0:
                if last_node.id in check_node.last_route_wrong:
                    check_node.last_route_wrong[last_node.id] += 1
                else:
                    check_node.last_route_wrong[last_node.id] = 1
        elif last_node.name == 'base-stations':  
        '''
        # TODO last_route_wrong
        if (self.node_type == 3 or self.node_type == 1) and (
                last_node.node_type == 3 or last_node.node_type == 1) and last_node.train != 1:
            right_path = nx.shortest_path(network, last_node, packet.destination, weight='Channel')
            # print(self, last_node, right_path, packet.path_nodes)
            if right_path[1].id != self.id:
                if last_node.id in check_node.last_route_wrong:
                    check_node.last_route_wrong[last_node.id] += 1
                else:
                    check_node.last_route_wrong[last_node.id] = 1

    def run(self, network):
        '''
        '''
        if self.node_type == 0:
            self.transmit(network)
        elif self.node_type != 2:
            self.relay(network)

        self.update_queue(network)
        self.update_data()

    def reset_values(self, network):
        pass

    def update_dest_node_list(self, network, dest_ids=None):
        if not dest_ids:
            max_destination_node_count = 6
            for node in network.nodes:
                if max_destination_node_count == 0:
                    return
                if node.node_type == 2:
                    max_destination_node_count -= 1
                    self.dest_node_list.append(node)

        if len(self.dest_node_list) == 0:
            raise Exception(f'No destinations registered for node {self}')

    def initalize_data(self):
        '''
        Initialize data structure for node.
        '''
        self.data = {'queue_size': [len(self.queue)],
                     'transmitted_packets': [],
                     'relayed_packets': [],
                     'received_packets': [],
                     'trust': []
                     }

    def update_data(self):
        self.data['queue_size'].append(len(self.queue))

    def update_queue(self, network):
        '''
        Push all the packets in wait_queue onto the main
        queue. This is done to give time for packets to propagate
        at every tick, instead of having the packet flow to its
        destination in one tick.
        '''
        self.queue.extend(self.wait_queue)
        self.wait_queue.clear()

    def get_queue_size(self):
        total = 0  # in bytes
        for packet in self.queue:
            total += packet.size
        return total

    def get_pretty_data(self):
        '''
        Create a pretty string representation of the nodes
        data.

        :return pretty_data: String representing the data, for printing.
        '''
        pretty_data = f'Node {self.id}'
        for key in self.data.keys():
            if key == 'queue_size':
                pretty_data += f'\n\t{key}\n\t\t'
                length = self.data[key][-1]
                pretty_data += f'length: {length}'
            else:
                pretty_data += f'\n\t{key}\n\t\t'
                length = len(self.data[key])
                pretty_data += f'length: {length}'

        return pretty_data

    def create_packet(self, network, next_hop=None):
        if not self.dest_node_list:
            self.update_dest_node_list(network)

        next_hop_tries = 0
        if not network[self]:
            return None

        while True:
            if next_hop_tries > 20:
                return None
                # raise Exception(f'Finding path error. Having trouble finding paths for {self}')
            dest = random.choice(self.dest_node_list)

            if next_hop is None:
                try:
                    path = nx.shortest_path(network, self, dest, weight='Channel')
                except nx.exception.NetworkXNoPath:
                    LOGGER.warning(f'No path from {self} -> {dest}, next_hop_tries: {next_hop_tries}')
                    next_hop_tries += 1
                else:
                    break
            else:
                # TODO: This is dangerous because next_hop might not exist.
                try:
                    path = nx.shortest_path(network, next_hop, dest, weight='Channel')
                    path = [self] + path
                except nx.exception.NetworkXNoPath:
                    LOGGER.warning(f'No path {self} -> {dest}, next_hop_tries: {next_hop_tries}')
                    next_hop_tries += 1
                else:
                    break

        # TODO 真正创建packet包的地方
        # the destination from next_hop -- for now assume they can
        packet = Packet(path, network.tick, size=self.packet_size)
        return packet

    def set_name(self, name_of_node):
        self.name = name_of_node

    def __hash__(self):
        return self.id

    def __eq__(self, other):
        return (self.__class__ == other.__class__
                and self.id == other.id)

    def __str__(self):
        if self.node_type == 0:
            t = 'src'
        elif self.node_type == 1:
            t = 'offload'
        elif self.node_type == 2:
            t = 'dest'
        elif self.node_type == 3:
            t = 'base'

        try:
            return f'node_{self.id}_{t}_{self.name}'
        except:
            return f'node_{self.id}_{t}'

    def __repr__(self):
        return f'(Node id:{self.id},t:{self.node_type})'


class MovingNode(Node):
    def __init__(self, node_type, step_value, mobility_model, dh_parameters):
        '''
        Defines methods and info on moving nodes. Specifically, it uses
        a inputted mobility model generator function to calculate the
        nodes' position in meters.

        :param mobility_model: generator that calculates the next (x, y, z)
                                position of node.
        '''
        super().__init__(node_type, step_value, dh_parameters)
        self.position = (0, 0, 0)  # x, y, z  METERS
        self.mobility_model = mobility_model
        self.is_moving = False
        self.is_mobility_object_set = False

    def initalize_data(self):
        super().initalize_data()
        self.data.update({'position_list': []})

    def update_data(self):
        super().update_data()
        self.data['position_list'].append(self.position)

    def run(self, network):
        # TODO run
        # print(self.node_type)
        if self.node_type == 0:
            self.transmit(network)
        elif self.node_type != 2:
            self.relay(network)
        # print("ok")
        self.move(network)
        self.update_queue(network)
        self.update_data()

    def move(self, network):
        if not self.is_mobility_object_set:
            self._update_mobility_object(network)
        if self.is_moving:
            try:
                x, y, z = self.mobility_object.get_next_position()
            except:
                raise
            else:
                self.position = (x, y, z)

    def _update_mobility_object(self, network):
        try:
            self.mobility_object = self.mobility_model(network, self)
        except TypeError:
            self.is_mobility_object_set = True
            self.is_moving = False
        else:
            self.is_mobility_object_set = True
            self.is_moving = True


class VaryingTransmitNode(MovingNode):
    def __init__(self, node_type, step_value, mobility_model, packet_size, gen_rate, dh_parameters):
        super().__init__(node_type, step_value, mobility_model, dh_parameters)
        self.is_generating = False
        self.next_gen_time = 0

        self.neighbor = None
        self.packet_size = packet_size
        self.gen_rate = gen_rate
        if self.node_type == 0:
            if not isinstance(gen_rate, int):
                raise TypeError(f'Invalid type for Node.gen_rate, {gen_rate}: {type(gen_rate)}')
        self.neighor_counter_updated = False
        self.total_generated_bytes = 0

        self._leftover_packets = None

    def _generate(self, network):
        '''
        Generate the number of packets (and subsequently number of ticks) to be sent
        later in time.
        '''
        # TODO 生成packet包
        if network.tick > self.next_gen_time:
            number_of_packets = np.random.normal(self.gen_rate, scale=self.gen_rate / 4) / self.packet_size
            # gen_rate = np.random.normal(self.gen_rate)
            # number_of_packets = self.gen_rate / self.packet_size
            if number_of_packets < 1:
                self._leftover_packets = number_of_packets
            else:
                if self._leftover_packets is None:
                    self._leftover_packets = number_of_packets - int(number_of_packets)
                else:
                    number_of_packets += self._leftover_packets
                    self._leftover_packets = number_of_packets - int(number_of_packets)

                number_of_packets = int(round(number_of_packets))

                temp_generated_bytes = 0
                if not network[self]:
                    self._leftover_packets += number_of_packets
                for _ in range(number_of_packets):
                    fresh_packet = self.create_packet(network)
                    if fresh_packet is not None:
                        temp_generated_bytes += fresh_packet.size
                        self.queue.append(fresh_packet)
                self.total_generated_bytes += temp_generated_bytes

            self.next_gen_time += 1 / network.step_value

    def _transmit(self, network):
        try:
            packet = self.queue.pop()
        except IndexError:
            pass
        else:
            if not self.neighbor_edge_list_updated:
                self.update_neighbor_edge_list(network)
            kind = self.malicious_action(network, packet)
            if kind == 1:
                return
            self.handle_packet_jiami(packet, packet.next_node)
            network.push_into_network(self, packet)
            self.data['transmitted_packets'].append(packet)

    # TODO: Consider different bandwidths
    def transmit(self, network):
        # TODO transmit
        if not self.neighor_counter_updated:
            self.update_neighbor_counter(network)
        self._generate(network)
        self._transmit(network)

    def update_neighbor_counter(self, network):
        self.neighor_counter_updated = True
        try:
            self.neighbor = (n for n in itertools.cycle(nx.neighbors(network, self)))
        except:
            raise

    def reset_values(self):
        self.neighbor_counter_updated = False


# TODO: Documentation!!!!!!!!
class VaryingRelayNode(VaryingTransmitNode):
    def __init__(self, node_type, step_value, mobility_model, packet_size, gen_rate, dh_parameters):
        super().__init__(node_type, step_value, mobility_model, packet_size, gen_rate, dh_parameters)

        self.neighbor_edge_list_updated = False

    def relay(self, network):
        # TODO relay
        LOGGER.debug(f"Relaying from this node {self}")
        # print("r")
        if not self.neighbor_edge_list_updated:
            self.update_neighbor_edge_list(network)

        new_queue = []
        for packet in self.queue:

            if not self.handle_packet_jiemi(network, packet):
                continue

            if packet.next_node in self.next_ok_tick_for and network.tick < self.next_ok_tick_for[packet.next_node]:
                # self.handle_packet_jiami(packet, packet.next_node)
                new_queue.append(packet)
                continue

            kind = self.malicious_action(network, packet)  # TODO 含恶意节点操作
            if kind == 1:
                continue
            self.handle_packet_jiami(packet, packet.next_node)
            network.push_into_network(self, packet)
            self.data['relayed_packets'].append(packet)
        self.queue = new_queue

    def update_neighbor_edge_list(self, network):
        self.edge_tick_val_for = {e[1]: e[2]['TickValue'] for e in network.edges.data() if e[0] is self}
        self.neighbor_edge_list_updated = True

    def reset_values(self, network):
        self.update_neighbor_edge_list(network)


class RestrictedNode(VaryingRelayNode):
    '''
    Node object that has `restrictions` imposed onto it, such as max buffer size.
    '''

    def __init__(self, node_type, step_value, mobility_model, packet_size, gen_rate, max_buffer_size, dh_parameters):
        '''
        :param max_buffer_size: Maximum number of Bytes (!) allowed in device buffer (queue).
        '''
        super().__init__(node_type, step_value, mobility_model, packet_size, gen_rate, dh_parameters)
        self.max_buffer_size = max_buffer_size

    def initalize_data(self):
        super().initalize_data()
        self.data.update({'dropped_packets': []})
        self.data.update({'arrived_packets': []})

    def update_queue(self, network):
        current_queue_size = self.get_queue_size()
        while (current_queue_size < self.max_buffer_size):
            if len(self.wait_queue) <= 0:
                break
            packet = self.wait_queue.pop()
            current_queue_size += packet.size
            self.queue.append(packet)

        if len(self.wait_queue) > 0:
            # TODO update_queue里面的因节点缓存满了而丢掉的包
            network.dropped_count_total += len(self.wait_queue)
            for packet in self.wait_queue:
                # print('queue full', self.name, self.id, self.position)
                # print(5, packet)
                packet.dropped(network.tick)
                self.data['dropped_packets'].append(packet)
            self.wait_queue.clear()


class RestrictedMovingNode(MovingNode):
    '''
    Node object that has `restrictions` imposed onto it, such as max buffer size.
    '''

    def __init__(self, node_type, step_value, mobility_model, max_buffer_size, dh_parameters):
        '''
        :param max_buffer_size: Maximum number of Bytes (!) allowed in device buffer (queue).
        '''
        super().__init__(node_type, step_value, mobility_model, dh_parameters)
        self.max_buffer_size = max_buffer_size

    def initalize_data(self):
        super().initalize_data()
        self.data.update({'dropped_packets': []})

    def update_queue(self, network):
        current_queue_size = self.get_queue_size()
        while (current_queue_size < self.max_buffer_size):
            if len(self.wait_queue) <= 0:
                break
            packet = self.wait_queue.pop()
            current_queue_size += packet.size
            self.queue.append(packet)

        if len(self.wait_queue) > 0:
            for packet in self.wait_queue:
                # print('queue full', self.name, self.id, self.position)
                # print(6, packet)
                packet.dropped(network.tick)
                self.data['dropped_packets'].append(packet)
            self.wait_queue.clear()
