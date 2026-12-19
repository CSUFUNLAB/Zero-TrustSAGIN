'''
This module contains the core Network class, which collects a list of objects
and creates a NetworkX object representation of the network. The main method of
the Network class loops through all network objects and calls their run() method.

Additionally, the Network class collects and holds a "NetworkData" object, which
contains all the metadata of the Network.
'''

__author__ = 'Hans Hofner'

import itertools
import logging
import random
import time
import csv
import os
from copy import copy
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from tqdm import tqdm  # Progress Bar

from pypoc.plot_topology import plot_network_graph
from pypoc.edgehandler import EdgeHandler
from pypoc.topology import Topology
from pypoc.topology import distance
from pypoc.node import Packet, Node, VaryingTransmitNode, VaryingRelayNode, MovingNode, RestrictedNode
from pypoc.qnode import QNode

logging.basicConfig(level=logging.ERROR)
LOGGER = logging.getLogger(__name__)


class NetworkData:
    def __init__(self):
        """
        Initialize data dictionary that is never to be accessed directly. Naming convention is
        to append either "_list" or "_value" to data key.
        """
        self.title = ''
        self.author = ''
        self.data = {}

        # List of total network throughput value, per time.
        self.data['throughput_list'] = []

        # List of generated packets by any node, per time.
        self.data['generated_packet_list'] = []

        # Current total network throughput value.
        self.data['throughput_value'] = 0

        # Current step value for one `tick`
        self.data['step_value'] = 0

        # Current value of total generated packets.
        self.data['generated_packet_count_value'] = 0

        # Current value of total bytes sent
        self.data['total_byte_count_value'] = 0

        # Value of start time of data run
        self.data['start_time_value'] = 0

        # Value of end time of data run
        self.data['end_time_value'] = 0

        self.data['drop_rate_list'] = []
        self.data['drop_rate_value'] = 0

        self.data['packet_avg_delay'] = 0

        self.data['src_node_count'] = 0

        self.data['node_count_list'] = []

        self.data['intercept_attack_packet_rate_list'] = []

    def data_save_to_file(self, network, filename=None, data_filepath=None, config_file=None):
        '''
        Save all metadata to file, as well as all nodes data.
        :param network: PyPocNetwork object
        :return None:
        '''
        if filename is None:
            filename = f'{self.title}_{self.data["start_time_value"].strftime("%d%b%y_%H_%M_%S")}.csv'

        if data_filepath is None:
            data_filepath = filename

        with open(data_filepath, mode='w') as csvfile:
            writer = csv.writer(csvfile, dialect='excel')
            writer.writerow(['title', self.title])
            writer.writerow(['author', self.author])
            for key in self.data.keys():
                if isinstance(self.data[key], list):
                    writer.writerow([key] + self.data[key])
                else:
                    writer.writerow([key] + [self.data[key]])


class Trust:
    def __init__(self):
        self.others_send = 0
        self.others_receive = 0
        self.accuracy = 1
        self.check_route_total = 1
        self.check_route_wrong = 0
        self.check_model_total = 1
        self.check_model_wrong = 0
        self.check_falsify_data_total = 1
        self.check_falsify_data_wrong = 0
        self.check_fail_validate_total = 1
        self.check_fail_validate_wrong = 0


class PyPocNetwork(nx.DiGraph):
    '''
    PyPocNetwork object that manages
    '''
    dropped_count_total = 0

    def __init__(self, incoming_graph_data=None):
        super().__init__(incoming_graph_data)
        self.blockchain_buffer_size = 7  # TODO 区块链(network)最大处理能力
        self.blockchain_buffer_cur = 0
        self.node_public_key = {}
        self.rota_dict = {}
        self.node_id_dict = {}

    def initialize(self, configuration):
        self.meta = NetworkData()  # for a fun naming thing; ie self.meta.data hehe

        self.packet_size = configuration['global']['packet-size']
        self.initialize_step_values()

        self.initialize_trust()

        self.meta.title = configuration['title']
        self.meta.author = configuration['author']

        self.meta.area = (configuration['area']['width'], configuration['area']['height'])

        self.edge_handler = EdgeHandler(configuration)

        self.wanting_states = []
        self.travel_packet = []  # the packet on the circuit

    def initialize_trust(self):
        '''
        This method initialize trust of each node
        '''
        self.nodes_trust = {}  # the trust of the nodes in network
        self.blockchain = 0  # use blockchain to detection malicious node

        for node in self.nodes:
            # if node.name == "dfl-a3cbc-stations":
            if node.node_type == 1 or node.node_type == 3:
                self.blockchain = 1
            self.nodes_trust[node.id] = Trust()

    def initialize_step_values(self):
        '''
        This method defines the step value for the
        network based on bandwidth and packet size, and then
        updates the value for all nodes.
        '''
        highest_bandwidth = None
        for edge in self.edges.data():
            try:
                bandwidth = edge[2]['Bandwidth']
            except KeyError:
                LOGGER.error(f'Could not find Bandwidth edge attribute for edge {edge}')
            else:
                if highest_bandwidth is None:
                    highest_bandwidth = edge[2]['Bandwidth']
                elif edge[2]['Bandwidth'] > highest_bandwidth:
                    highest_bandwidth = edge[2]['Bandwidth']

                # print(f'Setting Tick Value for edge {edge}')
                # print(f'Previous: {edge[2]["TickValue"]}')
                # Set the edges bandwidth value
                edge[2]['TickValue'] = self.packet_size / edge[2]['Bandwidth']
                # input(f'After: {edge[2]["TickValue"]}')

        self.step_value = self.packet_size / highest_bandwidth
        for node in self.nodes:
            node.step_value = self.step_value

        self.meta.data['step_value'] = self.step_value

    def update_throughput(self):
        try:
            # overall_throughput = (self.meta.data['total_byte_count_value'] / self.tick)
            overall_throughput = (self.meta.data['total_byte_count_value'] / (self.tick * self.meta.data['step_value']))
            self.meta.data['throughput_list'].append(overall_throughput)
            self.meta.data['throughput_value'] = overall_throughput
        except:
            raise

    def update_drop_rate(self):
        if Packet.dropped_count and Packet.arrived_count:
            overall_drop_rate = Packet.dropped_count / (Packet.arrived_count + Packet.dropped_count)
        else:
            overall_drop_rate = 0
        self.meta.data['drop_rate_list'].append(overall_drop_rate)
        self.meta.data['drop_rate_value'] = overall_drop_rate

    def update_intercept_attack_packet(self):
        if Packet.infect_attack_packet_count and Packet.attack_packet_count:
            self.meta.data['intercept_attack_packet_rate_list'].append(
                1 - Packet.infect_attack_packet_count / Packet.attack_packet_count)
        else:
            self.meta.data['intercept_attack_packet_rate_list'].append(0)

    def get(self, key, node1, node2):
        return self[node1][node2][str(key)]

    def update_byte_count(self, packet):
        self.meta.data['total_byte_count_value'] += packet.size

    def reset(self):
        Packet.reset()

    def get_count_of(self, type_of_node):
        count = 0
        for node in self.nodes:
            if node.node_type == type_of_node:
                count += 1
        return count

    def get_sat_node(self):
        sat_nodes = []
        for node in self.nodes:
            if node.name == 'geo-satellites':
                sat_nodes.append(node)

        return random.choice(sat_nodes)

    def collect_node_data(self):
        '''
        Collect all node data populating it into self.meta.data dictionary.
        '''
        print('Collecting node data...')
        src_count = 0
        for node in self.nodes:
            if node.node_type == 0:
                src_count += 1
            if node.node_type == 3 or node.node_type == 1:
                print(
                    f'{node.name}, id={node.id}, train = {node.train}, malicious = {node.malicious}, cal_trust={node.cal_trust(self.nodes_trust):18.16f},dropped_packets={len(node.data["dropped_packets"])}, {node.position}')
            # if node.node_type == 1:
            #     print(
            #         f'{node.name}, id={node.id}, dropped_packets={len(node.data["dropped_packets"])}, {node.position}')
            for key in node.data.keys():
                self.meta.data[f'{node}_{key}'] = node.data[key]
        self.meta.data["src_node_count"] = src_count
        print("src node count", src_count)

    def collect_packet_delay(self):
        num = 0
        count = 0
        packet_avg_delay = 0
        drop_rate = self.meta.data['drop_rate_value']
        for node in self.nodes:
            for packet in node.data["arrived_packets"]:
                packet_avg_delay += packet.died_tick - packet.born_tick
                if (packet.died_tick - packet.born_tick) > 80:
                    count += 1
                    # print(count, packet.id, packet.died_tick - packet.born_tick)
                # print(packet.died_tick, packet.born_tick, self.step_value, packet_avg_delay)
                num += 1
        try:
            packet_avg_delay_tmp = packet_avg_delay / num
            for node in self.nodes:
                for packet in node.data["dropped_packets"]:
                    packet_avg_delay += (packet.died_tick - packet.born_tick) \
                                        + packet_avg_delay_tmp * (1 + (pow(drop_rate, 13) - 1) / (drop_rate - 1))
                    num += 1
            self.meta.data["packet_avg_delay"] = packet_avg_delay * self.step_value / num
            # print(packet_avg_delay, num, self.step_value, packet_avg_delay)
        except:
            print("No packet arrived!")

    def collect_packet_data(self):
        '''
        Iterate through all packets (dropped ones, too) and collect their data into file.
        '''
        # In theory, there should be no double reference to the same packet...
        for node in self.nodes:
            for dropped_packet in node.data['dropped_packets']:
                self.meta.data[f'{dropped_packet}_path'] = dropped_packet.path_nodes['past']
                self.meta.data[f'{dropped_packet}_born_tick'] = dropped_packet.born_tick
                self.meta.data[f'{dropped_packet}_died_tick'] = dropped_packet.died_tick
            if node.node_type == 2:
                for packet in node.queue:
                    # Path taken by Packet
                    self.meta.data[f'{packet}_path'] = packet.path_nodes['past']
                    self.meta.data[f'{packet}_born_tick'] = packet.born_tick
                    self.meta.data[f'{packet}_died_tick'] = packet.died_tick

        self.meta.data['packet_drop_value'] = Packet.dropped_count
        self.meta.data['packet_arrive_value'] = Packet.arrived_count
        self.meta.data['packet_generated_value'] = Packet.generated_count

    def push_into_network(self, send_node, packet):
        try:
            packet.next_ok_tick = self.tick + send_node.edge_tick_val_for[packet.next_node] / self.step_value

            send_node.next_ok_tick_for[packet.next_node] = packet.next_ok_tick
            self.travel_packet.append(packet)
        except:
            # print(1, packet)
            packet.dropped(self.tick)
            send_node.data['dropped_packets'].append(packet)

    def update_packet_receive(self):
        unarrival = []
        for packet in self.travel_packet:
            if self.tick >= packet.next_ok_tick:
                packet.next_node.receive(packet.last_node, self, packet)
            else:
                unarrival.append(packet)
        self.travel_packet = unarrival

    def collect_node_count(self):
        self.meta.data['node_count_list'].append(len(self.nodes))

    # TODO: This needs to be addressed...perhaps in EdgeHandler?
    def update_channel_loads(self):
        for edge in self.edges:
            n1, n2 = edge
            self[n1][n2]['Channel'] = len(n1.queue) + len(n2.queue)

    def request_state(self, node, memory_set):
        '''
        This adds the node to the "please record the state for this memory set  " list.
        '''
        if self.wanting_states:
            if node in self.wanting_states:
                self.wanting_states[node].append(memory_set)
            else:
                self.wanting_states[node] = [memory_set]
        else:
            self.wanting_states = {node: [memory_set]}

    def _record_states(self):
        if not self.wanting_states:
            pass
        else:
            for node in self.wanting_states:
                # First get the state of the node
                node_state = node.get_state(self)
                # Then record the state at every memory_set
                for memory_set in self.wanting_states[node]:
                    memory_set['next_state'] = node_state

        self.wanting_states.clear()

    def preview(self):
        LOGGER.debug("Running network with these parameters")
        LOGGER.debug(f"Node count: {len(self.nodes)}")
        for node in self.nodes:
            LOGGER.debug(f'Node: {node} -- Type:{type(node)}')

        time.sleep(5)

    ##### Use consensus of blockchain to caculate node data

    def cal_packet_accuracy(self):
        # TODO 节点安全评估 - 恶意丢包行为统计
        for node in self.nodes:
            for id in node.send_num:
                self.nodes_trust[id].others_send += node.send_num[id]
            for id in node.receive_num:
                self.nodes_trust[id].others_receive += node.receive_num[id]

        for node in self.nodes:
            if node.node_type == 3 or node.node_type == 1:
                acc = self.nodes_trust[node.id].others_receive / self.nodes_trust[node.id].others_send \
                    if self.nodes_trust[node.id].others_send != 0 else 1
                full = len(node.queue) / node.max_buffer_size
                self.nodes_trust[node.id].accuracy = acc
                if full < 0.7:
                    self.nodes_trust[node.id].accuracy = acc
                else:
                    self.nodes_trust[node.id].accuracy = 1

    def cal_route_wrong(self):
        # TODO 节点安全评估 - 恶意报文传输行为统计
        for node in self.nodes:
            if node.supervisor == 1:
                for id in node.last_route_total:
                    self.nodes_trust[id].check_route_total += node.last_route_total[id]
                for id in node.last_route_wrong:
                    self.nodes_trust[id].check_route_wrong += node.last_route_wrong[id]

    def cal_model_wrong(self):
        # TODO 节点安全评估 - 恶意模型上传行为统计
        for node in self.nodes:
            if node.supervisor == 1:
                for id in node.last_model_total:
                    self.nodes_trust[id].check_model_total += node.last_model_total[id]
                for id in node.last_model_wrong:
                    self.nodes_trust[id].check_model_wrong += node.last_model_wrong[id]

    def cal_falsify_data_wrong(self):
        # TODO 篡改数据行为
        for node in self.nodes:
            if node.supervisor == 1:
                for id in node.last_falsify_data_total:
                    self.nodes_trust[id].check_falsify_data_total += node.last_falsify_data_total[id]
                for id in node.last_falsify_data_wrong:
                    self.nodes_trust[id].check_falsify_data_wrong += node.last_falsify_data_wrong[id]

    def cal_fail_validate_wrong(self):
        # TODO 发送节点认证校验失败（伪装行为）
        for node in self.nodes:
            if node.supervisor == 1:
                for id in node.last_fail_validate_total:
                    self.nodes_trust[id].check_fail_validate_total += node.last_fail_validate_total[id]
                for id in node.last_fail_validate_wrong:
                    self.nodes_trust[id].check_fail_validate_wrong += node.last_fail_validate_wrong[id]

    def choose_training_node(self):
        # TODO 节点选择机制 实际是Top-k，论文里是有安全阈值
        tmp_node_id_dict = {}
        train_num_dict = {}
        for node in self.nodes:
            if node.node_type == 1 or node.node_type == 3:
                trust_val = node.cal_trust(self.nodes_trust)

                if 'leo-satellites' in node.name or 'geo-satellites' in node.name:
                    if 'satellites' not in tmp_node_id_dict:
                        tmp_node_id_dict['satellites'] = []
                    tmp_node_id_dict['satellites'].append([trust_val, node])
                else:
                    if node.name not in tmp_node_id_dict:
                        tmp_node_id_dict[node.name] = []
                    tmp_node_id_dict[node.name].append([trust_val, node])

                if node.train == 1:
                    node.train = 0
                    if 'leo-satellites' in node.name or 'geo-satellites' in node.name:
                        if 'satellites' not in train_num_dict:
                            train_num_dict['satellites'] = 0
                        train_num_dict['satellites'] += 1
                    else:
                        if node.name not in train_num_dict:
                            train_num_dict[node.name] = 0
                        train_num_dict[node.name] += 1

        def takeSecond(elem):
            return elem[0]

        Node.count_dict = {}  # 将dict_id清零

        for key in tmp_node_id_dict.keys():
            if key in self.node_id_dict:
                self.node_id_dict[key] = {}
            else:
                LOGGER.error("top-k节点选择机制这里的训练节点key不对")
                return
            trust = tmp_node_id_dict.get(key)
            trust.sort(key=takeSecond, reverse=True)
            for i in range(train_num_dict.get(key)):
                trust[i][1].set_train()
                # 重新生成dict_id
                if 'leo-satellites' in trust[i][1].name or 'geo-satellites' in trust[i][1].name:
                    trust[i][1].set_dict_id('satellites')
                    self.node_id_dict['satellites'][trust[i][1].dict_id] = trust[i][1]
                else:
                    trust[i][1].set_dict_id(trust[i][1].name)
                    self.node_id_dict[trust[i][1].name][trust[i][1].dict_id] = trust[i][1]

    def transfer_update_clients(self):
        # 每一层节点 leo geo uav ...
        for level_key in self.node_id_dict.keys():
            node_dict = self.node_id_dict[level_key]
            rota = self.rota_dict[level_key]
            for id_key in node_dict.keys():
                client_node = node_dict[id_key]
                source = (client_node.dict_id - rota[self.tick % len(rota)]) % len(node_dict)
                dest = (client_node.dict_id + rota[self.tick % len(rota)]) % len(node_dict)
                source_node = node_dict[source]
                dest_node = node_dict[dest]
                new_proxy_weights = source_node.data['client_param']
                dest_node.data['client_param'] = client_node.client.proxy_model.state_dict()
                client_node.client.proxy_model.load_state_dict(new_proxy_weights)

    def update_no_train_node(self):
        def takeSecond(elem):
            return elem[0]

        for key in self.rota_dict.keys():
            # update_tk = len(self.rota_dict[key])  # 表示DFL已经完成所有参数共享
            # if self.tick % update_tk == 0:
            tmp = []
            for node_new_1 in self.node_id_dict[key].values():
                if node_new_1.train == 1:
                    trust_val = node_new_1.cal_trust(self.nodes_trust)
                    tmp.append([trust_val, node_new_1])
            tmp.sort(key=takeSecond, reverse=True)
            node_new = tmp[0][1]  # 选择信用值最大的训练节点
            if node_new is not None:
                node_name = 'satellites' if 'leo-satellites' in node_new.name or 'geo-satellites' in node_new.name else node_new.name
                for node in self.nodes:
                    if node_name in node.name and (node.node_type == 1 or node.node_type == 3) and node.train == 0:
                        node.client.proxy_model.load_state_dict(node_new.client.proxy_model.state_dict())
                        node.data['client_param'] = node.client.proxy_model.state_dict()

    ###################################################################################################
    # TODO Main Loop
    ###################################################################################################
    def run_main_loop(self, minutes, **kwargs):
        self.preview()
        seconds = minutes * 60
        ticks = int(seconds / self.step_value)
        # answer = input(f'Please confirm run. {ticks} ticks, ok? ([y]/n) ')
        # if answer == 'n':
        #    print('Did not run'); return
        self.meta.data['start_time_value'] = datetime.now()
        LOGGER.debug(f'~~~~ Running {self.meta.title} for {ticks} time steps ~~~~')
        interval = 0

        for self.tick in tqdm(range(1, ticks + 1)):
            if 'filename' in kwargs.keys():
                simulation_filename = kwargs['filename']
                graph_filename = f'{simulation_filename[:-4]}_{self.tick}of{ticks}.png'

            # if interval % 60 == 0:
            # plot_network_graph(self, graph_filename)
            self.collect_node_count()
            # print(f'\n~~~~ TIME {self.tick} ~~~~\n')
            for node in self.nodes:
                # print(f'---->: {node} :<----') 创建包的过程在这里面
                node.run(self)

            if self.blockchain_buffer_cur == self.blockchain_buffer_size:
                self.blockchain_buffer_cur = 0

            self.transfer_update_clients()  # 传递更新DFL
            self.update_no_train_node()

            self.update_packet_receive()
            self.update_channel_loads()
            self.update_throughput()
            self.update_drop_rate()
            self.update_intercept_attack_packet()

            self.edge_handler.handle_edges(self)
            self._record_states()
            interval += 1

            if interval % 5 == 0 and self.blockchain:  # generate block 节点安全评估-恶意丢包行为统计
                self.cal_packet_accuracy()

            if interval % 10 == 0 and self.blockchain:  # generate block 节点安全评估-恶意报文传输行为统计
                self.cal_route_wrong()

            if interval % 10 == 0 and self.blockchain:  # generate block 节点安全评估-恶意模型上传行为统计
                self.cal_model_wrong()

            if interval % 10 == 0 and self.blockchain:  # generate block 节点安全评估-篡改数据行为统计
                self.cal_falsify_data_wrong()

            if interval % 10 == 0 and self.blockchain:  # generate block 节点安全评估-发送节点认证校验失败（伪装行为）统计
                self.cal_fail_validate_wrong()

            if interval % 30 == 0 and self.blockchain:  # generate block 节点选择机制
                self.choose_training_node()

                # print(f'Tick {self.tick}')
            # for edge in self.edges.data():
            #     print(edge)
            # input(',...')
            # print(f'DROPPED SUM: {Packet.dropped_count}\tPACKET  SUM: {Packet.dropped_count + Packet.arrived_count}')
            # count_ = (Packet.dropped_count + Packet.arrived_count)
            # if count_ == 0:
            #     print('PACKET LOSS RATE: 0')
            # else:
            #     drop_ratess = Packet.dropped_count / count_
            #     if int(drop_ratess) == 1:
            #         pass
            #     print(f'\tPACKET LOSS RATE: {drop_ratess}')

        self.collect_packet_delay()
        # Postprocessing methods here #
        self.meta.data['end_time_value'] = datetime.now()
        self.collect_node_data()
        self.collect_packet_data()
        self.meta.data_save_to_file(self, simulation_filename)

        print(f'########### FINISH ###########')
        print(f"\tdropped_count_total:{self.dropped_count_total}")
        print(f'\tGENERATED PACKETS: {Packet.generated_count}')
        print(f'\tARRIVED PACKETS: {Packet.arrived_count}')
        print(f'\tDROPPED PACKETS: {Packet.dropped_count}')
        print(f'\tPACKET LOSS RATE: {Packet.dropped_count / (Packet.dropped_count + Packet.arrived_count)}')
        print(f'\tAVERAGE DELAY: {self.meta.data["packet_avg_delay"]}')
        print(f'\tTIME DIFFERENCE: {self.meta.data["end_time_value"] - self.meta.data["start_time_value"]}')
        print(f'\tOVERALL THROUGHPUT: {self.meta.data["throughput_value"] / 1e3} KBps')

    ###################################################################################################
    # Main Interface Method ###########################################################################
    ###################################################################################################
    def run_network_with(self, configuration, **kwargs):
        '''
        #TODO: run_network_with
        :return: None
        '''

        # Get edge structure
        new = Topology(configuration)
        self.add_edges_from(new.topology)
        self.node_id_dict = new.get_node_id_dict()
        # self.node_public_key = new.get_node_public_key()
        # init rota array
        for level_key in self.node_id_dict.keys():
            n = len(self.node_id_dict[level_key])
            if n == 1:
                continue
            else:
                self.rota_dict[level_key] = [2 ** i for i in range(int(np.log2(n - 1)) + 1)]

        self.initialize(configuration)
        # Get minutes
        minutes = configuration['global']['minutes']
        try:
            self.run_main_loop(minutes, **kwargs)
        except KeyboardInterrupt:
            if 'filename' in kwargs.keys():
                simulation_filename = kwargs['filename']
            # Postprocessing methods here #
            self.meta.data['end_time_value'] = datetime.now()
            self.collect_node_data()
            self.collect_packet_data()
            self.meta.data_save_to_file(self, simulation_filename)

            print(f'########### FINISH ###########')
            print(f"\tdropped_count_total:{self.dropped_count_total}")
            print(f'\tGENERATED PACKETS: {Packet.generated_count}')
            print(f'\tARRIVED PACKETS: {Packet.arrived_count}')
            print(f'\tDROPPED PACKETS: {Packet.dropped_count}')
            print(f'\tPACKET LOSS RATE: {Packet.dropped_count / (Packet.dropped_count + Packet.arrived_count)}')
            print(f'\tAVERAGE DELAY: {self.meta.data["packet_avg_delay"]}')
            print(f'\tTIME DIFFERENCE: {self.meta.data["end_time_value"] - self.meta.data["start_time_value"]}')
            print(f'\tOVERALL THROUGHPUT: {self.meta.data["throughput_value"] / 1e3} KBps')


if __name__ == '__main__':
    print('Herein lies the Network class...')
