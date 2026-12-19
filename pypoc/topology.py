'''
This module provides a class and methods to build the users desired topology.
The class is populated by reading the configuration file `setup.toml`.
'''
import hashlib
import logging
import numpy as np
import toml
import random

# from cryptography.hazmat.primitives import serialization

from pypoc.DFLA3CBCnode import DFLA3CBCNode
from pypoc.node import (Packet, Node, VaryingTransmitNode,
                        VaryingRelayNode, MovingNode, RestrictedNode)
from pypoc.qnode import QNode
from pypoc.A3Cnode import A3CNode
from pypoc.A3CBCnode import A3CBCNode
from pypoc.SACnode import SACNode
from pypoc.mobility import MobilityEnum
from cryptography.hazmat.primitives.asymmetric import dh
from cryptography.hazmat.backends import default_backend

# seed = 62
np.random.seed(35)  # Randomizes UE positions

logging.basicConfig(level=logging.DEBUG)
LOGGER = logging.getLogger(__name__)


def distance(node1, node2):
    a = np.array(node1.position)
    b = np.array(node2.position)
    return np.linalg.norm(a - b)


def is_distance_ok(node, node2):
    src_dest = ["src-nodes", "dest-nodes"]
    satellites = ["geo-satellites", "leo-satellites"]
    base_stations = ["q-stations", "a3c-stations", "a3cbc-stations", "dfl-a3cbc-stations", "base-stations"]
    if node.name in satellites and node2.name in satellites:
        return True
    if (node.name == 'uav-base-stations' and node2.name in satellites) or \
            (node2.name == 'uav-base-stations' and node.name in satellites):
        return True
    if (node.name in base_stations and node2.name in satellites) or \
            (node2.name in base_stations and node.name in satellites):
        return True
    if (node.name in base_stations and node2.name == 'uav-base-stations') or \
            (node2.name in base_stations and node.name == 'uav-base-stations'):
        if distance(node, node2) <= 30:
            # print(node.name, node.id, node.position, node2.name, node2.id, node2.position )
            return True
    if node.name in base_stations and node2.name in base_stations:
        if distance(node, node2) <= 60:
            # print(node.name, node.id, node.position, node2.name, node2.id, node2.position )
            return True
    if node.name == 'uav-base-stations' and node2.name == 'uav-base-stations':
        if distance(node, node2) <= 30:
            # print(node.name, node.id, node.position, node2.name, node2.id, node2.position )
            return True
    if (node.name in base_stations and node2.name in src_dest) or \
            (node2.name in base_stations and node.name in src_dest):
        if distance(node, node2) <= 30:
            # print(node.name, node.id, node.position, node2.name, node2.id, node2.position )
            return True
    if (node.name == 'uav-base-stations' and node2.name == 'dest-nodes') or \
            (node2.name == 'uav-base-stations' and node.name == 'dest-nodes'):
        if distance(node, node2) <= 30:
            # print(node.name, node.id, node.position, node2.name, node2.id, node2.position )
            return True

    return False


class Topology:
    def __init__(self, configuration):
        self.node_id_dict = {}

        def initial_train(train_node_name):
            malicious = configuration['nodes'][train_node_name]['malicious']
            train = configuration['nodes'][train_node_name]['train']
            supervisor = configuration['nodes'][train_node_name]['supervisor']
            all_sations = self.node_dict[train_node_name]
            train_nodes = []

            if isinstance(malicious, int):
                for mali_node in random.sample(all_sations, malicious):
                    mali_node.malicious = 1
            elif isinstance(malicious, list):
                for mali_node in all_sations:
                    if mali_node.id in malicious:
                        mali_node.malicious = 1

            # for train node
            if 'leo-satellites' in train_node_name or 'geo-satellites' in train_node_name:
                if 'satellites' not in self.node_id_dict:
                    self.node_id_dict['satellites'] = {}
            else:
                if train_node_name not in self.node_id_dict:
                    self.node_id_dict[train_node_name] = {}

            if isinstance(train, int):
                for train_node in random.sample(all_sations, train):
                    train_node.train = 1
                    train_nodes.append(train_node)
                    if 'leo-satellites' in train_node_name or 'geo-satellites' in train_node_name:
                        train_node.set_dict_id('satellites')
                        self.node_id_dict['satellites'][train_node.dict_id] = train_node
                    else:
                        train_node.set_dict_id(train_node_name)
                        self.node_id_dict[train_node_name][train_node.dict_id] = train_node
            elif isinstance(train, list):
                for train_node in all_sations:
                    if train_node.id in train:
                        train_node.train = 1
                        train_nodes.append(train_node)
                        if 'leo-satellites' in train_node_name or 'geo-satellites' in train_node_name:
                            train_node.set_dict_id('satellites')
                            self.node_id_dict['satellites'][train_node.dict_id] = train_node
                        else:
                            train_node.set_dict_id(train_node_name)
                            self.node_id_dict[train_node_name][train_node.dict_id] = train_node

            if isinstance(supervisor, int):
                for train_node in random.sample(train_nodes, supervisor):
                    train_node.supervisor = 1
            elif isinstance(supervisor, list):
                for train_node in train_nodes:
                    if train_node.id in supervisor:
                        train_node.supervisor = 1

        LOGGER.debug(f"Topology with configuration: {configuration}")
        LOGGER.debug('Initializing topology configuration...')
        packet_size = configuration['global']['packet-size']
        area = (configuration['area']['width'], configuration['area']['height'])

        self.node_dict = {}  # Dict of TYPE of Nodes (src-node, etc)
        # self.node_public_key = {}
        LOGGER.debug('Creating node objects at topology class...')
        dh_parameters = dh.generate_parameters(generator=2, key_size=512, backend=default_backend())
        for node in configuration['nodes'].keys():
            self.node_dict[node] = []  # Make an entry for different type of node
            node_type = configuration['nodes'][node]['type']
            count = configuration['nodes'][node]['count']
            position = configuration['nodes'][node]['position']
            # print(f'Fetching mobility model for {node}')
            movement = MobilityEnum.get_movement(configuration['nodes'][node]['movement'])
            parameters = configuration['nodes'][node]['params']

            # Create nodes
            for c in range(count):
                if node == 'q-stations':
                    LOGGER.debug(f'node_type:{node_type}')
                    new_node = QNode(node_type=node_type,
                                     step_value=0,
                                     mobility_model=movement,
                                     packet_size=packet_size,
                                     gen_rate=parameters['generation-rate'],
                                     max_buffer_size=parameters['buffer-size'])
                    new_node.set_name(node)
                elif node == 'a3c-stations':
                    LOGGER.debug(f'node_type:{node_type}')
                    new_node = A3CNode(node_type=node_type,
                                       step_value=0,
                                       mobility_model=movement,
                                       packet_size=packet_size,
                                       gen_rate=parameters['generation-rate'],
                                       max_buffer_size=parameters['buffer-size'])
                    new_node.set_name(node)
                elif node == 'a3cbc-stations':
                    LOGGER.debug(f'node_type:{node_type}')
                    new_node = A3CBCNode(node_type=node_type,
                                         step_value=0,
                                         mobility_model=movement,
                                         packet_size=packet_size,
                                         gen_rate=parameters['generation-rate'],
                                         max_buffer_size=parameters['buffer-size'])
                    new_node.set_name(node)
                elif node == 'dfl-a3cbc-stations':
                    LOGGER.debug(f'node_type:{node_type}')
                    new_node = DFLA3CBCNode(node_type=node_type,
                                            step_value=0,
                                            mobility_model=movement,
                                            packet_size=packet_size,
                                            gen_rate=parameters['generation-rate'],
                                            max_buffer_size=parameters['buffer-size'],
                                            dh_parameters=dh_parameters)
                    new_node.set_name(node)
                elif node == 'sac-stations':
                    LOGGER.debug(f'node_type:{node_type}')
                    new_node = SACNode(node_type=node_type,
                                       step_value=0,
                                       mobility_model=movement,
                                       packet_size=packet_size,
                                       gen_rate=parameters['generation-rate'],
                                       max_buffer_size=parameters['buffer-size'])
                    new_node.set_name(node)
                elif node == 'src-nodes' or node == 'dest-nodes':
                    LOGGER.debug(f'node_type:{node_type}')
                    new_node = RestrictedNode(node_type=node_type,
                                              step_value=0,
                                              mobility_model=movement,
                                              packet_size=packet_size,
                                              gen_rate=parameters['generation-rate'],
                                              max_buffer_size=parameters['buffer-size'],
                                              dh_parameters=dh_parameters)
                    new_node.set_name(node)
                    # self.node_public_key[new_node.public_key_hash] = new_node.public_key

                # elif node == 'geo-satellites':
                #     LOGGER.debug(f'node_type:{node_type}')
                #     new_node = RestrictedNode(node_type=node_type,
                #                               step_value=0,
                #                               mobility_model=movement,
                #                               packet_size=packet_size,
                #                               gen_rate=parameters['generation-rate'],
                #                               max_buffer_size=parameters['buffer-size'])
                #     new_node.set_name(node)
                else:
                    LOGGER.debug(f'node_type:{node_type}')
                    new_node = DFLA3CBCNode(node_type=node_type,
                                            step_value=0,
                                            mobility_model=movement,
                                            packet_size=packet_size,
                                            gen_rate=parameters['generation-rate'],
                                            max_buffer_size=parameters['buffer-size'],
                                            dh_parameters=dh_parameters)
                    new_node.set_name(node)

                new_node.position = self.get_position(position, area, c)
                # if node != 'src-nodes' and node != 'dest-nodes':
                # if node != 'uav-base-stations' and node != 'leo-satellites' and node != 'geo-satellites' :
                self.node_dict[node].append(new_node)
                # self.node_public_key[new_node.public_key_hash] = new_node.public_key

        if 'a3c-stations' in configuration['nodes']:
            initial_train('a3c-stations')
        if 'a3cbc-stations' in configuration['nodes']:
            initial_train('a3cbc-stations')
        if 'geo-satellites' in configuration['nodes']:
            initial_train('geo-satellites')
        if 'leo-satellites' in configuration['nodes']:
            initial_train('leo-satellites')
        if 'uav-base-stations' in configuration['nodes']:
            initial_train('uav-base-stations')
        if 'dfl-a3cbc-stations' in configuration['nodes']:
            initial_train('dfl-a3cbc-stations')
        if 'q-stations' in configuration['nodes']:
            initial_train('q-stations')

        # Build connections
        if configuration['global']['link-foundation'] == 'distance':
            self.create_distance_links(configuration)

    def create_distance_links(self, configuration):
        '''
        Create a list of tuples that represent a link between two nodes.
        The parameters of the links are represented as a dictionary. Sets the
        `self.topology` variable.
        :param configuration: dict, topology configuration
        :return: None
        '''
        # TODO: Specifying uplink + downlink bandwidth --> for now just use downlink
        if len(self.node_dict) == 0:
            raise Exception('No available nodes to make links.')

        # print('Creating links between nodes...')
        edge_list = []

        connections_for = {}
        uplink_bandwidth_for = {}
        # downlink_bandwidth_for = {}
        the_bandwidth_for = {}
        # Fetch info on what nodes connect to what nodes
        for node in configuration['nodes'].keys():
            connections_for[node] = configuration['nodes'][node]['connected-to']
            # downlink_bandwidth_for[node] = configuration['nodes'][node]['params']['downlink-bandwidth']
            the_bandwidth_for[node] = {}
            for connect_to_node in configuration['nodes'][node]['bandwidth'].keys():
                the_bandwidth_for[node][connect_to_node] = configuration['nodes'][node]['bandwidth'][connect_to_node]

        # Start making connections
        for node_key in self.node_dict:
            viable_connections = connections_for[node_key]  # Get list of nodes it can connect to
            for node in self.node_dict[node_key]:
                for vn in viable_connections:
                    for node2 in self.node_dict[vn]:
                        if is_distance_ok(node, node2) and not node is node2:
                            new_connection = (node, node2,
                                              {
                                                  # 'Bandwidth': downlink_bandwidth_for[node_key],
                                                  'Bandwidth': the_bandwidth_for[node_key][vn],
                                                  'TickValue': None,
                                              })
                            edge_list.append(new_connection)

        self.topology = edge_list

    def get_node_id_dict(self):
        return self.node_id_dict

    def get_node_public_key(self):
        return self.node_public_key

    def get_position(self, p_arg, area, count):
        if p_arg == 'ue-random':
            return self._ue_random(area)
        elif p_arg == 'none':
            return (0, 0, 0)
        else:
            x = int(p_arg[count][0])
            y = int(p_arg[count][1])
            z = int(p_arg[count][2])
            return (x, y, z)

    def _ue_random(self, area):
        x, y = np.random.normal(size=(2,)) / 2 * (area[0], area[1])
        x = x if abs(x) < area[0] else area[0] * -1 if x < 0 else 1
        y = y if abs(y) < area[0] else area[0] * -1 if y < 0 else 1
        return (x, y, 0)

    def __repr__(self):
        s = ''
        for edge in self.topology:
            s += str(edge) + '\n'

        return s


###################################################################################################

###################################################################################################
# Drawing Helper Methods #
def get_sagin_positional(network):
    pos_dict = {}
    whatever = [(1, 0), (2, 0), (3, 0), (4, 0), (1, 1), (2, 1), (3, 1), (4, 1), (3, 2), (6, 2), (5, 1), (6, 1), (7, 1),
                (8, 1), (5, 0), (6, 0), (7, 0), (8, 0)]
    for node in network:
        # print(node.id)
        pos_dict[node] = whatever[node.id]

    return pos_dict


if __name__ == '__main__':
    configuration = toml.load('../base_config.toml')
    # print('testing topology')
    new = Topology(configuration)
    print(new.topology)
