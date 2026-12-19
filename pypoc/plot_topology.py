'''
Visual plotting script for topology.
'''

import networkx as nx
import matplotlib.pyplot as plt


def set_node_color(node, node_colors):
    queue_size = 0
    for packet in node.queue:
        queue_size += packet.size

    if node.name == 'src-nodes':
        node_colors.append("#000000")
        return
    elif node.name == 'dest-nodes':
        node_colors.append("#000000")
        return

    queue_full = queue_size / node.max_buffer_size

    if queue_full < 0.25:
        node_colors.append("#00EC00")
    elif queue_full < 0.5:
        node_colors.append("#FFFF37")
    elif queue_full < 0.75:
        node_colors.append("#EA0000")
    else:
        node_colors.append("#9F4D95")


def plot_network_graph(network, graph_filename):
    # draw topology
    pos = {}
    node_colors = []
    node_sizes = []
    edges = []

    for node in network.nodes:
        set_node_color(node, node_colors)
        pos[node] = [float(node.position[0]), float(node.position[1])]
        if node.name == 'src-nodes':
            node_sizes.append(50)
        elif node.name == 'dest-nodes':
            node_sizes.append(150)
        elif node.name == 'uav-base-stations':
            node_sizes.append(150)
        elif node.name == 'leo-satellites':
            node_sizes.append(300)
        elif node.name == 'geo-satellites':
            node_sizes.append(300)
        elif node.node_type == 3 and node.train == 0:
            node_sizes.append(400)
        elif node.node_type == 3 and node.train == 1:
            node_sizes.append(600)
        else:
            print("plot error!", node)

    for edge in network.edges:
        if edge[0].name != 'src-nodes' and edge[1].name != 'src-nodes' \
                and edge[0].name != 'dest-nodes' and edge[1].name != 'dest-nodes' \
                and edge[0].name != 'leo-satellites' and edge[1].name != 'leo-satellites' \
                and edge[0].name != 'geo-satellites' and edge[1].name != 'geo-satellites':
            edges.append(edge)

    plt.figure(figsize=(10, 9))
    nx.draw_networkx(network, node_color=node_colors, edgelist=edges, arrows=False, pos=pos, node_size=node_sizes,
                     with_labels=False)
    # plt.figure(figsize=(15, 9))
    plt.savefig(graph_filename, dpi=360)
