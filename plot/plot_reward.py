import argparse
from gettext import find
import logging
import re

import matplotlib.pyplot as plt

logging.basicConfig(level=logging.DEBUG)
LOGGER = logging.getLogger(__name__)

def plot_file(filepaths):
    reward = []
    ok = 0
    for filepath in filepaths:
        with open(filepath, 'r') as f:
            for line in f.readlines():
                if 'node_368_base_a3cbc-stations_memory_set' in line:
                    ok = 1
                if 'reward' in line and 'None' not in line and ok:
                    l = line.split('reward')[1:]
                    l2 = l[0].split('next_state')[:1]
                    l4 = l2[0][11:-5]
                    reward.append(float(l4))
                if 'node_368_base_a3cbc-stations_loss' in line:
                    break
    r = reward[0]
    for i in range(len(reward) - 1):
        reward[i + 1] += r
        r = reward[i + 1]

    plt.plot(reward, label="reward")
    plt.ylim(-10000, 100)
    plt.legend()
    plt.rcParams['savefig.dpi'] = 300 # 图片像素
    plt.title('Reward per packet')
    plt.xlabel('Packet count')
    plt.ylabel('Reward')
    plt.show()
    

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--files', nargs='*')
    args = parser.parse_args()
    plot_file(args.files)
