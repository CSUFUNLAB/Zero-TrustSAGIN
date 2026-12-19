import argparse
import logging
import re
import statistics

import numpy as np
import os
import matplotlib.pyplot as plt
import itertools as it

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

logging.basicConfig(level=logging.DEBUG)
LOGGER = logging.getLogger(__name__)


def cut_string(s):
    # 使用正则表达式找到第一个数字及其后面的所有字符
    match = re.search(r'_\d.*', s)
    if match:
        # 截取第一个数字之前的字符串
        return s[:match.start()]
    else:
        # 如果没有找到数字，返回原字符串
        return s


def plot_file(filepaths):
    fig, ax = plt.subplots(dpi=300)
    # 初始化字典来存储不同类型的数据
    data = {
        'a3cbc_mali_config_test': {'intercept_attack_packets': [], 'count': 0},
        'dfl_a3cbc_mali_config_test': {'intercept_attack_packets': [], 'count': 0},
        'btcmv_a3cbc_mali_config_test': {'intercept_attack_packets': [], 'count': 0},
    }

    row_x = []  # 用于x轴的时间数据
    for filename in os.listdir(filepaths):
        if filename[-3:] != 'csv':
            continue  # 忽略非CSV文件
        if 'malicious' in filename:
            continue
        # 读取drop_rate
        intercept_attack_packets = []
        with open(os.path.join(filepaths, filename), 'r') as f:
            for line in f.readlines():
                if 'intercept_attack_packet_rate_list' in line:
                    intercept_attack_packets = [float(n) for n in line.split(',')[1:]]
                    break

        if len(intercept_attack_packets) == 0:
            continue

        if not row_x:
            row_x = [i * 0.1 for i in range(len(intercept_attack_packets))]

        # 确定文件类型并更新数据
        prefix = cut_string(filename)
        data[prefix]['count'] += 1
        if len(data[prefix]['intercept_attack_packets']) == 0:
            data[prefix]['intercept_attack_packets'] = intercept_attack_packets
        else:
            data[prefix]['intercept_attack_packets'] = np.sum([data[prefix]['intercept_attack_packets'], intercept_attack_packets], axis=0)

    # 计算平均值并绘图
    markercycle = it.cycle(('^', 'v', 's', 'o', '*', '+', 'x'))

    for key, value in data.items():
        if value['count'] == 0:
            continue  # 跳过未使用的数据类型

        marker = next(markercycle)

        color = next(ax._get_lines.prop_cycler)['color']  # 获取下一个颜色
        if key == 'dfl_a3cbc_mali_config_test':
            if color != '#d62728':
                color = '#d62728'
        else:
            if color == '#d62728':
                color = next(ax._get_lines.prop_cycler)['color']  # 获取下一个颜色
        avg_attack_packets = [x / value['count'] for x in value['intercept_attack_packets']]

        vv = np.array(avg_attack_packets)

        label_map = {
            'a3cbc_mali_config_test': 'TRUST BOUNDARY+BFA3C with malicious nodes',
            'dfl_a3cbc_mali_config_test': 'SECURELINK+DFRIO(Ours) with malicious nodes',
            'btcmv_a3cbc_mali_config_test': 'TRUST BOUNDARY+BTCMV with malicious nodes',
        }
        markevery = np.arange(0, len(avg_attack_packets) + 2)[::400]
        markevery = [i - 1 if i != 0 else i for i in markevery]
        # plt.plot(row_x, avg_attack_packets, label=label_map.get(key, 'Unknown'))
        #
        plt.plot(row_x, vv, markevery=markevery, marker=marker, color=color, label=label_map.get(key, 'Unknown'))
        # error shade
        # ss = (avg_attack_packets).std(0) / 3
        ss = statistics.stdev(avg_attack_packets) / 2
        plt.fill_between(row_x, vv - ss, vv + ss, alpha=0.2, edgecolor='none', facecolor=color)

    # plt.ylim(0, 200)
    y_limits = [0.45, None]
    ax.set_ylim(y_limits)  # 设置 y 轴的范围
    plt.legend()
    # plt.title('Number of Missed Attack Packets')
    plt.tick_params(axis='x', which='both', bottom=False)
    plt.xlabel('Time(s)', fontsize=12)
    plt.ylabel('Interception Rate', fontsize=12)
    plt.tight_layout()
    plt.savefig('fig4.png')
    plt.show()
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--files', default='../output', help='Data files to plot.')
    args = parser.parse_args()

    plot_file(args.files)
