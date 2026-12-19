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
        'a3cbc_mali_config_test': {'drop_rates': [], 'count': 0},
        'a3cbc_mali_config_test_malicious0': {'drop_rates': [], 'count': 0},
        'dfl_a3cbc_mali_config_test': {'drop_rates': [], 'count': 0},
        'dfl_a3cbc_mali_config_test_malicious0': {'drop_rates': [], 'count': 0},
        'btcmv_a3cbc_mali_config_test': {'drop_rates': [], 'count': 0},
        'btcmv_a3cbc_mali_config_test_malicious0': {'drop_rates': [], 'count': 0}
    }

    row_x = []  # 用于x轴的时间数据

    for filename in os.listdir(filepaths):
        if filename[-3:] != 'csv':
            continue  # 忽略非CSV文件

        # 读取drop_rate
        drop_rate = []
        with open(os.path.join(filepaths, filename), 'r') as f:
            for line in f.readlines():
                if 'drop_rate_list' in line:
                    drop_rate = [float(n) for n in line.split(',')[1:]]
                    break

        if len(drop_rate) == 0:
            continue

        if not row_x:
            row_x = [i * 0.1 for i in range(len(drop_rate))]

        # 确定文件类型并更新数据
        prefix = cut_string(filename)

        data[prefix]['count'] += 1
        if len(data[prefix]['drop_rates']) == 0:
            data[prefix]['drop_rates'] = drop_rate
        else:
            data[prefix]['drop_rates'] = np.sum([data[prefix]['drop_rates'], drop_rate], axis=0)

    markercycle = it.cycle(('^', 'v', 's', 'o', '*', '+', 'x'))

    # 计算平均值并绘图
    for key, value in data.items():
        if value['count'] == 0:
            continue  # 跳过未使用的数据类型
        marker = next(markercycle)

        color = next(ax._get_lines.prop_cycler)['color']  # 获取下一个颜色

        avg_drop_rate = [x / value['count'] for x in value['drop_rates']]
        vv = np.array(avg_drop_rate)
        label_map = {
            'a3cbc_mali_config_test': 'SECURELINK+BFA3C with malicious nodes',
            'a3cbc_mali_config_test_malicious0': 'SECURELINK+BFA3C',
            'dfl_a3cbc_mali_config_test': 'SECURELINK+DFRIO(Ours) with malicious nodes',
            'dfl_a3cbc_mali_config_test_malicious0': 'SECURELINK+DFRIO(Ours)',
            'btcmv_a3cbc_mali_config_test': 'SECURELINK+BTCMV with malicious nodes',
            'btcmv_a3cbc_mali_config_test_malicious0': 'SECURELINK+BTCMV'
        }
        # plt.plot(row_x, avg_drop_rate, label=label_map.get(key, 'Unknown'))
        markevery = np.arange(0, len(avg_drop_rate) + 2)[::400]
        markevery = [i - 1 if i != 0 else i for i in markevery]
        # plt.plot(row_x, avg_attack_packets, label=label_map.get(key, 'Unknown'))
        #
        plt.plot(row_x, vv, markevery=markevery, marker=marker, color=color, label=label_map.get(key, 'Unknown'))
        # error shade
        # ss = (avg_attack_packets).std(0) / 3
        ss = statistics.stdev(avg_drop_rate) / 2
        plt.fill_between(row_x, vv - ss, vv + ss, alpha=0.2, edgecolor='none', facecolor=color)

    plt.ylim(0.0, 1.3)
    plt.legend()
    # 图例放左上角
    plt.legend(loc='upper right')
    # plt.title('Drop Rate')
    plt.tick_params(axis='x', which='both', bottom=False)
    plt.xlabel('Time(s)', fontsize=12)
    plt.ylabel('Drop Rate', fontsize=12)
    plt.tight_layout()
    plt.savefig('fig7.png')
    plt.show()
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--files', default='../output', help='The path to the directory containing the drop rate files.')
    args = parser.parse_args()

    plot_file(args.files)
