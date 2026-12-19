import os
import matplotlib.pyplot as plt
import re

import numpy as np


def plot_file(filepaths, check_type):
    data = {
        'a3cbc_config': [],
        'btcmv_a3cbc_config': [],
        'dfl_a3cbc_config': []
    }
    row_x = []
    for filename in os.listdir(filepaths):
        drop_rate = []
        with open(os.path.join(filepaths, filename), 'r', encoding='utf-8') as f:
            for line in f.readlines():
                if check_type in line:
                    s = line.split(':')[1]
                    numbers = re.findall(r'\d+\.\d+|\d+', s)
                    drop_rate.append(float(numbers[0]))

        if not row_x:
            row_x = [str(i) for i in range(1, len(drop_rate) + 1)]

        for prefix in data.keys():
            if filename.startswith(prefix):
                data[prefix].extend(drop_rate)

    label_map = {
        'a3cbc_config': 'A3CBC-FRL',
        'btcmv_a3cbc_config': 'BTCMV',
        'dfl_a3cbc_config': 'DFL-BFRL'
    }
    # 绘图

    for key, value in data.items():
        plt.plot(row_x, value, label=label_map.get(key, 'Unknown'))
    plt.ylim(0, 80)
    plt.legend()
    plt.title('Average Delay')
    plt.tick_params(axis='x', which='both', bottom=False)
    plt.xlabel('Number of Malicious Nodes')
    plt.ylabel('delay')
    plt.rcParams['savefig.dpi'] = 300  # 图片像素
    plt.show()


if __name__ == '__main__':
    plot_file(filepaths='./output', check_type='AVERAGE DELAY')
