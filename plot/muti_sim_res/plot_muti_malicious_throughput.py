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
                    drop_rate.append(float(numbers[0]) / 1024)

        if not row_x:
            row_x = [str(i) for i in range(1, len(drop_rate) + 1)]

        for prefix in data.keys():
            if filename.startswith(prefix):
                data[prefix].extend(drop_rate)

    label_map = {
        'a3cbc_config': 'TRUST BOUNDARY+BFA3C[33]',
        'btcmv_a3cbc_config': 'TRUST BOUNDARY+BTCMV[42]',
        'dfl_a3cbc_config': 'SECURELINK+DFRIO(Ours)'
    }
    # 绘图
    fig, ax = plt.subplots()
    width = 0.2  # 柱体宽度
    idx = -1
    x = np.arange(len(row_x))
    for key, value in data.items():
        if idx == -1:
            ax.bar(x - width, value, width, label=label_map.get(key, 'Unknown'), color='skyblue')
            idx += 1
        elif idx == 0:
            ax.bar(x, value, width, label=label_map.get(key, 'Unknown'), color='limegreen')
            idx += 1
        elif idx == 1:
            ax.bar(x + width, value, width, label=label_map.get(key, 'Unknown'), color='#d62728')
            idx += 1
    # 添加文字标签、标题和自定义x轴标签
    plt.ylim(0, 110)
    ax.set_title('Throughput')
    ax.set_ylabel('throughput (MB/s)')
    ax.set_xticks(x)
    ax.set_xticklabels(row_x)
    ax.set_xlabel('Number of Malicious Nodes')
    ax.legend()
    plt.rcParams['savefig.dpi'] = 300  # 图片像素
    plt.savefig('fig6.png')
    plt.show()
    plt.close()


if __name__ == '__main__':
    plot_file(filepaths='./output', check_type='OVERALL THROUGHPUT')
