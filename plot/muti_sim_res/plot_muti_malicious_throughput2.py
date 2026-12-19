import math
import os
import matplotlib.pyplot as plt
import re

import numpy as np

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['hatch.linewidth'] = 0.6  # 设置纹理线宽


# plt.rcParams['font.size'] = 12

def plot_file(filepaths):
    fig, ax = plt.subplots(dpi=300)
    data = {
        'a3cbc_mali_config': [],
        'btcmv_a3cbc_mali_config': [],
        'dfl_a3cbc_mali_config': []
    }
    row_x = []
    for filename in os.listdir(filepaths):
        drop_rate = []
        with open(os.path.join(filepaths, filename), 'r', encoding='utf-8') as f:
            for line in f.readlines():
                if "throughput_list" in line:
                    arr = [float(n) / (1000 * 1024) for n in line.split(',')[1:]]
                    drop_rate.append(arr[-1])
                    break
            for prefix in data.keys():
                if filename.startswith(prefix):
                    data[prefix].extend(drop_rate)

    if not row_x:
        row_x = [str("{:.0f}".format(math.ceil(i / 57 * 100))) for i in range(1, len(data['a3cbc_mali_config']) + 1)]

    label_map = {
        'a3cbc_mali_config': 'TRUST BOUNDARY+BFA3C',
        'btcmv_a3cbc_mali_config': 'TRUST BOUNDARY+BTCMV',
        'dfl_a3cbc_mali_config': 'SECURELINK+DFRIO(Ours)'
    }
    # 绘图
    hatches = ['//', '\\\\', '*']  # 三种不同纹理
    width = 0.2  # 柱体宽度
    idx = -1
    x = np.arange(len(row_x))
    for key, value in data.items():
        if idx == -1:
            ax.bar(x - width,
                   value,
                   width,
                   label=label_map.get(key, 'Unknown'),
                   color='skyblue',
                   hatch=hatches[idx + 1],
                   edgecolor='#595959',  # 增强纹理和轮廓在打印/灰度下的可见性
                   linewidth=0.5)
            idx += 1
        elif idx == 0:
            ax.bar(x,
                   value,
                   width,
                   label=label_map.get(key, 'Unknown'),
                   color='limegreen',
                   hatch=hatches[idx + 1],
                   edgecolor='#595959',  # 增强纹理和轮廓在打印/灰度下的可见性
                   linewidth=0.5)
            idx += 1
        elif idx == 1:
            ax.bar(x + width,
                   value,
                   width,
                   label=label_map.get(key, 'Unknown'),
                   color='#d62728',
                   hatch=hatches[idx + 1],
                   edgecolor='#595959',  # 增强纹理和轮廓在打印/灰度下的可见性
                   linewidth=0.5)
            idx += 1
    # 添加文字标签、标题和自定义x轴标签
    plt.ylim(0, 220)
    # ax.set_title('Throughput')
    ax.set_ylabel('Throughput (MB/s)', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(row_x)
    ax.set_xlabel('Proportion of malicious nodes (%)', fontsize=12)
    ax.legend(handlelength=1,  # 控制图例符号的宽度
              handleheight=1,  # 控制图例符号的高度
              borderaxespad=0.5,  # 图例整体与坐标轴边缘的间距
              labelspacing=0.4)  # 图例每一行之间的行距
    plt.tight_layout()
    plt.savefig('fig6.png')
    plt.show()
    plt.close()


if __name__ == '__main__':
    plot_file(filepaths='D:\\code\\pypoc_lin-blockchain\\output-2')
