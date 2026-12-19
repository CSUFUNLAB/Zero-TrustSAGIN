import math
import os
import re

import matplotlib.pyplot as plt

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
                if "drop_rate_list" in line:
                    arr = [float(n) for n in line.split(',')[1:]]
                    drop_rate.append(arr[-1])
                    break
            for prefix in data.keys():
                if filename.startswith(prefix):
                    data[prefix].extend(drop_rate)

    if not row_x:  # 57个节点
        row_x = [str("{:.0f}".format(math.ceil(i / 57 * 100))) for i in range(1, len(data['a3cbc_mali_config']) + 1)]

    label_map = {
        'a3cbc_mali_config': 'TRUST BOUNDARY+BFA3C',
        'btcmv_a3cbc_mali_config': 'TRUST BOUNDARY+BTCMV',
        'dfl_a3cbc_mali_config': 'SECURELINK+DFRIO(Ours)'
    }
    # 绘图：为每组柱子同时使用颜色和纹理（hatch），避免仅依靠颜色区分
    width = 0.2  # 柱体宽度
    x = np.arange(len(row_x))

    # 为不同方案设置不同的纹理和颜色
    hatches = ['//', '\\\\', '-']  # 三种不同纹理
    colors = ['#1f77b4', '#e5e600', '#d62728']

    for idx, (key, value) in enumerate(data.items()):
        # 将三组数据分别放在 x-width, x, x+width 位置
        offset = (idx - 1) * width  # idx=0->-width, idx=1->0, idx=2->+width
        ax.bar(
            x + offset,
            value,
            width,
            label=label_map.get(key, 'Unknown'),
            color=colors[idx],
            hatch=hatches[idx],  # 关键：为每组柱子添加不同纹理
            edgecolor='black',  # 增强纹理和轮廓在打印/灰度下的可见性
            linewidth=0.5,
        )
    # 添加文字标签、标题和自定义x轴标签
    plt.ylim(0, 1)
    # ax.set_title('Drop Rate')
    ax.set_ylabel('Drop rate', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(row_x)
    ax.set_xlabel('Proportion of malicious nodes (%)', fontsize=12)
    # 调整图例中句柄（小方块/小条）的宽度和高度，使形状更规整
    ax.legend(handlelength=1.2,  # 控制图例符号的宽度
              handleheight=1.3,  # 控制图例符号的高度
              borderaxespad=0.5,
              labelspacing=0.4)
    plt.tight_layout()
    plt.savefig('fig5.png')
    plt.show()
    plt.close()


if __name__ == '__main__':
    plot_file(filepaths='D:\\code\\pypoc_lin-blockchain\\output-2')
