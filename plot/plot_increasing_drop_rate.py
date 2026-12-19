import argparse
import logging
import os
from collections import defaultdict

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.DEBUG)
LOGGER = logging.getLogger(__name__)

def plot_file(filedirectory):
    def get_num(x):
        np = x.split('_')[-6]
        return(int(np))

    throughput_value = []
    drop_rate_value = []
    packet_avg_delay = []
    name = 'a3c_m'
    num = '7'
    for filename in os.listdir(filedirectory):
        if filename[-3:] == 'csv' and filename[:5] == name and filename.split('_')[-6] == num:
            with open(filedirectory + filename, 'r') as f:
                for line in f.readlines():
                    if 'throughput_value' in line:
                        throughput = line.split(',')[1:]
                        throughput_value.append(float(throughput[0]))
                        f.close()
                        break
    for filename in os.listdir(filedirectory):
        if filename[-3:] == 'csv' and filename[:5] == name and filename.split('_')[-6] == num:
            with open(filedirectory + filename, 'r') as f:
                for line in f.readlines():
                    if 'drop_rate_value' in line:
                        drop_rate = line.split(',')[1:]
                        drop_rate_value.append(float(drop_rate[0]))
                        f.close()
                        break
    for filename in os.listdir(filedirectory):
        if filename[-3:] == 'csv' and filename[:5] == name and filename.split('_')[-6] == num:
            with open(filedirectory + filename, 'r') as f:
                for line in f.readlines():
                    if 'packet_avg_delay' in line:
                        delay = line.split(',')[1:]
                        packet_avg_delay.append(float(delay[0]))
                        f.close()
                        break   
    src_node_count = 0
    for filename in os.listdir(filedirectory):
        if filename[-3:] == 'csv' and filename[:5] == name and filename.split('_')[-6] == num:
            with open(filedirectory + filename, 'r') as f:
                for line in f.readlines():
                    if 'src_node_count' in line:
                        delay = line.split(',')[1:]
                        src_node_count = int(delay[0])
                        f.close()
                        break 
                break 
    print(throughput_value, drop_rate_value, packet_avg_delay)




    print(src_node_count, np.mean(throughput_value), np.mean(drop_rate_value), np.mean(packet_avg_delay))


  

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--files')
    args = parser.parse_args()

    plot_file(args.files)
