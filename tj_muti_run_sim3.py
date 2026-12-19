import os
import subprocess
import sys

# 获取当前文件的绝对路径
current_file_path = os.path.abspath(__file__)
# 获取当前文件所在目录的路径
project_root_path = os.path.dirname(current_file_path)
# 将当前目录加入到sys.path中
sys.path.append(project_root_path)
# 如果需要，可以继续使用os.path.dirname()获取更上层的目录
# project_root_path = os.path.dirname(current_dir_path)

# data_dir = '/devsda2/justont/pypoc_lin-blockchain/output'
data_dir = 'D:\code\pypoc_lin-blockchain\output'

config_files_dict = {
    # 'a3cbc_pypoc': [
    #     f'{project_root_path}/config3/a3cbc_config_1.toml',
    #     f'{project_root_path}/config3/a3cbc_config_2.toml',
    #     f'{project_root_path}/config3/a3cbc_config_3.toml',
    #     f'{project_root_path}/config3/a3cbc_config_4.toml',
    #     f'{project_root_path}/config3/a3cbc_config_5.toml',
    #     f'{project_root_path}/config3/a3cbc_config_6.toml',
    #     f'{project_root_path}/config3/a3cbc_config_7.toml'
    # ],
    # 'btcmv_pypoc': [
    #     f'{project_root_path}/config3/btcmv_a3cbc_config_1.toml',
    #     f'{project_root_path}/config3/btcmv_a3cbc_config_2.toml',
    #     f'{project_root_path}/config3/btcmv_a3cbc_config_3.toml',
    #     f'{project_root_path}/config3/btcmv_a3cbc_config_4.toml',
    #     f'{project_root_path}/config3/btcmv_a3cbc_config_5.toml',
    #     f'{project_root_path}/config3/btcmv_a3cbc_config_6.toml',
    #     f'{project_root_path}/config3/btcmv_a3cbc_config_7.toml'
    # ],
    'pypoc': [
        f'{project_root_path}/config3/dfl_a3cbc_config_1.toml',
        f'{project_root_path}/config3/dfl_a3cbc_config_2.toml',
        f'{project_root_path}/config3/dfl_a3cbc_config_3.toml',
        f'{project_root_path}/config3/dfl_a3cbc_config_4.toml',
        f'{project_root_path}/config3/dfl_a3cbc_config_5.toml',
        f'{project_root_path}/config3/dfl_a3cbc_config_6.toml',
        f'{project_root_path}/config3/dfl_a3cbc_config_7.toml'
    ]
}

error_files = []

for key in config_files_dict.keys():
    config_files = config_files_dict.get(key)
    for config_file in config_files:
        print(f'{"$" * 30} Running Simulation with {config_file} {"$" * 30}')
        command = ["python", f"{key}/__main__.py", "--all", "--queue", "--packets", "--throughput", "--droprate",
                   "--topology", "--run", "--config", f"{config_file}", "--output_dir", f"{data_dir}"]
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                  universal_newlines=True, encoding='utf-8') as proc:
                i = 1
                for line in proc.stdout:
                    print(line, end='')

        except subprocess.CalledProcessError as e:
            print(f"Cannot run for config {config_file}", e)
            error_files.append(config_file)

print('Files we can not able to run:')
print(error_files)
