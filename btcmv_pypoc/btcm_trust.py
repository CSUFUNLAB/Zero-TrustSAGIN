import numpy as np
from scipy.integrate import quad


def calculate_confidence(Ns, Nf, TR_Dij, epsilon=0.0001):
    Ns = np.float64(Ns)
    Nf = np.float64(Nf)
    TR_Dij = np.float64(TR_Dij)
    epsilon = np.float64(epsilon)

    def integrand(p):
        return np.exp(np.log(p) * (Ns - 1) + np.log(1 - p) * (Nf - 1))

    confidence = 0

    try:
        # Denominator integral from 0 to 1
        if Nf == 0:
            denominator = float('inf')
        else:
            denominator, _ = quad(lambda p: p ** (Ns - 1) * (1 - p) ** (Nf - 1), 0, 1)

        numerator, _ = quad(integrand, TR_Dij - epsilon, TR_Dij + epsilon)
        # Compute confidence
        confidence = numerator / denominator if denominator != 0 else float('inf')
    except RuntimeWarning as e:
        pass
    return confidence


def decay_factor(rate_regulatory_factor, L_to_tk):
    # Assuming a linear decay over n time periods
    return rate_regulatory_factor ** L_to_tk


# algorithm 2
def calculate_direct_trust_for_period(records, Node_i, Node_j, uu):
    # 初始化成功和失败交互的数量
    Ns = 0
    Nf = 0

    # 遍历交互记录，统计与特定节点间的成功和失败的交互数
    for record in records:
        if record['from'] == Node_i and record['to'] == Node_j:
            if record['success']:
                Ns += 1
            else:
                Nf += 1
    p_estimate = (Ns + 1) / (Ns + Nf + 2)
    # 根据成功和失败的交互数以及失败交互的敏感度计算直接信任值
    TRdij = p_estimate * (1 - uu) ** Nf

    # 确保信任值在[0, 1]范围内
    TRdij = max(0, min(TRdij, 1))

    return TRdij, Ns, Nf


# algorithm 3
def calculate_recommended_trust(records, Node_i, Node_j, uu, confidence_threshold, TT):
    TR_Rij = 0
    # 第三方节点列表，这里使用了列表来存储id，以匹配算法步骤
    common_third_party_ids = set()
    for k in range(0, len(records) - TT):
        start_time = records[k]['timestamp']
        end_time = start_time + TT
        window_interactions = [record for record in records if start_time <= record['timestamp'] < end_time]

        third_party_node_ids = {
            record['id'] for record in window_interactions if record['from'] == Node_i and record['to'] != Node_j
        }

        # 获取与Node_j交互的所有记录的id
        candidate_node_ids = {
            record['id'] for record in window_interactions if record['to'] == Node_j and record['from'] != Node_i
        }
        # 获取共同的第三方节点id集合
        common_third_party_ids = common_third_party_ids.union(third_party_node_ids.intersection(candidate_node_ids))

    if common_third_party_ids is None or len(common_third_party_ids) == 0:
        TR_Rij = -1

    for k_id in common_third_party_ids:
        # 找到第三方节点k的交互记录
        record_k = next((record for record in records if record['id'] == k_id), None)
        if record_k:
            Node_k = record_k['from']
            TR_Dik, Ns, Nf = calculate_direct_trust_for_period(records, Node_i, Node_k, uu)
            gamma_ik = calculate_confidence(Ns, Nf, TR_Dik)
            if gamma_ik > confidence_threshold:
                TR_Dkj, _, _ = calculate_direct_trust_for_period(records, Node_k, Node_j, uu)
                TR_Rij += TR_Dkj

    return TR_Rij


# Algorithm 1: Calculation Process of Integrated Trust
def calculate_integrated_trust(records, Node_i, Node_j, uu, confidence_threshold, TT, n, alpha_Nd, tr,
                               rate_regulatory_factor):
    # Initialize counts of successful and failed interactions
    Ns = Nf = 0

    # List to keep track of time decayed trust values
    TRD = []

    # Iterate over the given time periods (n is the number of time periods)
    decay_arr = [decay_factor(rate_regulatory_factor, k) for k in range(n)]
    decay_arr.sort()
    for k in range(0, len(records) - TT):
        start_time = records[k]['timestamp']
        end_time = start_time + TT
        window_interactions = [record for record in records if start_time <= record['timestamp'] < end_time]
        # 计算每个分片的大致大小
        chunk_size = len(window_interactions) // n
        # 计算不能均分的剩余部分
        remainder = len(window_interactions) % n
        # 开始切分数组
        start = 0
        for j in range(n):
            # 如果存在剩余元素，前几个分片各自多取一个直到剩余部分为0
            end = start + chunk_size + (1 if remainder > 0 else 0)
            # 减少剩余部分的计数
            remainder -= 1
            # 将分片添加到结果列表
            # chunks.append(window_interactions[start:end])
            TR_Dij, Nst, Nft = calculate_direct_trust_for_period(
                window_interactions[start:end],
                Node_i,
                Node_j,
                uu
            )
            # print(TR_Dij)
            # Apply decay to the trust value and add it to the list
            TRD.append(TR_Dij * decay_arr[j])
            # Update successful and failed interaction counts
            Ns += Nst
            Nf += Nft
            # 更新下一个分片的开始索引
            start = end
    # Check if there were no interactions
    if Ns == 0 and Nf == 0:
        TR_Dij = tr  # Use the trust threshold as the default trust value
    else:
        # Calculate the sum of time decayed direct trust values
        TR_Dij = sum(TRD)

    # Calculate the confidence of TR_Dij
    confidence = calculate_confidence(Ns, Nf, TR_Dij, confidence_threshold)

    # Apply confidence to the direct trust value or calculate recommended trust
    if confidence >= confidence_threshold:
        TR_ij = TR_Dij
    else:
        TR_Rij = calculate_recommended_trust(records, Node_i, Node_j, uu, confidence_threshold, TT)
        if TR_Rij < 0:
            alpha_Nd = 0
        # Calculate integrated trust using direct and recommended trust values
        TR_ij = (1 - alpha_Nd) * TR_Dij + alpha_Nd * TR_Rij

    return TR_ij


if __name__ == '__main__':
    # 定义时间窗口T为所有时间戳的集合
    # 模拟数据：初始化一些节点和交互记录
    nodes = ['node1', 'node2', 'node3', 'node4', 'node5']
    # 生成交互记录时确保所有节点都有与其他节点的交互
    interaction_records = []
    for i in range(6):  # 增加记录的数量来增加第三方节点集合的可能性
        from_node = np.random.choice(nodes)
        to_nodes = list(set(nodes) - {from_node})
        to_node = np.random.choice(to_nodes)
        success = np.random.choice([True, False], p=[0.5, 0.5])
        record_id = np.random.randint(1000, 9999)
        interaction_records.append(
            {'from': from_node, 'to': to_node, 'success': success, 'timestamp': i, 'id': record_id})

    interaction_records.sort(key=lambda x: x['timestamp'])
    # records, Node_i, Node_j, uu, confidence_threshold, TT, n, alpha_Nd, tr, rate_regulatory_factor
    integrated_trust_value = calculate_integrated_trust(
        records=interaction_records,
        Node_i='node3',
        Node_j='node4',
        uu=0.02,  # 失败交互的敏感度
        confidence_threshold=0.75,  # 置信阈值
        TT=6,  # 滑动窗口长度
        n=10,  # number of time periods (n)
        alpha_Nd=0.5,  # assignment weight
        tr=0.7,  # trust threshold
        rate_regulatory_factor=0.8  # 0 - 1
    )

    print(f"Integrated Trust Value: {integrated_trust_value}")
