# 预设条件和签名函数
def condition_example(packet):
    return packet.flag == 'trusted'


def ids_signature_example(packet):
    return 'malware' in packet.payload


class Packet:
    def __init__(self, source_ip, payload, flag=None, verified=False):
        self.source_ip = source_ip
        self.payload = payload
        self.flag = flag
        self.verified = verified

    def is_verified(self):
        return self.verified


class WhiteListFilter:
    def __init__(self, whitelist, conditions):
        self.whitelist = whitelist
        self.conditions = conditions

    def filter_packet(self, packet):
        if packet.source_ip in self.whitelist:
            for condition in self.conditions:
                if not condition(packet):
                    return False, "Blocked by whitelist condition."
            return True, "Allowed by whitelist."
        return False, "Blocked: IP not in whitelist."


class BlackListFilter:
    def __init__(self, blacklist, ids_signatures):
        self.blacklist = blacklist
        self.ids_signatures = ids_signatures

    def filter_packet(self, packet):
        if packet.source_ip in self.blacklist or self.detect_threat(packet):
            return False, "Blocked: IP in blacklist or threat detected."
        return True, "Allowed: IP not in blacklist and no threat detected."

    def detect_threat(self, packet):
        for signature in self.ids_signatures:
            if signature(packet):
                return True
        return False


class IPVerificationModule:
    def verify_ip(self, packet):
        return packet.is_verified()


class MonitoringEngine:
    def __init__(self, blacklist_threshold, ids_signatures):
        self.ip_good_packets = {}
        self.ip_bad_packets = {}
        self.ip_reputation = {}
        self.blacklist_threshold = blacklist_threshold
        self.blacklist_filter = BlackListFilter(blacklist={}, ids_signatures=ids_signatures)

    def process_snort_alerts(self, alerts):
        for alert in alerts:
            ip = alert['source_ip']
            # 假设每个警报都是关于恶意活动的
            self.ip_bad_packets[ip] = self.ip_bad_packets.get(ip, 0) + 1

    def calculate_reputation(self):
        for ip in set(list(self.ip_good_packets.keys()) + list(self.ip_bad_packets.keys())):
            good_count = self.ip_good_packets.get(ip, 0)
            bad_count = self.ip_bad_packets.get(ip, 0)
            self.ip_reputation[ip] = good_count / (10 * bad_count) if bad_count else float('inf')

            if self.ip_reputation[ip] < self.blacklist_threshold:
                self.blacklist_filter.blacklist[ip] = True
            elif ip in self.blacklist_filter.blacklist:
                del self.blacklist_filter.blacklist[ip]

    def update_packet_counts(self, source_ip, is_good_packet):
        if is_good_packet:
            self.ip_good_packets[source_ip] = self.ip_good_packets.get(source_ip, 0) + 1
        else:
            self.ip_bad_packets[source_ip] = self.ip_bad_packets.get(source_ip, 0) + 1


class BSDNFilter:

    def __init__(self, white_list_ips, conditions, ids_signatures):
        # 初始化组件 {'192.168.1.1'}, [condition_example]
        self.whitelist_filter = WhiteListFilter(whitelist=white_list_ips, conditions=conditions)
        self.monitoring_engine = MonitoringEngine(blacklist_threshold=0.5, ids_signatures=ids_signatures)  # 示例阈值
        self.ip_verification = IPVerificationModule()

    def process_snort_alerts(self, snort_alerts):
        self.monitoring_engine.process_snort_alerts(snort_alerts)

    def filtering_packets(self, network_packets):
        for packet in network_packets:
            verified = self.ip_verification.verify_ip(packet)
            if verified:
                allowed, reason = self.whitelist_filter.filter_packet(packet)
                if not allowed:
                    allowed, reason = self.monitoring_engine.blacklist_filter.filter_packet(packet)
                print(f"Packet from {packet.source_ip}: {reason}")
                self.monitoring_engine.update_packet_counts(packet.source_ip, allowed)
            else:
                print(f"Packet from {packet.source_ip} failed IP verification.")

        # 计算IP信誉度并更新黑名单
        self.monitoring_engine.calculate_reputation()

    def print_blacklist(self):
        # 打印最终黑名单状态
        for ip, blocked in self.monitoring_engine.blacklist_filter.blacklist.items():
            status = "Blocked" if blocked else "Allowed"
            print(f"IP: {ip}, Status: {status}")


if __name__ == "__main__":
    # 处理Snort警报
    snort_alerts = [
        {'source_ip': '10.0.0.2', 'alert': 'Malicious activity detected'},
        {'source_ip': '192.168.1.2', 'alert': 'Malware detected'}
    ]

    # 处理网络数据包
    network_packets = [
        Packet('192.168.1.1', 'User data', flag='trusted', verified=True),
        Packet('10.0.0.1', 'User data', verified=True),
        Packet('10.0.0.2', 'Attempted SQL Injection', verified=False),
        Packet('192.168.1.2', 'Malware related data', verified=False)
    ]

    bsdn_filter = BSDNFilter(white_list_ips={'192.168.1.1', '192.168.1.2'},
                             conditions=[condition_example],
                             ids_signatures=[ids_signature_example])
    bsdn_filter.process_snort_alerts(snort_alerts)
    bsdn_filter.filtering_packets(network_packets)
    bsdn_filter.print_blacklist()
