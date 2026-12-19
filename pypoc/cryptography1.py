from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric import dh

from cryptography.hazmat.primitives.serialization import PublicFormat, Encoding
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.backends import default_backend
import os

# 模拟区块链上的公钥存储
blockchain_public_keys = {}

# 生成Diffie-Hellman参数
parameters = dh.generate_parameters(generator=2, key_size=512, backend=default_backend())

# 节点A生成密钥对并注册公钥
private_key_a = parameters.generate_private_key()
public_key_a = private_key_a.public_key()
blockchain_public_keys['node_a'] = public_key_a.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)

# 节点B生成密钥对并注册公钥
private_key_b = parameters.generate_private_key()
public_key_b = private_key_b.public_key()
blockchain_public_keys['node_b'] = public_key_b.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)

from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

# 节点A和B通过对方的公钥生成共享密钥
shared_key_a = private_key_a.exchange(public_key_b)
shared_key_b = private_key_b.exchange(public_key_a)

# 派生可用于加密的密钥
derived_key_a = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b'handshake data',
                     backend=default_backend()).derive(shared_key_a)

# 使用派生的密钥加密数据
aead = ChaCha20Poly1305(derived_key_a)
nonce = os.urandom(12)  # 随机生成Nonce
data = b"Hello, Node B!"
encrypted_data = aead.encrypt(nonce, data, None)  # 加密数据

# 数据包括加密数据、Nonce和发送者标识（在实际应用中，可能还需要包括发送者的公钥标识符）
packet = {'encrypted_data': encrypted_data, 'nonce': nonce, 'sender': 'node_a'}

# 节点B解密数据
derived_key_b = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b'handshake data',
                     backend=default_backend()).derive(shared_key_b)
aead_b = ChaCha20Poly1305(derived_key_b)
if packet['sender'] not in blockchain_public_keys:
    print("错误：发送者身份验证失败，发送者公钥未在区块链中注册。")
else:

    # 解密数据
    try:
        decrypted_data = aead_b.decrypt(packet['nonce'], packet['encrypted_data'], None)
        print("解密成功，消息内容：", decrypted_data.decode())
    except InvalidTag:
        # 如果抛出InvalidTag异常，表示认证标签不匹配，数据可能被篡改
        print("数据验证失败：认证标签不匹配，数据可能被篡改。")
    except Exception as e:
        # 其他解密错误
        print(f"解密失败：{e}")
