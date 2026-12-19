'''
Fetches configuration for simulation
'''
intro_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.798,
    batch_size=30,
    eps_start=0.8,
    eps_end=0.15,
    eps_decay=200,
    net_tick=300
)

surgeon_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.798,
    batch_size=30,
    eps_start=0.8,
    eps_end=0.25,
    eps_decay=400,
    net_tick=300
)

'''
a3c_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.90,
    batch_size=10,
    update_global_iter=1
)

'''
a3c_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.90,
    batch_size=7,
    update_global_iter=1
)

a3cbc_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.90,
    batch_size=7,
    update_global_iter=1
)

dfl_a3cbc_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.90,
    batch_size=7
)

'''
a3cbc_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.80,
    batch_size=55,
    update_global_iter=1
)
'''

sac_model = dict(
    capacity=2000,
    max_neighbors=4,
    gamma=0.99,
    batch_size=32,
    min_memory_size=100,
    lr_pi=0.0005,
    lr_q=0.0005,
    lr_alpha=0.001,
    tau=0.01,
    target_entropy=-4.0
)
