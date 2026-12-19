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

a3c_model = dict(
    capacity=500,
    max_neighbors=4,
    gamma=0.9,
    batch_size=10,
    update_global_iter=1
)
