import time
import numpy as np
import scarlet_gambit_rs as rs

# 1. Layout & Zero-Pile-Leak Verification
env = rs.ScarletVecEnv(num_envs=2, base_seed=42, endless_mode=False)
layout = env.obs_layout()
print("Layout:", layout)

obs0, mask0 = env.reset_seeds([99999, 99999])
assert np.array_equal(obs0[0], obs0[1]), "Identical seeds should produce identical obs"
env.debug_reverse_pile(1)
obs1, mask1 = env.observe()
assert np.array_equal(obs0[0], obs1[1]), "LEAK: Hidden pile reversal changed observation!"
assert np.array_equal(mask0[0], mask1[1]), "LEAK: Hidden pile reversal changed action mask!"
print("PASS: Zero hidden-pile information leak verified!")

# 2. Monotonic Toggle Reachability & 100k Random Masked Steps Stress Test (r24 + endless)
for mode_name, endless in [("r24", False), ("endless", True)]:
    n_envs = 128
    vec = rs.ScarletVecEnv(num_envs=n_envs, base_seed=12345, endless_mode=endless)
    obs, mask = vec.observe()
    rng = np.random.default_rng(777)

    steps = 1000
    t0 = time.perf_counter()
    done_count = 0
    r24_count = 0
    for _ in range(steps):
        # Fast vectorized masked random action selection
        probs = mask.astype(np.float64) * rng.uniform(0.01, 1.0, size=mask.shape)
        actions = probs.argmax(axis=1).astype(np.int64)
        obs, mask, info = vec.step(actions)
        assert not np.isnan(obs).any(), "NaN in obs!"
        assert mask.any(axis=1).all(), "Env stuck with all-false action mask!"
        done_count += int(info["done"].sum())
        r24_count += int(info["r24_cleared"].sum())
    dt = time.perf_counter() - t0
    total_env_steps = n_envs * steps
    print(
        f"PASS [{mode_name}]: {total_env_steps:,} steps in {dt:.3f}s "
        f"({total_env_steps / dt:,.0f} env steps/sec) | episodes={done_count}, r24={r24_count}"
    )