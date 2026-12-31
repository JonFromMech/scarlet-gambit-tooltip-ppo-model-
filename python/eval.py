import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import numpy as np
import torch
import scarlet_gambit_rs as rs
from model import ScarletSetActorCritic


@torch.no_grad()
def evaluate_model(model: ScarletSetActorCritic, device: torch.device, n_seeds: int = 1000, base_seed: int = 1_000_000, endless: bool = False):
    model.eval()
    batch = 250
    assert n_seeds % batch == 0
    vec = rs.ScarletVecEnv(num_envs=batch, base_seed=1, endless_mode=endless)

    final_rounds = []
    r24_clears = []
    best_hands = []
    total_scores = []

    for offset in range(0, n_seeds, batch):
        seeds = [base_seed + offset + i for i in range(batch)]
        obs_np, mask_np = vec.reset_seeds(seeds)
        finished = np.zeros(batch, dtype=bool)
        ep_rnd = np.zeros(batch, dtype=np.int32)
        ep_r24 = np.zeros(batch, dtype=bool)
        ep_best = np.zeros(batch, dtype=np.uint64)
        ep_tot = np.zeros(batch, dtype=np.uint64)

        while not finished.all():
            obs_t = torch.from_numpy(obs_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            acts = model.act_deterministic(obs_t, mask_t).cpu().numpy().astype(np.int64)
            obs_np, mask_np, info = vec.step(acts)

            newly_done = info["done"] & (~finished)
            if newly_done.any():
                finished |= newly_done
                ep_rnd[newly_done] = info["ep_final_round"][newly_done]
                ep_r24[newly_done] = info["ep_r24_cleared"][newly_done]
                ep_best[newly_done] = info["ep_best_hand"][newly_done]
                ep_tot[newly_done] = info["ep_total_score"][newly_done]

        final_rounds.append(ep_rnd)
        r24_clears.append(ep_r24)
        best_hands.append(ep_best)
        total_scores.append(ep_tot)

    fr = np.concatenate(final_rounds)
    r24 = np.concatenate(r24_clears)
    bh = np.concatenate(best_hands)
    ts = np.concatenate(total_scores)

    stats = {
        "n_seeds": n_seeds,
        "r24_rate": float(r24.mean()),
        "mean_round": float(fr.mean()),
        "median_round": float(np.median(fr)),
        "p90_round": float(np.percentile(fr, 90)),
        "max_round": int(fr.max()),
        "r4_survive": float(((fr > 4) | r24).mean()),
        "r14_survive": float(((fr > 14) | r24).mean()),
        "r20_survive": float(((fr > 20) | r24).mean()),
        "mean_best_hand": float(bh.mean()),
        "mean_log10_best": float(np.log10(np.maximum(1.0, bh.astype(np.float64))).mean()),
        "median_best_hand": int(np.median(bh)),
        "p90_best_hand": int(np.percentile(bh, 90)),
        "p99_best_hand": int(np.percentile(bh, 99)),
        "max_best_hand": int(bh.max()),
        "mean_total": float(ts.mean()),
    }
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--endless", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = rs.ScarletVecEnv(1, 1, args.endless)
    model = ScarletSetActorCritic(env.obs_layout()).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    res = evaluate_model(model, device, n_seeds=args.seeds, endless=args.endless)
    print(res)