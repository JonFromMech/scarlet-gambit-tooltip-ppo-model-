import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import scarlet_gambit_rs as rs
from model import ScarletSetActorCritic

gdata = json.loads((Path(__file__).resolve().parents[2] / "TooltipRemake" / "data" / "game_data.json").read_text(encoding="utf-8"))
inf_slugs = [x["slug"] for x in gdata["informants"]]
hand_slugs = [x["slug"] for x in gdata["hands"]]
seal_slugs = [x["slug"] for x in gdata["seals"]]

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "m2_best.pt"))
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = rs.ScarletVecEnv(num_envs=200, base_seed=1, endless_mode=True)
layout = env.obs_layout()
model = ScarletSetActorCritic(layout).to(device)
ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()

seeds = [2_000_000 + i for i in range(200)]
obs_np, mask_np = env.reset_seeds(seeds)
finished = np.zeros(200, dtype=bool)
ep_rounds = np.zeros(200, dtype=np.int32)
ep_r24 = np.zeros(200, dtype=bool)
ep_best = np.zeros(200, dtype=np.uint64)
act_counts = Counter()
hand_type_counts = Counter()
owned_inf_freq = Counter()
used_seal_freq = Counter()
bought_seal_freq = Counter()
shop_off = layout['shop_offset']
shop_stride = layout['shop_stride']
seal_off = layout['seal_offset']
seal_stride = layout['seal_stride']
n_seals = layout['n_seals']
top_runs = []

inf_off = layout["inf_offset"]
inf_slots = layout["inf_slots"]
inf_stride = layout["inf_stride"]
n_inf = layout["n_inf"]
prev_off = layout["preview_offset"]

with torch.no_grad():
    while not finished.all():
        obs_t = torch.from_numpy(obs_np).to(device)
        mask_t = torch.from_numpy(mask_np).to(device)
        acts = model.act_deterministic(obs_t, mask_t).cpu().numpy().astype(np.int64)
        for i, a in enumerate(acts):
            if not finished[i]:
                if a < 13: act_counts["pick_card"] += 1
                elif a == 13:
                    act_counts["play"] += 1
                    ht = int(np.argmax(obs_np[i, prev_off + 1 : prev_off + 10]))
                    hand_type_counts[hand_slugs[ht]] += 1
                elif a == 14: act_counts["discard"] += 1
                elif a in (15, 16):
                    act_counts["use_seal"] += 1
                    so = seal_off + (a - 15) * seal_stride
                    used_seal_freq[seal_slugs[int(np.argmax(obs_np[i, so + 1 : so + 1 + n_seals]))]] += 1
                elif 17 <= a <= 20:
                    act_counts["buy"] += 1
                    oo = shop_off + (a - 17) * shop_stride
                    if int(np.argmax(obs_np[i, oo : oo + 4])) == 2:
                        item_idx = int(np.argmax(obs_np[i, oo + 4 : oo + 4 + n_inf + n_seals + 9]))
                        bought_seal_freq[seal_slugs[item_idx - n_inf]] += 1
                elif a == 21: act_counts["reroll"] += 1
                elif a == 22: act_counts["next_round"] += 1
                else: act_counts["sell_inf"] += 1

        prev_obs = obs_np.copy()
        obs_np, mask_np, info = env.step(acts)
        newly_done = info["done"] & (~finished)
        if newly_done.any():
            finished |= newly_done
            ep_rounds[newly_done] = info["ep_final_round"][newly_done]
            ep_r24[newly_done] = info["ep_r24_cleared"][newly_done]
            ep_best[newly_done] = info["ep_best_hand"][newly_done]
            for idx in np.where(newly_done)[0]:
                inf_block = prev_obs[idx, inf_off : inf_off + inf_slots * inf_stride].reshape(inf_slots, inf_stride)
                roster = []
                for s in range(inf_slots):
                    if inf_block[s, 0] > 0.5:
                        slug = inf_slugs[int(np.argmax(inf_block[s, 1 : 1 + n_inf]))]
                        owned_inf_freq[slug] += 1
                        roster.append(slug)
                top_runs.append((int(ep_best[idx]), int(ep_rounds[idx]), seeds[idx], roster))

log10_vals = np.log10(np.maximum(1.0, ep_best.astype(np.float64)))
print(f"200-seed M2 Diag ({Path(args.ckpt).name}) | log10={log10_vals.mean():.3f} | R24={ep_r24.mean()*100:.1f}% | mean_rnd={ep_rounds.mean():.2f}")
print(f"Best hand: med={int(np.median(ep_best)):,} | p90={int(np.percentile(ep_best,90)):,} | max={int(ep_best.max()):,}")
print("Action counts:", dict(act_counts))
print("Played hand types:", hand_type_counts.most_common())
print("Top owned informants:", owned_inf_freq.most_common(15))
print("Used seals:", used_seal_freq.most_common(15))
print("Bought seals:", bought_seal_freq.most_common(15))
print("Top 5 single-hand runs:")
for sc, rnd, sd, roster in sorted(top_runs, reverse=True)[:5]:
    print(f"  hand={sc:,} | rnd={rnd} | seed={sd} | {roster}")