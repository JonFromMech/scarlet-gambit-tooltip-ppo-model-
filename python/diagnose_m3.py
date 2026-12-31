import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = rs.ScarletVecEnv(num_envs=200, base_seed=1, endless_mode=True)
layout = env.obs_layout()
model = ScarletSetActorCritic(layout).to(device)
ckpt = torch.load(Path(__file__).resolve().parent.parent / "checkpoints" / "m3_best.pt", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()

obs_np, mask_np = env.reset_seeds([2_000_000 + i for i in range(200)])
finished = np.zeros(200, dtype=bool)
ep_rounds = np.zeros(200, dtype=np.int32)
ep_r24 = np.zeros(200, dtype=bool)
ep_best = np.zeros(200, dtype=np.uint64)
act_counts = Counter()
hand_type_counts = Counter()
inf_counts_at_end = []
info_at_end = []
owned_inf_freq = Counter()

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
                elif a in (15, 16): act_counts["use_seal"] += 1
                elif 17 <= a <= 20: act_counts["buy"] += 1
                elif a == 21: act_counts["reroll"] += 1
                elif a == 22: act_counts["next_round"] += 1
                else: act_counts["sell_inf"] += 1

        g_off = layout["global_offset"]
        prev_inf_cnt = np.round(obs_np[:, g_off + 15] * 10.0)
        prev_info = np.round(obs_np[:, g_off + 11] * 50.0)
        prev_obs = obs_np.copy()

        obs_np, mask_np, info = env.step(acts)
        newly_done = info["done"] & (~finished)
        if newly_done.any():
            finished |= newly_done
            ep_rounds[newly_done] = info["ep_final_round"][newly_done]
            ep_r24[newly_done] = info["ep_r24_cleared"][newly_done]
            ep_best[newly_done] = info["ep_best_hand"][newly_done]
            inf_counts_at_end.extend(prev_inf_cnt[newly_done].tolist())
            info_at_end.extend(prev_info[newly_done].tolist())
            for idx in np.where(newly_done)[0]:
                inf_block = prev_obs[idx, inf_off : inf_off + inf_slots * inf_stride].reshape(inf_slots, inf_stride)
                for s in range(inf_slots):
                    if inf_block[s, 0] > 0.5:
                        inf_id = int(np.argmax(inf_block[s, 1 : 1 + n_inf]))
                        owned_inf_freq[inf_slugs[inf_id]] += 1

print("200-seed Endless | R24:", f"{ep_r24.mean()*100:.1f}%", "| mean_rnd:", f"{ep_rounds.mean():.2f}", "| med:", np.median(ep_rounds), "| max_rnd:", int(ep_rounds.max()))
print("Best single hand (max / median):", f"{int(ep_best.max()):,}", "/", f"{int(np.median(ep_best)):,}")
print("Action counts:", dict(act_counts))
print("Played hand types:", hand_type_counts.most_common())
print("Avg informants at end:", f"{np.mean(inf_counts_at_end):.2f}", "| Avg info:", f"{np.mean(info_at_end):.1f}")
print("Top owned informants:", owned_inf_freq.most_common(15))
