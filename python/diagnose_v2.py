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

ROOT = Path(__file__).resolve().parents[2]
GDATA = json.loads((ROOT / "TooltipRemake" / "data" / "game_data.json").read_text(encoding="utf-8"))
inf_slugs = [x["slug"] for x in GDATA["informants"]]
hand_slugs = [x["slug"] for x in GDATA["hands"]]
seal_slugs = [x["slug"] for x in GDATA["seals"]]

ckpt_path = ROOT / "ScarletGambitRL" / "checkpoints" / "v2_best.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
layout = ckpt["layout"]
model = ScarletSetActorCritic(layout).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

inf_off, inf_slots, inf_stride, n_inf = layout["inf_offset"], layout["inf_slots"], layout["inf_stride"], layout["n_inf"]
seal_off, seal_stride, n_seals = layout["seal_offset"], layout["seal_stride"], layout["n_seals"]
prev_off = layout["preview_offset"]

for d_idx, slug in [(0, "lone-thorn"), (1, "unsated-curiosity"), (5, "pure-of-heart")]:
    vec = rs.ScarletVecEnv(num_envs=200, base_seed=1, endless_mode=True, hard_prob=0.0, deck_idx=d_idx, v2_mode=True)
    obs_np, mask_np = vec.reset_seeds([2_000_000 + i for i in range(200)])
    finished = np.zeros(200, dtype=bool)
    ep_rnd = np.zeros(200, dtype=np.int32)
    ep_r24 = np.zeros(200, dtype=bool)
    ep_best = np.zeros(200, dtype=np.uint64)
    hands = Counter()
    seals = Counter()
    infs = Counter()
    max_inf_seen = 0
    end_infs = []
    with torch.no_grad():
        while not finished.all():
            obs_t = torch.from_numpy(obs_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            acts = model.act_deterministic(obs_t, mask_t).cpu().numpy().astype(np.int64)
            for i, a in enumerate(acts):
                if finished[i]:
                    continue
                if a == 13:
                    hands[hand_slugs[int(np.argmax(obs_np[i, prev_off + 1 : prev_off + 10]))]] += 1
                elif a in (15, 16):
                    so = seal_off + (a - 15) * seal_stride
                    seals[seal_slugs[int(np.argmax(obs_np[i, so + 1 : so + 1 + n_seals]))]] += 1
            prev_obs = obs_np.copy()
            obs_np, mask_np, info = vec.step(acts)
            nd = info["done"] & (~finished)
            if nd.any():
                finished |= nd
                ep_rnd[nd] = info["ep_final_round"][nd]
                ep_r24[nd] = info["ep_r24_cleared"][nd]
                ep_best[nd] = info["ep_best_hand"][nd]
                for idx in np.where(nd)[0]:
                    ib = prev_obs[idx, inf_off : inf_off + inf_slots * inf_stride].reshape(inf_slots, inf_stride)
                    cnt = 0
                    for s in range(inf_slots):
                        if ib[s, 0] > 0.5:
                            cnt += 1
                            infs[inf_slugs[int(np.argmax(ib[s, 1 : 1 + n_inf]))]] += 1
                    end_infs.append(cnt)
                    max_inf_seen = max(max_inf_seen, cnt)
    print(f"\n--- v2_best.pt on {slug} (200 seeds) ---")
    print(f"R24={ep_r24.mean()*100:.1f}% | MeanR={ep_rnd.mean():.2f} | MaxR={int(ep_rnd.max())} | MaxHand={int(ep_best.max()):,} | EndInf avg={np.mean(end_infs):.2f} max={max_inf_seen}")
    print("Top hands:", hands.most_common(5))
    print("Top seals:", seals.most_common(6))
    print("Top infs: ", infs.most_common(8))