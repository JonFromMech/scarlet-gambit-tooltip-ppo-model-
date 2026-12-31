import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import scarlet_gambit_rs as rs
from model import ScarletSetActorCritic

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "ScarletGambitRL" / "checkpoints"
GDATA = json.loads((ROOT / "TooltipRemake" / "data" / "game_data.json").read_text(encoding="utf-8"))
DECKS = [(i, d["slug"], d["name"]) for i, d in enumerate(GDATA["decks"])]

N_SEEDS = 500
BASE_SEED = 1_000_000
BATCH = 250


@torch.no_grad()
def eval_on_deck(model, device, deck_idx: int, v2_mode: bool):
    vec = rs.ScarletVecEnv(num_envs=BATCH, base_seed=1, endless_mode=True, hard_prob=0.0, deck_idx=deck_idx, v2_mode=v2_mode)
    fr_list, r24_list, bh_list = [], [], []
    for off in range(0, N_SEEDS, BATCH):
        seeds = [BASE_SEED + off + i for i in range(BATCH)]
        obs_np, mask_np = vec.reset_seeds(seeds)
        finished = np.zeros(BATCH, dtype=bool)
        ep_rnd = np.zeros(BATCH, dtype=np.int32)
        ep_r24 = np.zeros(BATCH, dtype=bool)
        ep_best = np.zeros(BATCH, dtype=np.uint64)
        while not finished.all():
            obs_t = torch.from_numpy(obs_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                acts = model.act_deterministic(obs_t, mask_t).cpu().numpy().astype(np.int64)
            obs_np, mask_np, info = vec.step(acts)
            nd = info["done"] & (~finished)
            if nd.any():
                finished |= nd
                ep_rnd[nd] = info["ep_final_round"][nd]
                ep_r24[nd] = info["ep_r24_cleared"][nd]
                ep_best[nd] = info["ep_best_hand"][nd]
        fr_list.append(ep_rnd)
        r24_list.append(ep_r24)
        bh_list.append(ep_best)

    fr = np.concatenate(fr_list)
    r24 = np.concatenate(r24_list)
    bh = np.concatenate(bh_list)
    return {
        "r24": float(r24.mean()),
        "mean_rnd": float(fr.mean()),
        "med_rnd": float(np.median(fr)),
        "max_rnd": int(fr.max()),
        "log10": float(np.log10(np.maximum(1.0, bh.astype(np.float64))).mean()),
        "med_hand": int(np.median(bh)),
        "max_hand": int(bh.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["m2_best.pt", "v2_best.pt"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v1_layout = rs.ScarletVecEnv(1, 1, True, 0.0, 0, False).obs_layout()

    for m_name in args.models:
        p = CKPT_DIR / m_name
        if not p.is_file():
            continue
        ckpt = torch.load(p, map_location=device, weights_only=False)
        layout = ckpt.get("layout") or v1_layout
        v2_mode = bool(layout.get("v2_mode", False))
        model = ScarletSetActorCritic(layout).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        tag = "v2" if v2_mode else "v1"
        print(f"\n=== {m_name} [{tag}] ({N_SEEDS} seeds/deck, Endless) ===")
        print(f"{'Deck':<20} | {'R24%':>6} | {'MeanR':>6} | {'MedR':>5} | {'MaxR':>4} | {'log10':>6} | {'MedHand':>15} | {'MaxHand':>16}")
        print("-" * 98)
        rows = []
        for d_idx, slug, _name in DECKS:
            r = eval_on_deck(model, device, d_idx, v2_mode)
            rows.append(r)
            print(
                f"{slug:<20} | {r['r24']*100:5.1f}% | {r['mean_rnd']:6.2f} | {r['med_rnd']:5.1f} | {r['max_rnd']:4d} "
                f"| {r['log10']:6.3f} | {r['med_hand']:>15,} | {r['max_hand']:>16,}"
            )
        print("-" * 98)
        print(
            f"{'6-DECK MEAN':<20} | {np.mean([x['r24'] for x in rows])*100:5.1f}% | {np.mean([x['mean_rnd'] for x in rows]):6.2f} | "
            f"{np.mean([x['med_rnd'] for x in rows]):5.1f} | {max(x['max_rnd'] for x in rows):4d} | {np.mean([x['log10'] for x in rows]):6.3f} |"
        )


if __name__ == "__main__":
    main()