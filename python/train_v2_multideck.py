import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import scarlet_gambit_rs as rs
from model import ScarletSetActorCritic, transfer_v1_to_v2

ROOT = Path(__file__).resolve().parents[2]
GDATA = json.loads((ROOT / "TooltipRemake" / "data" / "game_data.json").read_text(encoding="utf-8"))
DECKS = [(i, d["slug"]) for i, d in enumerate(GDATA["decks"])]


@torch.no_grad()
def eval_all_decks_v2(model, layout, device, n_seeds: int = 250, base_seed: int = 1_000_000):
    model.eval()
    batch = 250
    assert n_seeds % batch == 0
    results = {}
    for d_idx, slug in DECKS:
        vec = rs.ScarletVecEnv(num_envs=batch, base_seed=1, endless_mode=True, hard_prob=0.0, deck_idx=d_idx, v2_mode=True)
        fr_list, r24_list, bh_list = [], [], []
        for off in range(0, n_seeds, batch):
            seeds = [base_seed + off + i for i in range(batch)]
            obs_np, mask_np = vec.reset_seeds(seeds)
            finished = np.zeros(batch, dtype=bool)
            ep_rnd = np.zeros(batch, dtype=np.int32)
            ep_r24 = np.zeros(batch, dtype=bool)
            ep_best = np.zeros(batch, dtype=np.uint64)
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
        results[slug] = {
            "r24": float(r24.mean()),
            "mean_rnd": float(fr.mean()),
            "med_rnd": float(np.median(fr)),
            "max_rnd": int(fr.max()),
            "log10": float(np.log10(np.maximum(1.0, bh.astype(np.float64))).mean()),
            "med_hand": int(np.median(bh)),
            "max_hand": int(bh.max()),
        }
    avg_r24 = float(np.mean([v["r24"] for v in results.values()]))
    avg_rnd = float(np.mean([v["mean_rnd"] for v in results.values()]))
    avg_log10 = float(np.mean([v["log10"] for v in results.values()]))
    return {"decks": results, "r24_rate": avg_r24, "mean_round": avg_rnd, "mean_log10_best": avg_log10}


def compute_v2_reward(info: dict, prev_best_hand: np.ndarray, endless_active: np.ndarray, bust_penalty: float) -> np.ndarray:
    n = len(info["done"])
    rew = np.zeros(n, dtype=np.float32)

    # Telescoping log10 peak reward (drives Data Leak + Refreshing Approach + Final Throes + 11-slot scaling)
    cur_best = info["best_hand_score"].astype(np.float64)
    prev_f = prev_best_hand.astype(np.float64)
    improved = cur_best > prev_f
    if improved.any():
        delta_log = np.log10(cur_best[improved] + 1.0) - np.log10(prev_f[improved] + 1.0)
        rew[improved] += (2.0 * delta_log).astype(np.float32)
    prev_best_hand[:] = info["best_hand_score"]
    prev_best_hand[info["done"]] = 0

    # Gentle progression + pre-R24 survival discipline (key for unsated-curiosity's 3 plays!)
    rew += 0.05 * info["score_ratio_delta"]
    if info["won_round"].any():
        rew[info["won_round"]] += 0.15
    if info["r24_cleared"].any():
        rew[info["r24_cleared"]] += 1.0
    if info["r80_cleared"].any():
        rew[info["r80_cleared"]] += 8.0

    pre_bust = info["busted"] & (~endless_active)
    if pre_bust.any():
        rew[pre_bust] -= bust_penalty

    return rew


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=20_000_000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lr-end", type=float, default=1e-5)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--ent-end", type=float, default=0.002)
    parser.add_argument("--bust-penalty", type=float, default=4.0)
    parser.add_argument("--hard-prob", type=float, default=0.20)
    parser.add_argument("--gamma", type=float, default=0.9985)
    parser.add_argument("--gae-lambda", type=float, default=0.97)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--resume-v1", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "m2_best.pt"))
    parser.add_argument("--resume-v2", default="")
    parser.add_argument("--save-path", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "v2_latest.pt"))
    args = parser.parse_args()

    # Weighted toward hardest unseen deck (unsated-curiosity)
    deck_weights = [0.10, 0.30, 0.15, 0.15, 0.15, 0.15]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training v2 Multi-Deck Generalist on {device} | envs={args.num_envs} | steps={args.total_steps:,} | weights={deck_weights}")

    env = rs.ScarletVecEnv(
        num_envs=args.num_envs,
        base_seed=args.seed,
        endless_mode=True,
        hard_prob=args.hard_prob,
        deck_idx=0,
        v2_mode=True,
        deck_weights=deck_weights,
    )
    layout = env.obs_layout()
    model = ScarletSetActorCritic(layout).to(device)

    if args.resume_v2:
        ckpt = torch.load(args.resume_v2, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed v2 from {args.resume_v2}")
    elif args.resume_v1:
        ckpt = torch.load(args.resume_v1, map_location=device, weights_only=False)
        transfer_v1_to_v2(ckpt["model"], model)
        print(f"Weight-surgery warm-started v2 from v1 {args.resume_v1}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    N = args.num_envs
    T = args.rollout_steps
    batch_size = N * T
    num_updates = max(1, args.total_steps // batch_size)

    obs_buf = torch.zeros((T, N, layout["obs_dim"]), dtype=torch.float32, device=device)
    mask_buf = torch.zeros((T, N, layout["action_dim"]), dtype=torch.bool, device=device)
    act_buf = torch.zeros((T, N), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((T, N), dtype=torch.float32, device=device)
    done_buf = torch.zeros((T, N), dtype=torch.float32, device=device)
    val_buf = torch.zeros((T, N), dtype=torch.float32, device=device)

    obs_np, mask_np = env.observe()
    next_obs = torch.from_numpy(obs_np).to(device)
    next_mask = torch.from_numpy(mask_np).to(device)
    next_done = torch.zeros(N, dtype=torch.float32, device=device)
    prev_best_hand = np.zeros(N, dtype=np.uint64)
    endless_active = np.zeros(N, dtype=bool)

    best_score = -1.0
    t_start = time.perf_counter()
    recent_rounds = []
    recent_r24 = []
    recent_log10 = []

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        cur_lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * frac))
        cur_ent = args.ent_coef + (args.ent_end - args.ent_coef) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.eval()
        seals_used = 0
        for step in range(T):
            obs_buf[step] = next_obs
            mask_buf[step] = next_mask
            done_buf[step] = next_done

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                act, logp, _, val = model.get_action_and_value(next_obs, next_mask)
            act_buf[step] = act
            logp_buf[step] = logp
            val_buf[step] = val

            obs_np, mask_np, info = env.step(act.cpu().numpy().astype(np.int64))
            rew_np = compute_v2_reward(info, prev_best_hand, endless_active, args.bust_penalty)
            seals_used += int(info["used_seal"].sum())
            endless_active |= info["r24_cleared"]
            endless_active[info["done"]] = False

            rew_buf[step] = torch.from_numpy(rew_np).to(device)
            next_obs = torch.from_numpy(obs_np).to(device)
            next_mask = torch.from_numpy(mask_np).to(device)
            next_done = torch.from_numpy(info["done"].astype(np.float32)).to(device)

            if info["done"].any():
                d_idx = info["done"]
                recent_rounds.extend(info["ep_final_round"][d_idx].tolist())
                recent_r24.extend(info["ep_r24_cleared"][d_idx].tolist())
                recent_log10.extend(np.log10(np.maximum(1.0, info["ep_best_hand"][d_idx].astype(np.float64))).tolist())

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, next_value = model.forward(next_obs)
        adv_buf = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(N, dtype=torch.float32, device=device)
        for t in reversed(range(T)):
            if t == T - 1:
                next_nonterminal = 1.0 - next_done
                next_val = next_value
            else:
                next_nonterminal = 1.0 - done_buf[t + 1]
                next_val = val_buf[t + 1]
            delta = rew_buf[t] + args.gamma * next_val * next_nonterminal - val_buf[t]
            last_gae = delta + args.gamma * args.gae_lambda * next_nonterminal * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(batch_size, -1)
        b_mask = mask_buf.reshape(batch_size, -1)
        b_act = act_buf.reshape(batch_size)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = adv_buf.reshape(batch_size)
        b_ret = ret_buf.reshape(batch_size)
        b_val = val_buf.reshape(batch_size)

        model.train()
        inds = np.arange(batch_size)
        for _ in range(args.epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, args.minibatch):
                mb = inds[start : start + args.minibatch]
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb], b_mask[mb], b_act[mb])
                ratio = (new_logp - b_logp[mb]).exp()
                pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -0.2, 0.2)
                v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - cur_ent * ent_loss + 0.5 * v_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if upd % 5 == 0 or upd == num_updates:
            steps_done = upd * batch_size
            sps = steps_done / (time.perf_counter() - t_start)
            mr = float(np.mean(recent_rounds[-500:])) if recent_rounds else 0.0
            mr24 = float(np.mean(recent_r24[-500:])) if recent_r24 else 0.0
            ml = float(np.mean(recent_log10[-500:])) if recent_log10 else 0.0
            print(
                f"upd {upd:4d}/{num_updates} | steps={steps_done:9,d} | sps={sps:7,.0f} "
                f"| tr_rnd={mr:5.2f} | tr_r24={mr24*100:5.1f}% | tr_log10={ml:4.2f} | seals={seals_used:4d} "
                f"| ent={ent_loss.item():.3f} | lr={cur_lr:.1e}"
            )

        if upd % args.eval_every == 0 or upd == num_updates:
            ev = eval_all_decks_v2(model, layout, device, n_seeds=250)
            summary = " | ".join(
                f"{slug[:4]}:{v['r24']*100:.0f}%/R{v['mean_rnd']:.1f}"
                for _, slug in DECKS
                for v in [ev["decks"][slug]]
            )
            print(
                f"  [EVAL 6-deck] avg_r24={ev['r24_rate']*100:5.1f}% | avg_rnd={ev['mean_round']:5.2f} | avg_log10={ev['mean_log10_best']:.3f}\n"
                f"    {summary}"
            )
            comp = ev["mean_log10_best"] + 2.0 * ev["r24_rate"]
            payload = {"model": model.state_dict(), "eval": ev, "layout": layout, "steps": upd * batch_size}
            torch.save(payload, args.save_path)
            if comp >= best_score:
                best_score = comp
                torch.save(payload, str(Path(args.save_path).with_name("v2_best.pt")))


if __name__ == "__main__":
    main()