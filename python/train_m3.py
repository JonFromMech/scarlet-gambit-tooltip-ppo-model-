import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import scarlet_gambit_rs as rs
from model import ScarletSetActorCritic
from eval import evaluate_model


def compute_m3_reward(info: dict, endless_active: np.ndarray, bust_penalty: float, seal_bonus: float) -> np.ndarray:
    n = len(info["done"])
    rew = np.zeros(n, dtype=np.float32)

    pre_r24 = ~endless_active
    in_endless = endless_active

    # Intra-round progress shaping
    rew[pre_r24] += 0.40 * info["score_ratio_delta"][pre_r24]
    rew[in_endless] += 0.50 * info["score_ratio_delta"][in_endless]

    # Round clear rewards
    won = info["won_round"]
    if won.any():
        won_pre = won & pre_r24
        if won_pre.any():
            interest = np.minimum(5, info["info"][won_pre] // 5).astype(np.float32)
            rew[won_pre] += 1.0 + 0.06 * info["plays_left"][won_pre] + 0.015 * interest
        won_end = won & in_endless
        if won_end.any():
            rew[won_end] += 2.0 + 0.08 * info["plays_left"][won_end]

    # Milestone / terminal rewards
    r24 = info["r24_cleared"]
    if r24.any():
        rew[r24] += 10.0

    r80 = info["r80_cleared"]
    if r80.any():
        rew[r80] += 25.0

    # Only penalize busting BEFORE clearing R24
    pre_bust = info["busted"] & pre_r24
    if pre_bust.any():
        rew[pre_bust] -= bust_penalty

    if seal_bonus != 0.0 and info["used_seal"].any():
        rew[info["used_seal"]] += seal_bonus

    return rew


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=15_000_000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--lr-end", type=float, default=8e-6)
    parser.add_argument("--ent-coef", type=float, default=0.008)
    parser.add_argument("--ent-end", type=float, default=0.0015)
    parser.add_argument("--bust-penalty", type=float, default=10.0)
    parser.add_argument("--hard-prob", type=float, default=0.20)
    parser.add_argument("--seal-bonus", type=float, default=0.06)
    parser.add_argument("--min-r24-gate", type=float, default=0.87)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.96)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=555666777)
    parser.add_argument("--resume", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "m1_907.pt"))
    parser.add_argument("--save-path", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "m3_latest.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Training Modality 3 (Endless R25-R80) on device={device} | envs={args.num_envs} | steps={args.total_steps:,} "
        f"| lr={args.lr}->{args.lr_end} | ent={args.ent_coef}->{args.ent_end} | hard_prob={args.hard_prob}"
    )

    env = rs.ScarletVecEnv(num_envs=args.num_envs, base_seed=args.seed, endless_mode=True, hard_prob=args.hard_prob)
    layout = env.obs_layout()
    model = ScarletSetActorCritic(layout).to(device)

    ckpt = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"Warm-started from {args.resume}")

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
    endless_active = np.zeros(N, dtype=bool)

    best_gated_round = -1.0
    t_start = time.perf_counter()
    recent_rounds = []
    recent_r24 = []

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        cur_lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * frac))
        cur_ent = args.ent_coef + (args.ent_end - args.ent_coef) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.eval()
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
            rew_np = compute_m3_reward(info, endless_active, args.bust_penalty, args.seal_bonus)

            # Update endless tracker AFTER reward computation (r24_cleared flips endless ON, done resets OFF)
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
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()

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
            print(
                f"upd {upd:4d}/{num_updates} | steps={steps_done:9,d} | sps={sps:7,.0f} "
                f"| train_rnd={mr:5.2f} | train_r24={mr24*100:5.1f}% | ent={ent_loss.item():.3f} | lr={cur_lr:.1e}"
            )

        if upd % args.eval_every == 0 or upd == num_updates:
            ev = evaluate_model(model, device, n_seeds=1000, endless=True)
            print(
                f"  [EVAL 1k Endless] r24={ev['r24_rate']*100:5.1f}% | mean_rnd={ev['mean_round']:5.2f} "
                f"| med={ev['median_round']:4.1f} | p90={ev['p90_round']:4.1f} | max={ev['max_round']:2d} "
                f"| max_hand={ev['max_best_hand']:,}"
            )
            torch.save({"model": model.state_dict(), "eval": ev, "steps": upd * batch_size}, args.save_path)
            if ev["r24_rate"] >= args.min_r24_gate and ev["mean_round"] >= best_gated_round:
                best_gated_round = ev["mean_round"]
                best_path = str(Path(args.save_path).with_name("m3_best.pt"))
                torch.save({"model": model.state_dict(), "eval": ev, "steps": upd * batch_size}, best_path)


if __name__ == "__main__":
    main()