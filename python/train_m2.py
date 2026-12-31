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


def compute_m2_reward(
    info: dict,
    prev_best_hand: np.ndarray,
    seal_bonus: float,
    round_bonus: float,
) -> np.ndarray:
    n = len(info["done"])
    rew = np.zeros(n, dtype=np.float32)

    cur_best = info["best_hand_score"].astype(np.float64)
    prev_f = prev_best_hand.astype(np.float64)
    improved = cur_best > prev_f
    if improved.any():
        delta_log = np.log10(cur_best[improved] + 1.0) - np.log10(prev_f[improved] + 1.0)
        rew[improved] += (2.0 * delta_log).astype(np.float32)

    # Update tracker cleanly (reset to 0 for finished envs)
    prev_best_hand[:] = info["best_hand_score"]
    prev_best_hand[info["done"]] = 0

    # Gentle progression nudge so the policy climbs into late shops
    rew += 0.04 * info["score_ratio_delta"]
    if round_bonus > 0.0 and info["won_round"].any():
        rew[info["won_round"]] += round_bonus
    if info["r24_cleared"].any():
        rew[info["r24_cleared"]] += 0.50
    if info["r80_cleared"].any():
        rew[info["r80_cleared"]] += 5.0

    # Decaying seal exploration nudge (m1/m3 both had use_seal=0)
    if seal_bonus > 0.0 and info["used_seal"].any():
        rew[info["used_seal"]] += seal_bonus

    return rew


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=15_000_000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lr-end", type=float, default=1e-5)
    parser.add_argument("--ent-coef", type=float, default=0.020)
    parser.add_argument("--ent-end", type=float, default=0.003)
    parser.add_argument("--seal-bonus", type=float, default=0.12)
    parser.add_argument("--seal-bonus-end", type=float, default=0.0)
    parser.add_argument("--round-bonus", type=float, default=0.10)
    parser.add_argument("--gamma", type=float, default=0.9985)
    parser.add_argument("--gae-lambda", type=float, default=0.97)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--resume", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "m3_best.pt"))
    parser.add_argument("--save-path", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "m2_latest.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Training Modality 2 (Max Single-Hand) on device={device} | envs={args.num_envs} | steps={args.total_steps:,} "
        f"| lr={args.lr}->{args.lr_end} | ent={args.ent_coef}->{args.ent_end} | seal={args.seal_bonus}->{args.seal_bonus_end}"
    )

    env = rs.ScarletVecEnv(num_envs=args.num_envs, base_seed=args.seed, endless_mode=True, hard_prob=0.0)
    layout = env.obs_layout()
    model = ScarletSetActorCritic(layout).to(device)

    if args.resume:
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
    prev_best_hand = np.zeros(N, dtype=np.uint64)

    best_log10 = -1.0
    best_peak_hand = 0
    t_start = time.perf_counter()
    recent_rounds = []
    recent_best_log10 = []
    recent_seals = 0

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        cur_lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * frac))
        cur_ent = args.ent_coef + (args.ent_end - args.ent_coef) * frac
        cur_seal = args.seal_bonus + (args.seal_bonus_end - args.seal_bonus) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.eval()
        recent_seals = 0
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
            rew_np = compute_m2_reward(info, prev_best_hand, cur_seal, args.round_bonus)
            recent_seals += int(info["used_seal"].sum())

            rew_buf[step] = torch.from_numpy(rew_np).to(device)
            next_obs = torch.from_numpy(obs_np).to(device)
            next_mask = torch.from_numpy(mask_np).to(device)
            next_done = torch.from_numpy(info["done"].astype(np.float32)).to(device)

            if info["done"].any():
                d_idx = info["done"]
                recent_rounds.extend(info["ep_final_round"][d_idx].tolist())
                ep_b = info["ep_best_hand"][d_idx].astype(np.float64)
                recent_best_log10.extend(np.log10(np.maximum(1.0, ep_b)).tolist())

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
            ml = float(np.mean(recent_best_log10[-500:])) if recent_best_log10 else 0.0
            print(
                f"upd {upd:4d}/{num_updates} | steps={steps_done:9,d} | sps={sps:7,.0f} "
                f"| tr_rnd={mr:5.2f} | tr_log10={ml:4.2f} | seals={recent_seals:4d} "
                f"| ent={ent_loss.item():.3f} | lr={cur_lr:.1e} | sb={cur_seal:.3f}"
            )

        if upd % args.eval_every == 0 or upd == num_updates:
            ev = evaluate_model(model, device, n_seeds=1000, endless=True)
            print(
                f"  [EVAL 1k M2] log10={ev['mean_log10_best']:.3f} | med_hand={ev['median_best_hand']:,} "
                f"| p90={ev['p90_best_hand']:,} | p99={ev['p99_best_hand']:,} | max={ev['max_best_hand']:,} "
                f"| r24={ev['r24_rate']*100:5.1f}% | rnd={ev['mean_round']:5.2f}"
            )
            torch.save({"model": model.state_dict(), "eval": ev, "steps": upd * batch_size}, args.save_path)
            if ev["mean_log10_best"] >= best_log10:
                best_log10 = ev["mean_log10_best"]
                torch.save(
                    {"model": model.state_dict(), "eval": ev, "steps": upd * batch_size},
                    str(Path(args.save_path).with_name("m2_best.pt")),
                )
            if ev["max_best_hand"] > best_peak_hand:
                best_peak_hand = ev["max_best_hand"]
                torch.save(
                    {"model": model.state_dict(), "eval": ev, "steps": upd * batch_size},
                    str(Path(args.save_path).with_name("m2_peak.pt")),
                )


if __name__ == "__main__":
    main()