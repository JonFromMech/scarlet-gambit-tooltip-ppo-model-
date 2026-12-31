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


def compute_m1_reward(info: dict, bust_penalty: float, seal_bonus: float) -> np.ndarray:
    n = len(info["done"])
    rew = np.zeros(n, dtype=np.float32)
    rew += 0.40 * info["score_ratio_delta"]
    won = info["won_round"]
    if won.any():
        interest = np.minimum(5, info["info"] // 5).astype(np.float32)
        rew[won] += 1.0 + 0.06 * info["plays_left"][won] + 0.015 * interest[won]
    r24 = info["r24_cleared"]
    if r24.any():
        rew[r24] += 10.0
    bust = info["busted"]
    if bust.any():
        rew[bust] -= bust_penalty
    if seal_bonus != 0.0 and info["used_seal"].any():
        rew[info["used_seal"]] += seal_bonus
    return rew


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=15_000_000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--ent-end", type=float, default=0.015)
    parser.add_argument("--bust-penalty", type=float, default=2.0)
    parser.add_argument("--hard-prob", type=float, default=0.0)
    parser.add_argument("--seal-bonus", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.96)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--resume", default="")
    parser.add_argument("--save-path", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "m1_latest.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Training Modality 1 on device={device} | envs={args.num_envs} | steps={args.total_steps:,} "
        f"| lr={args.lr}->{args.lr_end} | ent={args.ent_coef}->{args.ent_end} | bust={args.bust_penalty}"
    )

    env = rs.ScarletVecEnv(num_envs=args.num_envs, base_seed=args.seed, endless_mode=False, hard_prob=args.hard_prob)
    layout = env.obs_layout()
    model = ScarletSetActorCritic(layout).to(device)
    best_r24_rate = -1.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        best_r24_rate = float(ckpt.get("eval", {}).get("r24_rate", -1.0))
        print(f"Resumed from {args.resume} (prev best r24={best_r24_rate*100:.1f}%)")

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
            rew_np = compute_m1_reward(info, args.bust_penalty, args.seal_bonus)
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
                f"| train_round={mr:5.2f} | train_r24={mr24*100:5.1f}% | ent={ent_loss.item():.3f} | lr={cur_lr:.1e}"
            )

        if upd % args.eval_every == 0 or upd == num_updates:
            ev = evaluate_model(model, device, n_seeds=1000, endless=False)
            print(
                f"  [EVAL 1k held-out] r24={ev['r24_rate']*100:5.1f}% | mean_rnd={ev['mean_round']:5.2f} "
                f"| med={ev['median_round']:4.1f} | p90={ev['p90_round']:4.1f} "
                f"| R4={ev['r4_survive']*100:5.1f}% | R14={ev['r14_survive']*100:5.1f}% | R20={ev['r20_survive']*100:5.1f}%"
            )
            torch.save({"model": model.state_dict(), "eval": ev, "steps": upd * batch_size}, args.save_path)
            if ev["r24_rate"] >= best_r24_rate:
                best_r24_rate = ev["r24_rate"]
                best_path = str(Path(args.save_path).with_name("m1_best.pt"))
                torch.save({"model": model.state_dict(), "eval": ev, "steps": upd * batch_size}, best_path)


if __name__ == "__main__":
    main()