import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import numpy as np
import torch
import scarlet_gambit_rs as rs
from model import ScarletSetActorCritic

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "ScarletGambitRL" / "checkpoints"
GAME_DATA = json.loads((ROOT / "TooltipRemake" / "data" / "game_data.json").read_text(encoding="utf-8"))
DEFAULT_CKPT = "m3_best.pt" if (CKPT_DIR / "m3_best.pt").is_file() else "m1_907.pt"


def describe_action(act: int, obs: np.ndarray, layout: dict) -> str:
    if act < 13:
        ranks = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]
        suits = ["Rose", "Moon", "Feather", "Snow"]
        base = act * layout["card_dim"]
        if obs[base + 18 + 4] > 0.5:
            return f"Pick Chaos [{act + 1}]"
        r = ranks[int(np.argmax(obs[base + 1 : base + 14]))]
        s = suits[int(np.argmax(obs[base + 14 : base + 18]))]
        return f"Pick {r} of {s}"
    if act == 13:
        return "Play hand"
    if act == 14:
        return "Discard selected"
    if act in (15, 16):
        slot = act - 15
        s_off = layout["seal_offset"] + slot * layout["seal_stride"]
        sid = int(np.argmax(obs[s_off + 1 : s_off + 1 + layout["n_seals"]]))
        return f"Use Seal: {GAME_DATA['seals'][sid]['name']}"
    if 17 <= act <= 20:
        slot = act - 17
        o_off = layout["shop_offset"] + slot * layout["shop_stride"]
        kind = int(np.argmax(obs[o_off : o_off + 4]))
        item_vec = obs[o_off + 4 : o_off + 4 + layout["n_inf"] + layout["n_seals"] + 9]
        idx = int(np.argmax(item_vec))
        if kind == 1:
            return f"Buy {GAME_DATA['informants'][idx]['name']}"
        if kind == 2:
            return f"Buy Seal {GAME_DATA['seals'][idx - layout['n_inf']]['name']}"
        if kind == 3:
            return f"Buy {GAME_DATA['hands'][idx - layout['n_inf'] - layout['n_seals']]['drink']}"
        return f"Buy slot {slot}"
    if act == 21:
        return "Reroll shop"
    if act == 22:
        return "Next round"
    slot = act - 23
    i_off = layout["inf_offset"] + slot * layout["inf_stride"]
    iid = int(np.argmax(obs[i_off + 1 : i_off + 1 + layout["n_inf"]]))
    return f"Sell {GAME_DATA['informants'][iid]['name']}"


def build_exec_target(act: int, sorted_idx: list[int], inf_slugs: list[str], seal_slugs: list[str]) -> dict:
    if act < 13:
        return {"kind": "pick", "vis_idx": act, "orig_idx": int(sorted_idx[act])}
    if act == 13:
        return {"kind": "play"}
    if act == 14:
        return {"kind": "throw"}
    if act in (15, 16):
        slot = act - 15
        return {"kind": "seal", "slot": slot, "slug": seal_slugs[slot]}
    if 17 <= act <= 20:
        return {"kind": "buy", "slot": act - 17}
    if act == 21:
        return {"kind": "refresh"}
    if act == 22:
        return {"kind": "next"}
    slot = act - 23
    return {"kind": "sell", "slot": slot, "slug": inf_slugs[slot]}


def observe_from_payload(body: dict, v2_mode: bool = False):
    sel_mask = int(body.get("selectedOrigMask", 0))
    last_vis = int(body.get("lastVisPicked", -1))

    if body.get("mode") == "table":
        tbl = body["table"]
        plan = tbl["b"]["plan"]
        run = tbl["b"]["run"]
        raw_pile = tbl.get("pile", 0)
        pile_len = len(raw_pile) if isinstance(raw_pile, list) else int(raw_pile)
        grown = [(str(k), float(v)) for k, v in (run.get("w") or {}).items()]
        inf_eff = [(str(k), str(v)) for k, v in (run.get("e") or {}).items()]
        trail_after = [int(x) for x in (body.get("trailAfter") or [])]

        tbl_seed = int(tbl.get("seed") or body.get("seed") or 0)
        obs_l, mask_l, sorted_idx, inf_slugs, seal_slugs, phase = rs.agent_observe_from_table(
            seed=tbl_seed,
            deck_slug=str(plan["d"]),
            inf_slugs=[str(x) for x in plan.get("i", [])],
            seal_slugs=[str(x) for x in plan.get("s", [])],
            round=int(run["r"]),
            info=int(run["m"]),
            plays=int(run["p"]),
            discards=int(run["q"]),
            round_score=int(run["y"]),
            hand_ids=[str(x) for x in run.get("h", [])],
            played_discarded_ids=[str(x) for x in run.get("x", [])],
            hand_levels=[int(x) for x in run["v"]],
            offers=[str(x) for x in run["o"]],
            rerolls=int(run.get("n", 0)),
            grown=grown,
            inf_eff=inf_eff,
            mutations=[str(x) for x in (run.get("z") or [])],
            pile_len=pile_len,
            phase_str=str(tbl.get("phase", "play")),
            total=int(tbl.get("total", 0)),
            hands_played=int(tbl.get("hands", 0)),
            marks=int(tbl.get("marks", 0)),
            pairs=int(tbl.get("pairs", 0)),
            done=bool(tbl.get("done", False)),
            old=bool(tbl.get("old", False)),
            last_hand_type=run.get("k"),
            last_played_ids=run.get("j"),
            trail_after=trail_after,
            selected_orig_mask=sel_mask,
            last_vis_picked=last_vis,
            v2_mode=v2_mode,
        )
        return (
            np.array(obs_l, dtype=np.float32),
            np.array(mask_l, dtype=bool),
            list(sorted_idx),
            list(inf_slugs),
            list(seal_slugs),
            phase,
        )

    seed = int(body["seed"])
    trail = [int(x) for x in body.get("trail", [])]
    endless_seed = body.get("endlessSeed")
    endless_trail = [int(x) for x in (body.get("endlessTrail") or [])]
    deck_idx = int(body.get("deckIdx", 0))
    obs_l, mask_l, sorted_idx, inf_slugs, seal_slugs, phase, _rnd, _done = rs.agent_meta_from_trail(
        seed, trail, sel_mask, last_vis, endless_seed, endless_trail, deck_idx, v2_mode
    )
    return (
        np.array(obs_l, dtype=np.float32),
        np.array(mask_l, dtype=bool),
        list(sorted_idx),
        list(inf_slugs),
        list(seal_slugs),
        phase,
    )


class ModelManager:
    def __init__(self, device: torch.device, layout: dict, initial_name: str):
        self.device = device
        self.layout = layout
        self.lock = threading.Lock()
        self.cache = {}
        self.active_name = ""
        self.active_model = None
        self.select(initial_name)

    def list_models(self) -> list[dict]:
        out = []
        for p in sorted(CKPT_DIR.glob("*.pt")):
            info = {"name": p.name, "r24_rate": None, "mean_round": None, "endless": "m3" in p.name.lower()}
            if p.name in self.cache:
                ev = self.cache[p.name][1]
                info["r24_rate"] = ev.get("r24_rate")
                info["mean_round"] = ev.get("mean_round")
            else:
                try:
                    ev = torch.load(p, map_location="cpu", weights_only=False).get("eval", {})
                    info["r24_rate"] = ev.get("r24_rate")
                    info["mean_round"] = ev.get("mean_round")
                except Exception:
                    pass
            out.append(info)
        return out

    def select(self, name: str) -> dict:
        with self.lock:
            p = (CKPT_DIR / name).resolve()
            if not str(p).startswith(str(CKPT_DIR.resolve())) or not p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {name}")
            if name not in self.cache:
                ckpt = torch.load(p, map_location=self.device, weights_only=False)
                ckpt_layout = ckpt.get("layout") or self.layout
                model = ScarletSetActorCritic(ckpt_layout).to(self.device)
                model.load_state_dict(ckpt["model"])
                model.eval()
                self.cache[name] = (model, ckpt.get("eval", {}), ckpt_layout, bool(ckpt_layout.get("v2_mode", False)))
            self.active_name = name
            self.active_model = self.cache[name][0]
            ev = self.cache[name][1]
            return {
                "active": name,
                "r24_rate": ev.get("r24_rate"),
                "mean_round": ev.get("mean_round"),
                "endless": "m3" in name.lower(),
            }

    @torch.no_grad()
    def infer(self, obs_np: np.ndarray, mask_np: np.ndarray):
        with self.lock:
            obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
            logits, val = self.active_model.forward(obs_t)
            masked = torch.where(mask_t, logits, torch.full_like(logits, -1e9))
            probs = torch.softmax(masked, dim=-1).squeeze(0).cpu().numpy()
            return probs, float(val.item()), self.active_name


def make_handler(mgr: ModelManager, layout: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/api/models", "/api/health"):
                self._send_json(
                    200,
                    {"ok": True, "active": mgr.active_name, "models": mgr.list_models()},
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if path == "/api/select-model":
                try:
                    res = mgr.select(str(body.get("name", "")))
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"error": str(e)})
                return

            if path == "/api/agent-step":
                try:
                    cur_layout = mgr.cache[mgr.active_name][2]
                    cur_v2 = mgr.cache[mgr.active_name][3]
                    obs_np, mask_np, sorted_idx, inf_slugs, seal_slugs, phase = observe_from_payload(body, cur_v2)
                    probs, value, active_name = mgr.infer(obs_np, mask_np)
                    act = int(np.argmax(probs))
                    valid_idxs = np.where(mask_np)[0]
                    top_idxs = sorted(valid_idxs, key=lambda i: float(probs[i]), reverse=True)[:3]
                    top_probs = [
                        {
                            "action": int(i),
                            "prob": float(probs[i]),
                            "label": describe_action(int(i), obs_np, cur_layout),
                        }
                        for i in top_idxs
                    ]
                    self._send_json(
                        200,
                        {
                            "model": active_name,
                            "phase": phase,
                            "action": act,
                            "label": describe_action(act, obs_np, cur_layout),
                            "value": value,
                            "top_probs": top_probs,
                            "exec": build_exec_target(act, sorted_idx, inf_slugs, seal_slugs),
                        },
                    )
                except Exception as e:
                    self._send_json(400, {"error": repr(e)})
                return

            self._send_json(404, {"error": "not found"})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--port", type=int, default=4174)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = rs.ScarletVecEnv(1, 1, False)
    layout = env.obs_layout()
    mgr = ModelManager(device, layout, args.ckpt)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(mgr, layout))
    print(f"Tooltip Bridge Server ready at http://127.0.0.1:{args.port} (active={mgr.active_name}, device={device})")
    server.serve_forever()


if __name__ == "__main__":
    main()