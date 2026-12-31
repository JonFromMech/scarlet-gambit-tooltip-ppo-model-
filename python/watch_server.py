import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import numpy as np
import torch
import scarlet_gambit_rs as rs
from model import ScarletSetActorCritic

ROOT = Path(__file__).resolve().parents[2]
REMAKE_DIR = ROOT / "TooltipRemake"
GAME_DATA = json.loads((REMAKE_DIR / "data" / "game_data.json").read_text(encoding="utf-8"))

mimetypes.add_type("application/javascript", ".mjs")


def describe_action(act: int, mask: np.ndarray, obs: np.ndarray, layout: dict) -> str:
    if act < 13:
        ranks = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]
        suits = ["Rose", "Moon", "Feather", "Snow"]
        base = act * layout["card_dim"]
        r_vec = obs[base + 1 : base + 14]
        s_vec = obs[base + 14 : base + 18]
        is_chaos = obs[base + 18 + 4] > 0.5
        if is_chaos:
            return f"Pick Chaos card [{act + 1}]"
        r = ranks[int(np.argmax(r_vec))]
        s = suits[int(np.argmax(s_vec))]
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


def make_handler(model: ScarletSetActorCritic, layout: dict, device: torch.device, ckpt_name: str, eval_info: dict, endless: bool):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            url_path = self.path.split("?")[0]
            if url_path == "/api/agent-status":
                self._send_json(
                    200,
                    {
                        "available": True,
                        "name": ckpt_name,
                        "r24_rate": float(eval_info.get("r24_rate", 0.0)),
                        "mean_round": eval_info.get("mean_round"),
                        "endless": endless,
                    },
                )
                return

            rel = "index.html" if url_path == "/" else url_path.lstrip("/")
            abs_path = (REMAKE_DIR / rel).resolve()
            if not str(abs_path).startswith(str(REMAKE_DIR.resolve())) or not abs_path.is_file():
                self.send_error(404)
                return
            mime, _ = mimetypes.guess_type(str(abs_path))
            data = abs_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path.split("?")[0] != "/api/agent-step":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seed = int(body["seed"])
            trail = [int(x) for x in body.get("trail", [])]
            sel_mask = int(body.get("selectedOrigMask", 0))
            last_vis = int(body.get("lastVisPicked", -1))

            endless_seed = body.get("endlessSeed")
            endless_trail = [int(x) for x in body.get("endlessTrail", [])]
            obs_list, mask_list, _sorted_idx, phase = rs.agent_observe_from_trail(seed, trail, sel_mask, last_vis, endless_seed, endless_trail)
            obs_np = np.array(obs_list, dtype=np.float32)
            mask_np = np.array(mask_list, dtype=bool)

            with lock, torch.no_grad():
                obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
                mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)
                logits, val = model.forward(obs_t)
                masked = torch.where(mask_t, logits, torch.full_like(logits, -1e9))
                probs = torch.softmax(masked, dim=-1).squeeze(0).cpu().numpy()
                act = int(np.argmax(probs))

            valid_idxs = np.where(mask_np)[0]
            top_idxs = sorted(valid_idxs, key=lambda i: float(probs[i]), reverse=True)[:3]
            top_probs = [
                {"action": int(i), "prob": float(probs[i]), "label": describe_action(int(i), mask_np, obs_np, layout)}
                for i in top_idxs
            ]
            self._send_json(
                200,
                {
                    "phase": phase,
                    "action": act,
                    "label": describe_action(act, mask_np, obs_np, layout),
                    "value": float(val.item()),
                    "top_probs": top_probs,
                },
            )

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(ROOT / "ScarletGambitRL" / "checkpoints" / "m1_best.pt"))
    parser.add_argument("--port", type=int, default=4174)
    parser.add_argument("--endless", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = rs.ScarletVecEnv(1, 1, False)
    layout = env.obs_layout()
    model = ScarletSetActorCritic(layout).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    is_endless = args.endless or ("m3" in Path(args.ckpt).name.lower())
    handler = make_handler(model, layout, device, Path(args.ckpt).name, ckpt.get("eval", {}), is_endless)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"Watch server ready at http://127.0.0.1:{args.port} (ckpt={Path(args.ckpt).name}, device={device})")
    server.serve_forever()


if __name__ == "__main__":
    main()