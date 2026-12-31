import json, threading, urllib.request
from http.server import ThreadingHTTPServer
import numpy as np
import torch
import scarlet_gambit_rs as rs
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bridge_server import ModelManager, make_handler, observe_from_payload, DEFAULT_CKPT

# 1. Bit-exact parity: trail observation vs table JSON observation (simulating signed-in server state)
seed = 123456
trail = []
trace_json = rs.debug_replay_run(seed, 0, trail, None)
tbl = json.loads(trace_json[0])
tbl["pile"] = [""] * len(tbl["pile"])  # simulate bt(table) client shape (pile = array of "")

obs_t, mask_t, sidx_t, inf_t, seal_t, ph_t = observe_from_payload({"mode": "trail", "seed": seed, "trail": trail})
obs_j, mask_j, sidx_j, inf_j, seal_j, ph_j = observe_from_payload({"mode": "table", "table": tbl})

assert np.array_equal(obs_t, obs_j), "obs mismatch between trail and table!"
assert np.array_equal(mask_t, mask_j), "mask mismatch between trail and table!"
assert sidx_t == sidx_j and inf_t == inf_j and seal_t == seal_j and ph_t == ph_j
print("PASS: trail vs table JSON observation matched 100% bit-for-bit!")

# 2. HTTP Bridge API test (GET /api/models, POST /api/select-model, POST /api/agent-step)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
layout = rs.ScarletVecEnv(1, 1, False).obs_layout()
mgr = ModelManager(device, layout, DEFAULT_CKPT)
server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mgr, layout))
port = server.server_address[1]
t = threading.Thread(target=server.serve_forever, daemon=True)
t.start()
try:
    models = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/models").read())
    print("Models found:", [m["name"] for m in models["models"]], "| active:", models["active"])
    assert len(models["models"]) >= 1

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/agent-step",
        data=json.dumps({"mode": "table", "table": tbl}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    step_res = json.loads(urllib.request.urlopen(req).read())
    print("Sample agent-step:", step_res)
    assert "exec" in step_res and "top_probs" in step_res

    # Test hot-swap if m1_907.pt exists
    names = [m["name"] for m in models["models"]]
    if "m1_907.pt" in names:
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/select-model",
            data=json.dumps({"name": "m1_907.pt"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        sw = json.loads(urllib.request.urlopen(req2).read())
        assert sw["active"] == "m1_907.pt"
        print("PASS: Hot-swapped to m1_907.pt cleanly!")
finally:
    server.shutdown()

# 3. Verify beyond continuation seed replay (shop reroll -> next round -> play phase)
beyond_seed = 987654321
base_tbl = json.loads(rs.debug_replay_run(beyond_seed, 0, [], None)[0])
base_tbl["phase"] = "shop"
base_tbl["b"]["run"]["r"] = 25
base_tbl["b"]["run"]["m"] = 40
base_tbl["b"]["run"]["n"] = 0
base_tbl["b"]["run"]["o"] = ["", "", "", ""]
base_tbl["b"]["run"]["h"] = []
base_tbl["b"]["run"]["x"] = []
# Generate real shop with reroll (act = 2*8192 + 4 = 16388) then next round (16389)
obs_b1, mask_b1, _, _, _, ph_b1 = observe_from_payload({
    "mode": "table",
    "table": base_tbl,
    "trailAfter": [2 * 8192 + 4, 2 * 8192 + 5],
})
assert ph_b1 == "play", f"Expected play after reroll+next, got {ph_b1}"
# Verify wrong seed (0) produces different hand cards in obs (proving seed IS now honored)
base_tbl_zero = json.loads(json.dumps(base_tbl))
base_tbl_zero["seed"] = 0
obs_b0, _, _, _, _, _ = observe_from_payload({
    "mode": "table",
    "table": base_tbl_zero,
    "trailAfter": [2 * 8192 + 4, 2 * 8192 + 5],
})
assert not np.array_equal(obs_b1, obs_b0), "seed was not honored in beyond replay!"
print("PASS: beyond seed replay honored accurately (reroll -> next round -> play)!")
