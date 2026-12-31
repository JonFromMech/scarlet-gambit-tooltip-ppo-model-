import json, subprocess, sys
from pathlib import Path
import scarlet_gambit_rs as rs

tests_dir = Path(__file__).resolve().parent
js_script = tests_dir / "gen_js_traces.mjs"

# 1. PRNG check
for seed in [0, 1, 7, 123456789, 0xffffffff, 0x123456789abc]:
    for step in range(20):
        got = rs.debug_prng(seed, [step, step * 3, 17])
        assert 0.0 <= got < 1.0

# 2. Full 300-game step-by-step differential check against TooltipRemake JS
proc = subprocess.run(
    ["node", str(js_script), "300"],
    capture_output=True,
    text=True,
    check=True,
)

total_steps = 0
for idx, line in enumerate(proc.stdout.splitlines()):
    case = json.loads(line)
    rs_trace_raw = rs.debug_replay_run(case["seed"], case["deckIdx"], case["actions"], None)
    assert len(rs_trace_raw) == len(case["trace"]), f"Game {idx} trace len {len(rs_trace_raw)} != {len(case['trace'])}"
    for step_idx, (rs_s, js_st) in enumerate(zip(rs_trace_raw, case["trace"])):
        rs_st = json.loads(rs_s)
        # Normalize optional empty keys if any
        if rs_st != js_st:
            print(f"MISMATCH game={idx} step={step_idx} action={case['actions'][step_idx-1] if step_idx>0 else None}")
            print("RS:", json.dumps(rs_st, sort_keys=True)[:600])
            print("JS:", json.dumps(js_st, sort_keys=True)[:600])
            sys.exit(1)
        total_steps += 1

print(f"PASS: 300 full games ({total_steps} state transitions) matched TooltipRemake JS 100% bit-for-bit!")