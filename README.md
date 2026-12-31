# Scarlet Gambit PPO Model - Tooltip.GG Track

Rust/PyO3 environment (`rust_sim`) and PyTorch PPO Set-Transformer checkpoints trained on the Tooltip.GG Scarlet Gambit remake. Note: `rust_sim/data/game_data.json` was removed at the request of Tooltip.GG's owner, so `rust_sim` requires you to supply your own compatible `game_data.json` at `rust_sim/data/game_data.json` to compile.

## Related Repositories
- Tooltip.GG Remake: https://github.com/JonFromMech/scarlet-gambit-Tooltip-remake
- Silver Palace Live Rules Remake: https://github.com/JonFromMech/silver-palace-scarlet-gambit-remake
- Silver Palace PPO Model & Rust Sim: https://github.com/JonFromMech/silver-palace-scarlet-gambit-RL
- Standalone In-Game Advisor Engine: https://github.com/JonFromMech/scarlet-gambit-advisor

## Setup & Build
Requires Python 3.10+, PyTorch, NumPy, Rust (`cargo`), and `maturin`.

~~~bash
pip install torch numpy maturin
cd rust_sim
maturin develop --release
cd ..
~~~

## Usage
~~~bash
python python/eval.py
python python/eval_all_decks.py
python python/watch_server.py
python python/diagnose_m1.py
python python/diagnose_v2.py
python python/train_m1.py
python python/train_m3.py
python python/train_v2_multideck.py
~~~
- Checkpoints in `checkpoints/`: `m1_*`, `m2_*`, `m3_*`, `v2_*`.

Note: `bridge/tooltip_bridge.user.js`, `rust_sim/target/`, and `rust_sim/data/game_data.json` have been removed from this repository and its branch history at the request of Tooltip.GG's owner.
