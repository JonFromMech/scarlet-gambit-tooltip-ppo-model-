use crate::data::{game_data, GameData};
use crate::engine::{can_buy_reason, create_endless_continuation, create_run, step_run};
use crate::scoring::{build_deck_cards, compute_limits, remove_cards_once, score_hand};
use crate::shop::{parse_offer, refresh_cost, round_goal, seal_def, SealKind};
use crate::types::{Card, Effect, Insignia, Phase, TableState, ACTION_STRIDE};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

pub const ACTION_DIM: usize = 33;
pub const ACTION_DIM_V2: usize = 34;
pub const MAX_HAND_SLOTS: usize = 13;
pub const CARD_FEAT_DIM: usize = 32;
pub const MAX_INF_SLOTS: usize = 10;
pub const MAX_INF_SLOTS_V2: usize = 11;
pub const MAX_SEAL_SLOTS: usize = 2;
pub const SHOP_SLOTS: usize = 4;
pub const MAX_ROUND_CAP: usize = 80;
pub const MAX_STEPS_PER_EP: u32 = 4000;

/// Canonical sort matching Tooltip's Nt(hand, "rank")
pub fn sort_hand_indices_rank(hand: &[Card]) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..hand.len()).collect();
    idxs.sort_by(|&a, &b| {
        let ca = hand[a];
        let cb = hand[b];
        cb.n()
            .cmp(&ca.n())
            .then_with(|| ca.raw_suit.cmp(&cb.raw_suit))
            .then_with(|| a.cmp(&b))
    });
    idxs
}

#[derive(Clone)]
struct EnvSlot {
    st: TableState,
    sorted_idx: Vec<usize>,
    selected_orig_mask: u16,
    last_vis_picked: i8,
    ep_steps: u32,
    next_seed: u64,
    endless_mode: bool,
    r24_cleared_this_ep: bool,
    current_ep_seed: u64,
    hard_prob: f32,
    hard_seeds: Vec<(u64, usize)>,
    deck_idx: usize,
    deck_weights: Option<[f32; 6]>,
    v2_mode: bool,
}

#[derive(Default, Clone, Copy)]
struct StepOut {
    done: bool,
    won_round: bool,
    r24_cleared: bool,
    r80_cleared: bool,
    busted: bool,
    committed_play: bool,
    used_seal: bool,
    round_num: u16,
    plays_left: i32,
    discards_left: i32,
    info: i32,
    hand_score: u64,
    best_hand_score: u64,
    score_ratio_delta: f32,
    ep_final_round: u16,
    ep_r24_cleared: bool,
    ep_best_hand: u64,
    ep_total_score: u64,
}

fn next_rng_seed(seed_state: &mut u64) -> u64 {
    // SplitMix64 for fresh episode seeds
    *seed_state = seed_state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}


fn pick_weighted_deck(seed_state: &mut u64, weights: [f32; 6]) -> usize {
    let total: f32 = weights.iter().sum();
    if total <= 0.0 {
        return 0;
    }
    let u = ((next_rng_seed(seed_state) as f64) / (u64::MAX as f64)) as f32 * total;
    let mut rem = u;
    for (i, &w) in weights.iter().enumerate() {
        rem -= w;
        if rem <= 0.0 {
            return i;
        }
    }
    5
}

impl EnvSlot {
    fn new(gd: &GameData, seed: u64, endless_mode: bool, next_seed: u64, hard_prob: f32, deck_idx: usize, deck_weights: Option<[f32; 6]>, v2_mode: bool) -> Self {
        let st = create_run(gd, seed, Some(deck_idx), false);
        let sorted_idx = sort_hand_indices_rank(&st.hand);
        Self {
            st,
            sorted_idx,
            selected_orig_mask: 0,
            last_vis_picked: -1,
            ep_steps: 0,
            next_seed,
            endless_mode,
            r24_cleared_this_ep: false,
            current_ep_seed: seed,
            hard_prob,
            hard_seeds: Vec::with_capacity(32),
            deck_idx,
            deck_weights,
            v2_mode,
        }
    }

    fn reset_with_seed(&mut self, gd: &GameData, seed: u64) {
        self.reset_with_seed_and_deck(gd, seed, self.deck_idx);
    }

    fn reset_with_seed_and_deck(&mut self, gd: &GameData, seed: u64, deck_idx: usize) {
        self.current_ep_seed = seed;
        self.deck_idx = deck_idx;
        self.st = create_run(gd, seed, Some(deck_idx), false);
        self.sorted_idx = sort_hand_indices_rank(&self.st.hand);
        self.selected_orig_mask = 0;
        self.last_vis_picked = -1;
        self.ep_steps = 0;
        self.r24_cleared_this_ep = false;
    }

    fn selected_count(&self) -> usize {
        self.selected_orig_mask.count_ones() as usize
    }

    fn seal_usable(&self, gd: &GameData, slot: usize) -> bool {
        if slot >= self.st.seals.len() {
            return false;
        }
        let seal = seal_def(&gd.seals[self.st.seals[slot]].slug);
        let sel = self.selected_count();
        match seal.kind {
            SealKind::Info => sel == 0,
            SealKind::Copy => sel >= 1 && sel <= seal.n && self.st.hand.len() < MAX_HAND_SLOTS,
            _ => sel >= 1 && sel <= seal.n,
        }
    }

    fn write_mask(&self, gd: &GameData, mask_out: &mut [bool]) {
        mask_out.fill(false);
        match self.st.phase {
            Phase::Play => {
                let sel_cnt = self.selected_count();
                let hlen = self.st.hand.len().min(MAX_HAND_SLOTS);
                if sel_cnt < 5 {
                    let start = (self.last_vis_picked + 1).max(0) as usize;
                    for vis in start..hlen {
                        mask_out[vis] = true;
                    }
                }
                if sel_cnt >= 1 && sel_cnt <= 5 {
                    mask_out[13] = true;
                    if self.st.discards > 0 {
                        mask_out[14] = true;
                    }
                }
                if self.seal_usable(gd, 0) {
                    mask_out[15] = true;
                }
                if self.seal_usable(gd, 1) {
                    mask_out[16] = true;
                }
            }
            Phase::Shop => {
                for slot in 0..4 {
                    if let Some(offer) = parse_offer(gd, &self.st.offers[slot]) {
                        if can_buy_reason(gd, &self.st, &offer).is_empty() {
                            mask_out[17 + slot] = true;
                        }
                    }
                }
                if self.st.info >= refresh_cost(self.st.rerolls) {
                    mask_out[21] = true;
                }
                mask_out[22] = true;
                let max_inf_slots = if self.v2_mode { MAX_INF_SLOTS_V2 } else { MAX_INF_SLOTS };
                for slot in 0..self.st.informants.len().min(max_inf_slots) {
                    mask_out[23 + slot] = true;
                }
            }
            Phase::Over => {
                mask_out[22] = true;
            }
        }
    }

    fn write_obs(&self, gd: &GameData, obs_out: &mut [f32]) {
        obs_out.fill(0.0);
        let n_inf = gd.informants.len();
        let n_seals = gd.seals.len();
        let n_items = n_inf + n_seals + 9;
        let inf_stride = 4 + n_inf + 5; // present(1) + id(n_inf) + eff(5) + grown(1) + sell(1) + mult(1) -> 4 + n_inf + 5
        let seal_stride = 1 + n_seals;
        let shop_stride = 4 + n_items + 5 + 3; // kind(4) + item(n_items) + eff(5) + price(1) + afford(1) + own(1)

        // A. Hand Cards (13 * 32)
        for (vis_idx, &orig_idx) in self.sorted_idx.iter().take(MAX_HAND_SLOTS).enumerate() {
            let base = vis_idx * CARD_FEAT_DIM;
            let c = self.st.hand[orig_idx];
            obs_out[base] = 1.0;
            if !c.is_chaos() {
                obs_out[base + 1 + (c.raw_rank as usize)] = 1.0;
                obs_out[base + 14 + (c.raw_suit as usize)] = 1.0;
            }
            obs_out[base + 18 + (c.ins as usize)] = 1.0;
            obs_out[base + 27 + (c.eff as usize)] = 1.0;
            if (self.selected_orig_mask & (1u16 << orig_idx)) != 0 {
                obs_out[base + 31] = 1.0;
            }
        }

        let mut off = MAX_HAND_SLOTS * CARD_FEAT_DIM;

        // B. Remaining Deck Composition (31 floats, zero pile-order info)
        let full_deck = build_deck_cards(&gd.decks[self.st.deck_idx].slug, &[]);
        let mut cur_deck = build_deck_cards(&gd.decks[self.st.deck_idx].slug, &self.st.mutations);
        let rem_deck = remove_cards_once(&remove_cards_once(&cur_deck, &self.st.hand), &self.st.played_discarded);
        cur_deck.shrink_to_fit();

        obs_out[off] = (self.st.pile.len() as f32) / 52.0;
        let missing = full_deck.len().saturating_sub(build_deck_cards(&gd.decks[self.st.deck_idx].slug, &self.st.mutations).len());
        obs_out[off + 1] = (missing as f32) / 52.0;
        let mut chaos_cnt = 0usize;
        let mut ins_cnt = 0usize;
        for &c in &rem_deck {
            if c.is_chaos() {
                chaos_cnt += 1;
            } else {
                obs_out[off + 4 + (c.raw_rank as usize)] += 0.25;
                obs_out[off + 17 + (c.raw_suit as usize)] += 1.0 / 13.0;
            }
            if c.ins != Insignia::None {
                ins_cnt += 1;
            }
            obs_out[off + 21 + (c.ins as usize)] += 0.125;
        }
        obs_out[off + 2] = (chaos_cnt as f32) / 10.0;
        obs_out[off + 3] = (ins_cnt as f32) / 20.0;
        obs_out[off + 30] = (self.st.hand.len() as f32) / 13.0;
        off += 31;

        // C. Selection Preview (14 floats)
        let sel_cnt = self.selected_count();
        if self.st.phase == Phase::Play && sel_cnt > 0 {
            let mut played = Vec::with_capacity(sel_cnt);
            let mut held = Vec::with_capacity(self.st.hand.len());
            for (idx, &c) in self.st.hand.iter().enumerate() {
                if (self.selected_orig_mask & (1u16 << idx)) != 0 {
                    played.push(c);
                } else {
                    held.push(c);
                }
            }
            let scored = score_hand(gd, &self.st, &played, &held);
            obs_out[off] = 1.0;
            obs_out[off + 1 + scored.hand_type] = 1.0;
            obs_out[off + 10] = (scored.lv as f32) / 30.0;
            obs_out[off + 11] = ((scored.chips + 1.0).log10() as f32) / 5.0;
            obs_out[off + 12] = ((scored.integrity + 1.0).log10() as f32) / 6.0;
            obs_out[off + 13] = (((scored.score as f64) + 1.0).log10() as f32) / 16.0;
        }
        off += 14;

        // D. Owned Informants (10 slots in v1, 11 in v2)
        let max_inf_slots = if self.v2_mode { MAX_INF_SLOTS_V2 } else { MAX_INF_SLOTS };
        for slot in 0..max_inf_slots {
            let s_off = off + slot * inf_stride;
            if let Some(&inf_idx) = self.st.informants.get(slot) {
                let eff = self.st.inf_eff.iter().find(|&&(k, _)| k == inf_idx).map(|&(_, e)| e).unwrap_or(Effect::None);
                obs_out[s_off] = 1.0;
                obs_out[s_off + 1 + inf_idx] = 1.0;
                obs_out[s_off + 1 + n_inf + (eff as usize)] = 1.0;
                let grown_v = self.st.grown.iter().find(|&&(k, _)| k == inf_idx).map(|&(_, v)| v).unwrap_or(0.0);
                obs_out[s_off + 1 + n_inf + 5] = (grown_v as f32) / 50.0;
                let sell = ((gd.informants[inf_idx].price + eff.extra_price()) / 2) as f32;
                obs_out[s_off + 1 + n_inf + 6] = sell / 10.0;
            }
        }
        off += max_inf_slots * inf_stride;

        // E. Owned Seals (2 slots)
        for slot in 0..MAX_SEAL_SLOTS {
            let s_off = off + slot * seal_stride;
            if let Some(&seal_idx) = self.st.seals.get(slot) {
                obs_out[s_off] = 1.0;
                obs_out[s_off + 1 + seal_idx] = 1.0;
            }
        }
        off += MAX_SEAL_SLOTS * seal_stride;

        // F. Shop Offers (4 slots)
        for slot in 0..SHOP_SLOTS {
            let s_off = off + slot * shop_stride;
            if let Some(offer) = parse_offer(gd, &self.st.offers[slot]) {
                let (k_idx, item_idx) = match offer.kind {
                    'i' => (1, offer.idx),
                    's' => (2, n_inf + offer.idx),
                    'l' => (3, n_inf + n_seals + offer.idx),
                    _ => (0, 0),
                };
                obs_out[s_off + k_idx] = 1.0;
                obs_out[s_off + 4 + item_idx] = 1.0;
                obs_out[s_off + 4 + n_items + (offer.eff as usize)] = 1.0;
                obs_out[s_off + 4 + n_items + 5] = (offer.price as f32) / 20.0;
                let reason = can_buy_reason(gd, &self.st, &offer);
                obs_out[s_off + 4 + n_items + 6] = if reason.is_empty() { 1.0 } else { 0.0 };
                obs_out[s_off + 4 + n_items + 7] = if reason == "own" { 1.0 } else { 0.0 };
            } else {
                obs_out[s_off] = 1.0;
            }
        }
        off += SHOP_SLOTS * shop_stride;

        // G. Globals (29 floats)
        let goal = round_goal(gd, self.st.round).max(1);
        let lim = compute_limits(gd, self.st.deck_idx, &self.st.informants, &self.st.inf_eff);
        if self.st.phase == Phase::Play {
            obs_out[off] = 1.0;
        } else if self.st.phase == Phase::Shop {
            obs_out[off + 1] = 1.0;
        }
        obs_out[off + 2] = (self.st.round as f32) / 24.0;
        obs_out[off + 3] = if self.st.round > 24 { 1.0 } else { 0.0 };
        obs_out[off + 4] = (self.st.round as f32) / 80.0;
        obs_out[off + 5] = (((goal as f64) + 1.0).log10() as f32) / 16.0;
        obs_out[off + 6] = (((self.st.round_score as f64) + 1.0).log10() as f32) / 16.0;
        obs_out[off + 7] = ((self.st.round_score as f64) / (goal as f64)).min(1.0) as f32;
        let rem_goal = goal.saturating_sub(self.st.round_score);
        obs_out[off + 8] = (((rem_goal as f64) + 1.0).log10() as f32) / 16.0;
        obs_out[off + 9] = (self.st.plays as f32) / 6.0;
        obs_out[off + 10] = (self.st.discards as f32) / 6.0;
        obs_out[off + 11] = (self.st.info as f32) / 50.0;
        obs_out[off + 12] = (5.min(self.st.info / 5) as f32) / 5.0;
        obs_out[off + 13] = (refresh_cost(self.st.rerolls) as f32) / 20.0;
        obs_out[off + 14] = (lim.places as f32) / 10.0;
        obs_out[off + 15] = (self.st.informants.len() as f32) / 10.0;
        for i in 0..9 {
            obs_out[off + 16 + i] = (self.st.hand_levels[i] as f32) / 30.0;
        }
        obs_out[off + 25] = ((self.st.pairs % 4) as f32) / 4.0;
        obs_out[off + 26] = (self.st.marks % 2) as f32;
        obs_out[off + 27] = (sel_cnt as f32) / 5.0;
        obs_out[off + 28] = ((self.last_vis_picked + 1) as f32) / 13.0;
        let best_sc = self.st.best.as_ref().map(|b| b.score).unwrap_or(0);
        obs_out[off + 29] = (((best_sc as f64) + 1.0).log10() as f32) / 16.0;
        if self.v2_mode && self.st.deck_idx < 6 {
            obs_out[off + 30 + self.st.deck_idx] = 1.0;
        }
    }

    fn step(&mut self, gd: &GameData, action: usize) -> StepOut {
        let mut out = StepOut::default();
        self.ep_steps += 1;

        if self.st.phase == Phase::Play && action < 13 {
            if action < self.sorted_idx.len() && (action as i8) > self.last_vis_picked && self.selected_count() < 5 {
                let orig = self.sorted_idx[action];
                self.selected_orig_mask |= 1u16 << orig;
                self.last_vis_picked = action as i8;
            }
            out.round_num = self.st.round as u16;
            out.plays_left = self.st.plays;
            out.discards_left = self.st.discards;
            out.info = self.st.info;
            out.best_hand_score = self.st.best.as_ref().map(|b| b.score).unwrap_or(0);
            if self.ep_steps >= MAX_STEPS_PER_EP {
                out.done = true;
                out.busted = true;
                out.ep_final_round = self.st.round as u16;
                out.ep_r24_cleared = self.r24_cleared_this_ep;
                out.ep_best_hand = out.best_hand_score;
                out.ep_total_score = self.st.total;
                let s = next_rng_seed(&mut self.next_seed);
                self.reset_with_seed(gd, s);
            }
            return out;
        }

        let prev_round = self.st.round;
        let prev_goal = round_goal(gd, prev_round).max(1) as f64;
        let prev_ratio = ((self.st.round_score as f64) / prev_goal).min(1.0) as f32;
        let prev_hands = self.st.hands_played;
        let prev_total = self.st.total;

        let engine_act: i32 = match action {
            13 => self.selected_orig_mask as i32,
            14 => ACTION_STRIDE + (self.selected_orig_mask as i32),
            15 => 3 * ACTION_STRIDE + (self.selected_orig_mask as i32),
            16 => 4 * ACTION_STRIDE + (self.selected_orig_mask as i32),
            17..=20 => 2 * ACTION_STRIDE + ((action - 17) as i32),
            21 => 2 * ACTION_STRIDE + 4,
            22 => 2 * ACTION_STRIDE + 5,
            23..=33 if self.v2_mode || action <= 32 => 2 * ACTION_STRIDE + (16 + (action - 23) as i32),
            _ => -1,
        };

        if let Some(next_st) = step_run(gd, &self.st, engine_act) {
            self.st = next_st;
        } else {
            // Invalid action fallback (should never trigger with action mask)
            out.done = true;
            out.busted = true;
            out.ep_final_round = self.st.round as u16;
            out.ep_r24_cleared = self.r24_cleared_this_ep;
            out.ep_best_hand = self.st.best.as_ref().map(|b| b.score).unwrap_or(0);
            out.ep_total_score = self.st.total;
            if out.busted && !self.r24_cleared_this_ep && self.hard_prob > 0.0 {
                if self.hard_seeds.len() >= 32 {
                    self.hard_seeds.remove(0);
                }
                self.hard_seeds.push((self.current_ep_seed, self.deck_idx));
            }
            let (s, d) = if !self.hard_seeds.is_empty()
                && ((next_rng_seed(&mut self.next_seed) as f64) / (u64::MAX as f64)) < (self.hard_prob as f64)
            {
                self.hard_seeds.pop().unwrap()
            } else {
                let ns = next_rng_seed(&mut self.next_seed);
                let nd = match self.deck_weights {
                    Some(w) => pick_weighted_deck(&mut self.next_seed, w),
                    None => self.deck_idx,
                };
                (ns, nd)
            };
            self.reset_with_seed_and_deck(gd, s, d);
            return out;
        }

        self.sorted_idx = sort_hand_indices_rank(&self.st.hand);
        self.selected_orig_mask = 0;
        self.last_vis_picked = -1;

        if action == 15 || action == 16 { out.used_seal = true; }
        if self.st.hands_played > prev_hands {
            out.committed_play = true;
            out.hand_score = self.st.total.saturating_sub(prev_total);
        }

        let won_round = self.st.round > prev_round || self.st.done;
        if won_round {
            out.won_round = true;
            out.score_ratio_delta = (1.0 - prev_ratio).max(0.0);
        } else if self.st.round == prev_round && self.st.phase == Phase::Play {
            let new_ratio = ((self.st.round_score as f64) / prev_goal).min(1.0) as f32;
            out.score_ratio_delta = (new_ratio - prev_ratio).max(0.0);
        }

        if self.st.done {
            self.r24_cleared_this_ep = true;
            out.r24_cleared = true;
            if self.endless_mode {
                let cont_seed = next_rng_seed(&mut self.next_seed);
                self.st = create_endless_continuation(gd, &self.st, cont_seed);
                self.sorted_idx = sort_hand_indices_rank(&self.st.hand);
            }
        }

        // Check R80 clear when winning round 80
        if self.endless_mode && won_round && prev_round == MAX_ROUND_CAP {
            out.r80_cleared = true;
            self.st.phase = Phase::Over;
        }

        out.round_num = self.st.round as u16;
        out.plays_left = self.st.plays;
        out.discards_left = self.st.discards;
        out.info = self.st.info;
        out.best_hand_score = self.st.best.as_ref().map(|b| b.score).unwrap_or(0);

        if self.st.phase == Phase::Over || self.ep_steps >= MAX_STEPS_PER_EP {
            out.done = true;
            if !out.r24_cleared && !out.r80_cleared {
                out.busted = true;
            }
            out.ep_final_round = if out.r80_cleared {
                80
            } else if out.r24_cleared && !self.endless_mode {
                24
            } else {
                prev_round.min(self.st.round) as u16
            };
            out.ep_r24_cleared = self.r24_cleared_this_ep;
            out.ep_best_hand = out.best_hand_score;
            out.ep_total_score = self.st.total;
            if out.busted && !self.r24_cleared_this_ep && self.hard_prob > 0.0 {
                if self.hard_seeds.len() >= 32 {
                    self.hard_seeds.remove(0);
                }
                self.hard_seeds.push((self.current_ep_seed, self.deck_idx));
            }
            let (s, d) = if !self.hard_seeds.is_empty()
                && ((next_rng_seed(&mut self.next_seed) as f64) / (u64::MAX as f64)) < (self.hard_prob as f64)
            {
                self.hard_seeds.pop().unwrap()
            } else {
                let ns = next_rng_seed(&mut self.next_seed);
                let nd = match self.deck_weights {
                    Some(w) => pick_weighted_deck(&mut self.next_seed, w),
                    None => self.deck_idx,
                };
                (ns, nd)
            };
            self.reset_with_seed_and_deck(gd, s, d);
        }

        out
    }
}

pub fn compute_obs_dim_mode(gd: &GameData, v2_mode: bool) -> usize {
    let n_inf = gd.informants.len();
    let n_seals = gd.seals.len();
    let n_items = n_inf + n_seals + 9;
    let inf_stride = 4 + n_inf + 5;
    let seal_stride = 1 + n_seals;
    let shop_stride = 4 + n_items + 5 + 3;
    let inf_slots = if v2_mode { MAX_INF_SLOTS_V2 } else { MAX_INF_SLOTS };
    let glob_dim = if v2_mode { 36 } else { 30 };
    MAX_HAND_SLOTS * CARD_FEAT_DIM
        + 31
        + 14
        + inf_slots * inf_stride
        + MAX_SEAL_SLOTS * seal_stride
        + SHOP_SLOTS * shop_stride
        + glob_dim
}

pub fn compute_obs_dim(gd: &GameData) -> usize {
    compute_obs_dim_mode(gd, false)
}

#[pyclass]
pub struct ScarletVecEnv {
    envs: Vec<EnvSlot>,
    obs_dim: usize,
    action_dim: usize,
    v2_mode: bool,
}

#[pymethods]
impl ScarletVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, base_seed=1, endless_mode=false, hard_prob=0.0, deck_idx=0, v2_mode=false, deck_weights=None))]
    pub fn new(num_envs: usize, base_seed: u64, endless_mode: bool, hard_prob: f32, deck_idx: usize, v2_mode: bool, deck_weights: Option<Vec<f32>>) -> Self {
        let gd = game_data();
        let mut s = base_seed.wrapping_add(1);
        let w_arr: Option<[f32; 6]> = deck_weights.and_then(|v| {
            if v.len() == 6 {
                Some([v[0], v[1], v[2], v[3], v[4], v[5]])
            } else {
                None
            }
        });
        let envs = (0..num_envs)
            .map(|_| {
                let ep_seed = next_rng_seed(&mut s);
                let mut stream_seed = next_rng_seed(&mut s);
                let d = match w_arr {
                    Some(w) => pick_weighted_deck(&mut stream_seed, w),
                    None => deck_idx,
                };
                EnvSlot::new(gd, ep_seed, endless_mode, stream_seed, hard_prob, d, w_arr, v2_mode)
            })
            .collect();
        Self {
            envs,
            obs_dim: compute_obs_dim_mode(gd, v2_mode),
            action_dim: if v2_mode { ACTION_DIM_V2 } else { ACTION_DIM },
            v2_mode,
        }
    }

    #[getter]
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    #[getter]
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    pub fn obs_layout<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let n_inf = gd.informants.len();
        let n_seals = gd.seals.len();
        let n_items = n_inf + n_seals + 9;
        let inf_stride = 4 + n_inf + 5;
        let seal_stride = 1 + n_seals;
        let shop_stride = 4 + n_items + 5 + 3;
        let d = PyDict::new(py);
        d.set_item("obs_dim", self.obs_dim)?;
        d.set_item("action_dim", self.action_dim)?;
        d.set_item("hand_offset", 0)?;
        d.set_item("hand_slots", MAX_HAND_SLOTS)?;
        d.set_item("card_dim", CARD_FEAT_DIM)?;
        d.set_item("deck_offset", MAX_HAND_SLOTS * CARD_FEAT_DIM)?;
        d.set_item("preview_offset", MAX_HAND_SLOTS * CARD_FEAT_DIM + 31)?;
        let inf_slots = if self.v2_mode { MAX_INF_SLOTS_V2 } else { MAX_INF_SLOTS };
        let inf_off = MAX_HAND_SLOTS * CARD_FEAT_DIM + 31 + 14;
        d.set_item("inf_offset", inf_off)?;
        d.set_item("inf_slots", inf_slots)?;
        d.set_item("inf_stride", inf_stride)?;
        let seal_off = inf_off + inf_slots * inf_stride;
        d.set_item("seal_offset", seal_off)?;
        d.set_item("seal_slots", MAX_SEAL_SLOTS)?;
        d.set_item("seal_stride", seal_stride)?;
        let shop_off = seal_off + MAX_SEAL_SLOTS * seal_stride;
        d.set_item("shop_offset", shop_off)?;
        d.set_item("shop_slots", SHOP_SLOTS)?;
        d.set_item("shop_stride", shop_stride)?;
        d.set_item("global_offset", shop_off + SHOP_SLOTS * shop_stride)?;
        d.set_item("n_inf", n_inf)?;
        d.set_item("n_seals", n_seals)?;
        d.set_item("v2_mode", self.v2_mode)?;
        Ok(d)
    }

    pub fn reset_seeds<'py>(&mut self, py: Python<'py>, seeds: Vec<u64>) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<bool>>)> {
        let gd = game_data();
        assert_eq!(seeds.len(), self.envs.len(), "seeds len must match num_envs");
        for (env, seed) in self.envs.iter_mut().zip(seeds.into_iter()) {
            env.reset_with_seed(gd, seed);
        }
        self.observe(py)
    }

    pub fn observe<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<bool>>)> {
        let n = self.envs.len();
        let obs_dim = self.obs_dim;
        let obs_arr = PyArray2::<f32>::zeros(py, [n, obs_dim], false);
        let action_dim = self.action_dim;
        let mask_arr = PyArray2::<bool>::zeros(py, [n, action_dim], false);
        let gd = game_data();

        {
            let obs_slice = unsafe { obs_arr.as_slice_mut()? };
            let mask_slice = unsafe { mask_arr.as_slice_mut()? };
            obs_slice
                .par_chunks_mut(obs_dim)
                .zip(mask_slice.par_chunks_mut(action_dim))
                .zip(self.envs.par_iter())
                .for_each(|((o, m), env)| {
                    env.write_obs(gd, o);
                    env.write_mask(gd, m);
                });
        }
        Ok((obs_arr, mask_arr))
    }

    /// Steps all envs in parallel, returns (obs, mask, info_dict_of_arrays).
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<bool>>, Bound<'py, PyDict>)> {
        let act_slice = actions.as_slice()?;
        let n = self.envs.len();
        assert_eq!(act_slice.len(), n, "actions len must match num_envs");
        let obs_dim = self.obs_dim;
        let gd = game_data();

        let obs_arr = PyArray2::<f32>::zeros(py, [n, obs_dim], false);
        let action_dim = self.action_dim;
        let mask_arr = PyArray2::<bool>::zeros(py, [n, action_dim], false);

        let done_arr = PyArray1::<bool>::zeros(py, [n], false);
        let won_round_arr = PyArray1::<bool>::zeros(py, [n], false);
        let r24_arr = PyArray1::<bool>::zeros(py, [n], false);
        let r80_arr = PyArray1::<bool>::zeros(py, [n], false);
        let busted_arr = PyArray1::<bool>::zeros(py, [n], false);
        let used_seal_arr = PyArray1::<bool>::zeros(py, [n], false);
        let ratio_delta_arr = PyArray1::<f32>::zeros(py, [n], false);
        let hand_score_arr = PyArray1::<u64>::zeros(py, [n], false);
        let best_hand_arr = PyArray1::<u64>::zeros(py, [n], false);
        let round_arr = PyArray1::<u16>::zeros(py, [n], false);
        let plays_arr = PyArray1::<i32>::zeros(py, [n], false);
        let info_arr = PyArray1::<i32>::zeros(py, [n], false);
        let ep_round_arr = PyArray1::<u16>::zeros(py, [n], false);
        let ep_r24_arr = PyArray1::<bool>::zeros(py, [n], false);
        let ep_best_arr = PyArray1::<u64>::zeros(py, [n], false);
        let ep_total_arr = PyArray1::<u64>::zeros(py, [n], false);

        let step_outs: Vec<StepOut> = {
            let obs_slice = unsafe { obs_arr.as_slice_mut()? };
            let mask_slice = unsafe { mask_arr.as_slice_mut()? };
            self.envs
                .par_iter_mut()
                .zip(act_slice.par_iter())
                .zip(obs_slice.par_chunks_mut(obs_dim))
                .zip(mask_slice.par_chunks_mut(action_dim))
                .map(|(((env, &act), o), m)| {
                    let out = env.step(gd, act as usize);
                    env.write_obs(gd, o);
                    env.write_mask(gd, m);
                    out
                })
                .collect()
        };

        {
            let s_done = unsafe { done_arr.as_slice_mut()? };
            let s_won = unsafe { won_round_arr.as_slice_mut()? };
            let s_r24 = unsafe { r24_arr.as_slice_mut()? };
            let s_r80 = unsafe { r80_arr.as_slice_mut()? };
            let s_bust = unsafe { busted_arr.as_slice_mut()? };
            let s_seal = unsafe { used_seal_arr.as_slice_mut()? };
            let s_rd = unsafe { ratio_delta_arr.as_slice_mut()? };
            let s_hs = unsafe { hand_score_arr.as_slice_mut()? };
            let s_bh = unsafe { best_hand_arr.as_slice_mut()? };
            let s_rnd = unsafe { round_arr.as_slice_mut()? };
            let s_pl = unsafe { plays_arr.as_slice_mut()? };
            let s_inf = unsafe { info_arr.as_slice_mut()? };
            let s_er = unsafe { ep_round_arr.as_slice_mut()? };
            let s_er24 = unsafe { ep_r24_arr.as_slice_mut()? };
            let s_eb = unsafe { ep_best_arr.as_slice_mut()? };
            let s_et = unsafe { ep_total_arr.as_slice_mut()? };

            for (i, o) in step_outs.into_iter().enumerate() {
                s_done[i] = o.done;
                s_won[i] = o.won_round;
                s_r24[i] = o.r24_cleared;
                s_r80[i] = o.r80_cleared;
                s_bust[i] = o.busted;
                s_seal[i] = o.used_seal;
                s_rd[i] = o.score_ratio_delta;
                s_hs[i] = o.hand_score;
                s_bh[i] = o.best_hand_score;
                s_rnd[i] = o.round_num;
                s_pl[i] = o.plays_left;
                s_inf[i] = o.info;
                s_er[i] = o.ep_final_round;
                s_er24[i] = o.ep_r24_cleared;
                s_eb[i] = o.ep_best_hand;
                s_et[i] = o.ep_total_score;
            }
        }

        let info = PyDict::new(py);
        info.set_item("done", done_arr)?;
        info.set_item("won_round", won_round_arr)?;
        info.set_item("r24_cleared", r24_arr)?;
        info.set_item("r80_cleared", r80_arr)?;
        info.set_item("busted", busted_arr)?;
        info.set_item("used_seal", used_seal_arr)?;
        info.set_item("score_ratio_delta", ratio_delta_arr)?;
        info.set_item("hand_score", hand_score_arr)?;
        info.set_item("best_hand_score", best_hand_arr)?;
        info.set_item("round", round_arr)?;
        info.set_item("plays_left", plays_arr)?;
        info.set_item("info", info_arr)?;
        info.set_item("ep_final_round", ep_round_arr)?;
        info.set_item("ep_r24_cleared", ep_r24_arr)?;
        info.set_item("ep_best_hand", ep_best_arr)?;
        info.set_item("ep_total_score", ep_total_arr)?;

        Ok((obs_arr, mask_arr, info))
    }

    /// Test helper: overwrite hidden pile order without touching visible state (for leak tests).
    pub fn debug_reverse_pile(&mut self, env_idx: usize) {
        self.envs[env_idx].st.pile.reverse();
    }
}
pub fn observe_from_trail(
    seed: u64,
    trail: &[i32],
    selected_orig_mask: u16,
    last_vis_picked: i8,
    endless_seed: Option<u64>,
    endless_trail: &[i32],
) -> (Vec<f32>, Vec<bool>, Vec<usize>, String) {
    let gd = game_data();
    let mut st = create_run(gd, seed, Some(0), false);
    for &act in trail {
        if let Some(next) = step_run(gd, &st, act) {
            st = next;
        } else {
            break;
        }
    }
    if st.done {
        if let Some(es) = endless_seed {
            st = create_endless_continuation(gd, &st, es);
            for &act in endless_trail {
                if let Some(next) = step_run(gd, &st, act) {
                    st = next;
                } else {
                    break;
                }
            }
        }
    }
    let sorted_idx = sort_hand_indices_rank(&st.hand);
    let st_deck = st.deck_idx;
    let slot = EnvSlot {
        st,
        sorted_idx: sorted_idx.clone(),
        selected_orig_mask,
        last_vis_picked,
        ep_steps: 0,
        next_seed: 1,
        endless_mode: false,
        r24_cleared_this_ep: false,
        current_ep_seed: seed,
        hard_prob: 0.0,
        hard_seeds: Vec::new(),
        deck_idx: st_deck,
        deck_weights: None,
        v2_mode: false,
    };
    let mut obs = vec![0.0f32; compute_obs_dim(gd)];
    let mut mask = vec![false; ACTION_DIM];
    slot.write_obs(gd, &mut obs);
    slot.write_mask(gd, &mut mask);
    let phase = slot.st.phase.as_str().to_string();
    (obs, mask, sorted_idx, phase)
}

pub fn observe_from_table_json(
    seed: u64,
    deck_slug: &str,
    inf_slugs: &[String],
    seal_slugs: &[String],
    round: usize,
    info: i32,
    plays: i32,
    discards: i32,
    round_score: u64,
    hand_ids: &[String],
    played_discarded_ids: &[String],
    hand_levels: [u8; 9],
    offers: [String; 4],
    rerolls: i32,
    grown: &[(String, f64)],
    inf_eff: &[(String, String)],
    mutations: &[String],
    last_hand_type: Option<&str>,
    last_played_ids: Option<&[String]>,
    pile_len: usize,
    phase_str: &str,
    total: u64,
    hands_played: u32,
    marks: u32,
    pairs: u32,
    done: bool,
    old: bool,
    trail_after: &[i32],
    selected_orig_mask: u16,
    last_vis_picked: i8,
) -> (Vec<f32>, Vec<bool>, Vec<usize>, Vec<String>, Vec<String>, String) {
    let gd = game_data();
    let deck_idx = *gd.deck_by_slug.get(deck_slug).unwrap_or(&0);
    let informants: Vec<usize> = inf_slugs.iter().filter_map(|s| gd.inf_by_slug.get(s).copied()).collect();
    let seals: Vec<usize> = seal_slugs.iter().filter_map(|s| gd.seal_by_slug.get(s).copied()).collect();
    let hand: Vec<Card> = hand_ids.iter().filter_map(|s| Card::from_id(s)).collect();
    let played_discarded: Vec<Card> = played_discarded_ids.iter().filter_map(|s| Card::from_id(s)).collect();
    let grown_vec: Vec<(usize, f64)> = grown
        .iter()
        .filter_map(|(k, v)| Some((*gd.inf_by_slug.get(k)?, *v)))
        .collect();
    let eff_vec: Vec<(usize, Effect)> = inf_eff
        .iter()
        .filter_map(|(k, v)| {
            let c = v.chars().next()?;
            Some((*gd.inf_by_slug.get(k)?, Effect::from_char(c)?))
        })
        .collect();
    let mut_vec: Vec<(bool, Card)> = mutations
        .iter()
        .filter_map(|m| {
            let is_add = m.starts_with('+');
            Some((is_add, Card::from_id(&m[1..])?))
        })
        .collect();
    let last_ht = last_hand_type.and_then(|s| gd.hand_by_slug.get(s).copied());
    let last_pl = last_played_ids.map(|arr| arr.iter().filter_map(|s| Card::from_id(s)).collect());
    let phase = match phase_str {
        "shop" => Phase::Shop,
        "over" => Phase::Over,
        _ => Phase::Play,
    };
    // Placeholder pile of exact length (write_obs only reads pile.len())
    let dummy_card = Card::new(0, 0, Insignia::None, Effect::None);
    let pile = vec![dummy_card; pile_len];

    let mut st = TableState {
        seed,
        deck_idx,
        informants,
        seals,
        round,
        info,
        plays,
        discards,
        round_score,
        hand,
        played_discarded,
        hand_levels,
        offers,
        rerolls,
        grown: grown_vec,
        inf_eff: eff_vec,
        mutations: mut_vec,
        last_hand_type: last_ht,
        last_played: last_pl,
        pile,
        phase,
        total,
        hands_played,
        best: None,
        won_rewards: Vec::new(),
        marks,
        pairs,
        done,
        old,
    };

    for (step_i, &act) in trail_after.iter().enumerate() {
        if let Some(next) = step_run(gd, &st, act) {
            st = next;
        } else {
            eprintln!("[bridge] trail_after replay stopped at step {step_i} (act={act}, phase={}, round={})", st.phase.as_str(), st.round);
            break;
        }
    }

    let sorted_idx = sort_hand_indices_rank(&st.hand);
    let out_inf_slugs: Vec<String> = st.informants.iter().map(|&i| gd.informants[i].slug.clone()).collect();
    let out_seal_slugs: Vec<String> = st.seals.iter().map(|&i| gd.seals[i].slug.clone()).collect();
    let out_phase = st.phase.as_str().to_string();
    let st_deck = st.deck_idx;
    let slot = EnvSlot {
        st,
        sorted_idx: sorted_idx.clone(),
        selected_orig_mask,
        last_vis_picked,
        ep_steps: 0,
        next_seed: 1,
        endless_mode: false,
        r24_cleared_this_ep: false,
        current_ep_seed: 0,
        hard_prob: 0.0,
        hard_seeds: Vec::new(),
        deck_idx: st_deck,
        deck_weights: None,
        v2_mode: false,
    };
    let mut obs = vec![0.0f32; compute_obs_dim(gd)];
    let mut mask = vec![false; ACTION_DIM];
    slot.write_obs(gd, &mut obs);
    slot.write_mask(gd, &mut mask);
    (obs, mask, sorted_idx, out_inf_slugs, out_seal_slugs, out_phase)
}

pub fn observe_from_trail_v2(
    seed: u64,
    deck_idx: usize,
    trail: &[i32],
    selected_orig_mask: u16,
    last_vis_picked: i8,
    endless_seed: Option<u64>,
    endless_trail: &[i32],
    v2_mode: bool,
) -> (Vec<f32>, Vec<bool>, Vec<usize>, Vec<String>, Vec<String>, String, usize, bool) {
    let gd = game_data();
    let mut st = create_run(gd, seed, Some(deck_idx), false);
    for &act in trail {
        if let Some(next) = step_run(gd, &st, act) {
            st = next;
        } else {
            break;
        }
    }
    if st.done {
        if let Some(es) = endless_seed {
            st = create_endless_continuation(gd, &st, es);
            for &act in endless_trail {
                if let Some(next) = step_run(gd, &st, act) {
                    st = next;
                } else {
                    break;
                }
            }
        }
    }
    let sorted_idx = sort_hand_indices_rank(&st.hand);
    let out_inf_slugs: Vec<String> = st.informants.iter().map(|&i| gd.informants[i].slug.clone()).collect();
    let out_seal_slugs: Vec<String> = st.seals.iter().map(|&i| gd.seals[i].slug.clone()).collect();
    let out_phase = st.phase.as_str().to_string();
    let out_round = st.round;
    let out_done = st.done;
    let st_deck = st.deck_idx;
    let slot = EnvSlot {
        st,
        sorted_idx: sorted_idx.clone(),
        selected_orig_mask,
        last_vis_picked,
        ep_steps: 0,
        next_seed: 1,
        endless_mode: false,
        r24_cleared_this_ep: false,
        current_ep_seed: seed,
        hard_prob: 0.0,
        hard_seeds: Vec::new(),
        deck_idx: st_deck,
        deck_weights: None,
        v2_mode,
    };
    let mut obs = vec![0.0f32; compute_obs_dim_mode(gd, v2_mode)];
    let mut mask = vec![false; if v2_mode { ACTION_DIM_V2 } else { ACTION_DIM }];
    slot.write_obs(gd, &mut obs);
    slot.write_mask(gd, &mut mask);
    (obs, mask, sorted_idx, out_inf_slugs, out_seal_slugs, out_phase, out_round, out_done)
}

#[allow(clippy::too_many_arguments)]
pub fn observe_from_table_json_v2(
    seed: u64,
    deck_slug: &str,
    inf_slugs: &[String],
    seal_slugs: &[String],
    round: usize,
    info: i32,
    plays: i32,
    discards: i32,
    round_score: u64,
    hand_ids: &[String],
    played_discarded_ids: &[String],
    hand_levels: [u8; 9],
    offers: [String; 4],
    rerolls: i32,
    grown: &[(String, f64)],
    inf_eff: &[(String, String)],
    mutations: &[String],
    last_hand_type: Option<&str>,
    last_played_ids: Option<&[String]>,
    pile_len: usize,
    phase_str: &str,
    total: u64,
    hands_played: u32,
    marks: u32,
    pairs: u32,
    done: bool,
    old: bool,
    trail_after: &[i32],
    selected_orig_mask: u16,
    last_vis_picked: i8,
    v2_mode: bool,
) -> (Vec<f32>, Vec<bool>, Vec<usize>, Vec<String>, Vec<String>, String) {
    let gd = game_data();
    let deck_idx = *gd.deck_by_slug.get(deck_slug).unwrap_or(&0);
    let informants: Vec<usize> = inf_slugs.iter().filter_map(|s| gd.inf_by_slug.get(s).copied()).collect();
    let seals: Vec<usize> = seal_slugs.iter().filter_map(|s| gd.seal_by_slug.get(s).copied()).collect();
    let hand: Vec<Card> = hand_ids.iter().filter_map(|s| Card::from_id(s)).collect();
    let played_discarded: Vec<Card> = played_discarded_ids.iter().filter_map(|s| Card::from_id(s)).collect();
    let grown_vec: Vec<(usize, f64)> = grown.iter().filter_map(|(k, v)| Some((*gd.inf_by_slug.get(k)?, *v))).collect();
    let eff_vec: Vec<(usize, Effect)> = inf_eff.iter().filter_map(|(k, v)| Some((*gd.inf_by_slug.get(k)?, Effect::from_char(v.chars().next()?)?))).collect();
    let mut_vec: Vec<(bool, Card)> = mutations.iter().filter_map(|m| Some((m.starts_with('+'), Card::from_id(&m[1..])?))).collect();
    let last_ht = last_hand_type.and_then(|s| gd.hand_by_slug.get(s).copied());
    let last_pl = last_played_ids.map(|arr| arr.iter().filter_map(|s| Card::from_id(s)).collect());
    let phase = match phase_str { "shop" => Phase::Shop, "over" => Phase::Over, _ => Phase::Play };
    let pile = vec![Card::new(0, 0, Insignia::None, Effect::None); pile_len];
    let mut st = TableState {
        seed, deck_idx, informants, seals, round, info, plays, discards, round_score,
        hand, played_discarded, hand_levels, offers, rerolls, grown: grown_vec, inf_eff: eff_vec,
        mutations: mut_vec, last_hand_type: last_ht, last_played: last_pl, pile, phase,
        total, hands_played, best: None, won_rewards: Vec::new(), marks, pairs, done, old,
    };
    for (step_i, &act) in trail_after.iter().enumerate() {
        if let Some(next) = step_run(gd, &st, act) { st = next; } else {
            eprintln!("[bridge] trail_after replay stopped at step {step_i} (act={act}, phase={}, round={})", st.phase.as_str(), st.round);
            break;
        }
    }
    let sorted_idx = sort_hand_indices_rank(&st.hand);
    let out_inf_slugs: Vec<String> = st.informants.iter().map(|&i| gd.informants[i].slug.clone()).collect();
    let out_seal_slugs: Vec<String> = st.seals.iter().map(|&i| gd.seals[i].slug.clone()).collect();
    let out_phase = st.phase.as_str().to_string();
    let st_deck = st.deck_idx;
    let slot = EnvSlot {
        st, sorted_idx: sorted_idx.clone(), selected_orig_mask, last_vis_picked,
        ep_steps: 0, next_seed: 1, endless_mode: false, r24_cleared_this_ep: false,
        current_ep_seed: seed, hard_prob: 0.0, hard_seeds: Vec::new(), deck_idx: st_deck,
        deck_weights: None, v2_mode,
    };
    let mut obs = vec![0.0f32; compute_obs_dim_mode(gd, v2_mode)];
    let mut mask = vec![false; if v2_mode { ACTION_DIM_V2 } else { ACTION_DIM }];
    slot.write_obs(gd, &mut obs);
    slot.write_mask(gd, &mut mask);
    (obs, mask, sorted_idx, out_inf_slugs, out_seal_slugs, out_phase)
}
