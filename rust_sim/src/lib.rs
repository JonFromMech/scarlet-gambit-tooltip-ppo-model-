pub mod data;
pub mod engine;
pub mod rng;
pub mod scoring;
pub mod shop;
pub mod types;
pub mod vec_env;

use crate::data::game_data;
use crate::engine::{create_endless_continuation, create_run, step_run};
use crate::rng::prng;
use crate::scoring::{hand_slug, score_hand};
use crate::types::{BestHandRecord, Card, Effect, Phase, RewardEntry, TableState};
use pyo3::prelude::*;
use crate::vec_env::{observe_from_table_json, observe_from_table_json_v2, observe_from_trail, observe_from_trail_v2, ScarletVecEnv};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
struct PlanJson {
    d: String,
    i: Vec<String>,
    s: Vec<String>,
    h: String,
    lv: u8,
    c: Vec<String>,
}

#[derive(Serialize)]
struct RunJson {
    g: usize,
    r: usize,
    m: i32,
    p: i32,
    q: i32,
    y: u64,
    h: Vec<String>,
    x: Vec<String>,
    v: [u8; 9],
    o: [String; 4],
    n: i32,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    w: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    e: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    z: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    k: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    j: Option<Vec<String>>,
}

#[derive(Serialize)]
struct BJson {
    plan: PlanJson,
    run: RunJson,
}

#[derive(Serialize)]
struct TableJson {
    seed: u64,
    b: BJson,
    pile: Vec<String>,
    phase: String,
    total: u64,
    hands: u32,
    best: Option<BestHandRecord>,
    won: Vec<RewardEntry>,
    marks: u32,
    pairs: u32,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    done: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    old: bool,
}

fn to_table_json(st: &TableState) -> TableJson {
    let gd = game_data();
    let w: BTreeMap<String, f64> = st
        .grown
        .iter()
        .map(|&(k, v)| (gd.informants[k].slug.clone(), v))
        .collect();
    let e: BTreeMap<String, String> = st
        .inf_eff
        .iter()
        .filter(|&&(_, ef)| ef != Effect::None)
        .map(|&(k, ef)| (gd.informants[k].slug.clone(), ef.as_str().to_string()))
        .collect();
    let z: Vec<String> = st
        .mutations
        .iter()
        .map(|&(is_add, c)| format!("{}{}", if is_add { "+" } else { "-" }, c.to_id()))
        .collect();

    TableJson {
        seed: st.seed,
        b: BJson {
            plan: PlanJson {
                d: gd.decks[st.deck_idx].slug.clone(),
                i: st.informants.iter().map(|&idx| gd.informants[idx].slug.clone()).collect(),
                s: st.seals.iter().map(|&idx| gd.seals[idx].slug.clone()).collect(),
                h: "one-pair".to_string(),
                lv: 1,
                c: vec![],
            },
            run: RunJson {
                g: 0,
                r: st.round,
                m: st.info,
                p: st.plays,
                q: st.discards,
                y: st.round_score,
                h: st.hand.iter().map(|c| c.to_id()).collect(),
                x: st.played_discarded.iter().map(|c| c.to_id()).collect(),
                v: st.hand_levels,
                o: st.offers.clone(),
                n: st.rerolls,
                w,
                e,
                z,
                k: st.last_hand_type.map(|ht| hand_slug(ht).to_string()),
                j: st.last_played.as_ref().map(|v| v.iter().map(|c| c.to_id()).collect()),
            },
        },
        pile: st.pile.iter().map(|c| c.to_id()).collect(),
        phase: st.phase.as_str().to_string(),
        total: st.total,
        hands: st.hands_played,
        best: st.best.clone(),
        won: st.won_rewards.clone(),
        marks: st.marks,
        pairs: st.pairs,
        done: st.done,
        old: st.old,
    }
}

#[pyfunction]
fn ping() -> &'static str {
    "scarlet_gambit_rs OK"
}

#[pyfunction]
fn debug_prng(seed: u64, args: Vec<u32>) -> f64 {
    prng(seed, &args)
}

#[pyfunction]
fn debug_replay_run(seed: u64, deck_index: usize, actions: Vec<i32>, endless_seed: Option<u64>) -> PyResult<Vec<String>> {
    let gd = game_data();
    let mut st = create_run(gd, seed, Some(deck_index), false);
    let mut trace = vec![serde_json::to_string(&to_table_json(&st)).unwrap()];
    for act in actions {
        match step_run(gd, &st, act) {
            Some(next) => {
                st = next;
                trace.push(serde_json::to_string(&to_table_json(&st)).unwrap());
                if st.phase == Phase::Over {
                    if st.done {
                        if let Some(es) = endless_seed {
                            st = create_endless_continuation(gd, &st, es);
                            trace.push(serde_json::to_string(&to_table_json(&st)).unwrap());
                            continue;
                        }
                    }
                    break;
                }
            }
            None => break,
        }
    }
    Ok(trace)
}

#[pyfunction]
fn debug_score_hand(
    deck_idx: usize,
    informants: Vec<String>,
    inf_eff: Vec<(String, String)>,
    grown: Vec<(String, f64)>,
    hand_levels: [u8; 9],
    plays: i32,
    discards: i32,
    mutations: Vec<String>,
    played_ids: Vec<String>,
    held_ids: Vec<String>,
) -> PyResult<(String, f64, f64, u64)> {
    let gd = game_data();
    let mut st = create_run(gd, 1, Some(deck_idx), false);
    st.informants = informants.iter().map(|s| gd.inf_by_slug[s]).collect();
    st.inf_eff = inf_eff
        .iter()
        .filter_map(|(k, v)| Some((gd.inf_by_slug[k], Effect::from_char(v.chars().next()?)?)))
        .collect();
    st.grown = grown.iter().map(|(k, v)| (gd.inf_by_slug[k], *v)).collect();
    st.hand_levels = hand_levels;
    st.plays = plays;
    st.discards = discards;
    st.mutations = mutations
        .iter()
        .filter_map(|m| Some((m.starts_with('+'), Card::from_id(&m[1..])?)))
        .collect();
    let played: Vec<Card> = played_ids.iter().filter_map(|s| Card::from_id(s)).collect();
    let held: Vec<Card> = held_ids.iter().filter_map(|s| Card::from_id(s)).collect();
    let scored = score_hand(gd, &st, &played, &held);
    Ok((hand_slug(scored.hand_type).to_string(), scored.chips, scored.integrity, scored.score))
}

#[pymodule]
fn scarlet_gambit_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_function(wrap_pyfunction!(debug_prng, m)?)?;
    m.add_function(wrap_pyfunction!(debug_replay_run, m)?)?;
    m.add_function(wrap_pyfunction!(debug_score_hand, m)?)?;
    m.add_class::<ScarletVecEnv>()?;
    m.add_function(wrap_pyfunction!(agent_observe_from_trail, m)?)?;
    m.add_function(wrap_pyfunction!(agent_observe_from_table, m)?)?;
    m.add_function(wrap_pyfunction!(agent_meta_from_trail, m)?)?;
    Ok(())
}
#[pyfunction]
#[pyo3(signature = (seed, trail, selected_orig_mask, last_vis_picked, endless_seed=None, endless_trail=vec![]))]
fn agent_observe_from_trail(
    seed: u64,
    trail: Vec<i32>,
    selected_orig_mask: u16,
    last_vis_picked: i8,
    endless_seed: Option<u64>,
    endless_trail: Vec<i32>,
) -> (Vec<f32>, Vec<bool>, Vec<usize>, String) {
    observe_from_trail(seed, &trail, selected_orig_mask, last_vis_picked, endless_seed, &endless_trail)
}
#[pyfunction]
#[pyo3(signature = (
    deck_slug, inf_slugs, seal_slugs, round, info, plays, discards, round_score,
    hand_ids, played_discarded_ids, hand_levels, offers, rerolls, grown, inf_eff,
    mutations, pile_len, phase_str, total, hands_played, marks, pairs, done, old,
    last_hand_type=None, last_played_ids=None, trail_after=vec![], selected_orig_mask=0, last_vis_picked=-1, seed=0, v2_mode=false
))]
#[allow(clippy::too_many_arguments)]
fn agent_observe_from_table(
    deck_slug: String,
    inf_slugs: Vec<String>,
    seal_slugs: Vec<String>,
    round: usize,
    info: i32,
    plays: i32,
    discards: i32,
    round_score: u64,
    hand_ids: Vec<String>,
    played_discarded_ids: Vec<String>,
    hand_levels: [u8; 9],
    offers: [String; 4],
    rerolls: i32,
    grown: Vec<(String, f64)>,
    inf_eff: Vec<(String, String)>,
    mutations: Vec<String>,
    pile_len: usize,
    phase_str: String,
    total: u64,
    hands_played: u32,
    marks: u32,
    pairs: u32,
    done: bool,
    old: bool,
    last_hand_type: Option<String>,
    last_played_ids: Option<Vec<String>>,
    trail_after: Vec<i32>,
    selected_orig_mask: u16,
    last_vis_picked: i8,
    seed: u64,
    v2_mode: bool,
) -> (Vec<f32>, Vec<bool>, Vec<usize>, Vec<String>, Vec<String>, String) {
    observe_from_table_json_v2(
        seed,
        &deck_slug, &inf_slugs, &seal_slugs, round, info, plays, discards, round_score,
        &hand_ids, &played_discarded_ids, hand_levels, offers, rerolls, &grown, &inf_eff,
        &mutations, last_hand_type.as_deref(), last_played_ids.as_deref(), pile_len, &phase_str,
        total, hands_played, marks, pairs, done, old, &trail_after, selected_orig_mask, last_vis_picked, v2_mode,
    )
}

#[pyfunction]
#[pyo3(signature = (seed, trail, selected_orig_mask, last_vis_picked, endless_seed=None, endless_trail=vec![], deck_idx=0, v2_mode=false))]
fn agent_meta_from_trail(
    seed: u64,
    trail: Vec<i32>,
    selected_orig_mask: u16,
    last_vis_picked: i8,
    endless_seed: Option<u64>,
    endless_trail: Vec<i32>,
    deck_idx: usize,
    v2_mode: bool,
) -> (Vec<f32>, Vec<bool>, Vec<usize>, Vec<String>, Vec<String>, String, usize, bool) {
    return observe_from_trail_v2(seed, deck_idx, &trail, selected_orig_mask, last_vis_picked, endless_seed, &endless_trail, v2_mode);
    let gd = game_data();
    let mut st = create_run(gd, seed, Some(0), false);
    for &act in &trail {
        if let Some(next) = step_run(gd, &st, act) {
            st = next;
        } else {
            break;
        }
    }
    if st.done {
        if let Some(es) = endless_seed {
            st = create_endless_continuation(gd, &st, es);
            for &act in &endless_trail {
                if let Some(next) = step_run(gd, &st, act) {
                    st = next;
                } else {
                    break;
                }
            }
        }
    }
    let sorted_idx = crate::vec_env::sort_hand_indices_rank(&st.hand);
    let out_inf_slugs: Vec<String> = st.informants.iter().map(|&i| gd.informants[i].slug.clone()).collect();
    let out_seal_slugs: Vec<String> = st.seals.iter().map(|&i| gd.seals[i].slug.clone()).collect();
    let out_phase = st.phase.as_str().to_string();
    let out_round = st.round;
    let out_done = st.done;
    let (obs, mask, _, _) = observe_from_trail(seed, &trail, selected_orig_mask, last_vis_picked, endless_seed, &endless_trail);
    (obs, mask, sorted_idx, out_inf_slugs, out_seal_slugs, out_phase, out_round, out_done)
}
