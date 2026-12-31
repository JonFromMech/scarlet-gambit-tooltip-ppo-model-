use crate::data::GameData;
use crate::rng::prng;
use crate::scoring::{
    build_rules, compute_limits, eval_growing_times, find_best_hands_by_type,
    growing_defaults, is_face_card, remove_cards_once, round4, RunLimits,
};
use crate::types::{
    Card, Effect, Insignia, RewardEntry, TableState, HAND_SLUGS, MAX_DISCARDS, MAX_INFO,
    MAX_PLAYS, MAX_ROUND_SCORE,
};

#[derive(Clone, Copy)]
pub struct SealDef {
    pub n: usize,
    pub ins: Option<Insignia>,
    pub eff: Option<Effect>,
    pub suit: Option<u8>,
    pub kind: SealKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SealKind {
    Modify,
    Copy,
    Destroy,
    Info,
}

pub fn seal_def(slug: &str) -> SealDef {
    match slug {
        "empowerment" => SealDef { n: 2, ins: Some(Insignia::Bellow), eff: None, suit: None, kind: SealKind::Modify },
        "ascension" => SealDef { n: 2, ins: Some(Insignia::Seize), eff: None, suit: None, kind: SealKind::Modify },
        "alchemy" => SealDef { n: 1, ins: Some(Insignia::Morph), eff: None, suit: None, kind: SealKind::Modify },
        "transformation" => SealDef { n: 1, ins: Some(Insignia::Chaos), eff: None, suit: None, kind: SealKind::Modify },
        "disappearance" => SealDef { n: 1, ins: Some(Insignia::Lurk), eff: None, suit: None, kind: SealKind::Modify },
        "offering" => SealDef { n: 1, ins: Some(Insignia::Sacrifice), eff: None, suit: None, kind: SealKind::Modify },
        "chains" => SealDef { n: 1, ins: Some(Insignia::Bind), eff: None, suit: None, kind: SealKind::Modify },
        "opportunity" => SealDef { n: 1, ins: Some(Insignia::Chance), eff: None, suit: None, kind: SealKind::Modify },
        "deterrence" => SealDef { n: 1, ins: None, eff: Some(Effect::Fear), suit: None, kind: SealKind::Modify },
        "affectation" => SealDef { n: 1, ins: None, eff: Some(Effect::Cunning), suit: None, kind: SealKind::Modify },
        "ingratiation" => SealDef { n: 1, ins: None, eff: Some(Effect::Delight), suit: None, kind: SealKind::Modify },
        "frost-over" => SealDef { n: 3, ins: None, eff: None, suit: Some(3), kind: SealKind::Modify },
        "spout-wings" => SealDef { n: 3, ins: None, eff: None, suit: Some(2), kind: SealKind::Modify },
        "verdant-growth" => SealDef { n: 3, ins: None, eff: None, suit: Some(0), kind: SealKind::Modify },
        "moonlight-fervour" => SealDef { n: 3, ins: None, eff: None, suit: Some(1), kind: SealKind::Modify },
        "fission" => SealDef { n: 1, ins: None, eff: None, suit: None, kind: SealKind::Copy },
        "decay" => SealDef { n: 2, ins: None, eff: None, suit: None, kind: SealKind::Destroy },
        "data-leak" => SealDef { n: 0, ins: None, eff: None, suit: None, kind: SealKind::Info },
        _ => panic!("unknown seal {slug}"),
    }
}

#[derive(Clone, Debug)]
pub struct ParsedOffer {
    pub kind: char, // 'i', 'l', 's'
    pub idx: usize,
    pub slug: String,
    pub eff: Effect,
    pub price: i32,
}

pub fn parse_offer(gd: &GameData, token: &str) -> Option<ParsedOffer> {
    if token.is_empty() {
        return None;
    }
    let (head, eff_str) = match token.split_once(':') {
        Some((a, b)) => (a, Some(b)),
        None => (token, None),
    };
    let (k_str, slug) = head.split_once('.')?;
    let kind = k_str.chars().next()?;
    let eff = if kind == 'i' {
        match eff_str {
            Some(es) => Effect::from_char(es.chars().next()?)?,
            None => Effect::None,
        }
    } else {
        Effect::None
    };
    let (idx, base_price) = match kind {
        'l' => (*gd.hand_by_slug.get(slug)?, 3),
        'i' => {
            let idx = *gd.inf_by_slug.get(slug)?;
            (idx, gd.informants[idx].price)
        }
        's' => {
            let idx = *gd.seal_by_slug.get(slug)?;
            (idx, gd.seals[idx].price)
        }
        _ => return None,
    };
    Some(ParsedOffer {
        kind,
        idx,
        slug: slug.to_string(),
        eff,
        price: base_price + eff.extra_price(),
    })
}

pub fn informant_sell_price(gd: &GameData, inf_idx: usize, eff: Effect) -> i32 {
    (gd.informants[inf_idx].price + eff.extra_price()) / 2
}

pub fn round_goal(gd: &GameData, round: usize) -> u64 {
    gd.lounge.goals.get(round - 1).copied().unwrap_or(0)
}

pub fn refresh_cost(rerolls: i32) -> i32 {
    4 + rerolls
}

pub fn grow_informants(gd: &GameData, st: &mut TableState, at: &str, mut times_fn: impl FnMut(usize, &str) -> f64) {
    for &inf_idx in &st.informants {
        let slug = &gd.informants[inf_idx].slug;
        if let Some((step_n, _, from, ev_at)) = growing_defaults(slug) {
            if ev_at == at {
                let delta = step_n * times_fn(inf_idx, slug);
                if delta != 0.0 {
                    if let Some((_, val)) = st.grown.iter_mut().find(|(k, _)| *k == inf_idx) {
                        *val = round4(*val + delta);
                    } else {
                        st.grown.push((inf_idx, round4(from + delta)));
                    }
                }
            }
        }
    }
}

pub fn append_mutation(mutations: &mut Vec<(bool, Card)>, is_add: bool, card: Card) {
    if let Some(pos) = mutations.iter().position(|&(op, c)| op == !is_add && c == card) {
        mutations.remove(pos);
    } else {
        mutations.push((is_add, card));
    }
}

pub fn apply_card_mutation(gd: &GameData, st: &mut TableState, target: Card, suit: Option<u8>, ins: Option<Insignia>, eff: Option<Effect>, kind: SealKind) {
    let new_card = Card {
        raw_rank: target.raw_rank,
        raw_suit: suit.unwrap_or(target.raw_suit),
        ins: ins.unwrap_or(target.ins),
        eff: eff.unwrap_or(target.eff),
    };

    if kind != SealKind::Copy {
        append_mutation(&mut st.mutations, false, target);
    }
    if kind != SealKind::Destroy {
        append_mutation(&mut st.mutations, true, if kind == SealKind::Copy { target } else { new_card });
    }

    if let Some(pos) = st.hand.iter().position(|&c| c == target) {
        match kind {
            SealKind::Destroy => { st.hand.remove(pos); }
            SealKind::Copy => st.hand.push(target),
            _ => st.hand[pos] = new_card,
        }
    }

    let faces_all = st.informants.iter().any(|&i| gd.informants[i].slug == "ensemble");
    let was_face = is_face_card(
        target,
        crate::types::Rules { all: false, four: false, gap: false, merge: false, faces: faces_all },
    );

    if kind == SealKind::Destroy {
        grow_informants(gd, st, "gone", |_, slug| {
            if slug == "spy" { if was_face { 1.0 } else { 0.0 } } else { 1.0 }
        });
    } else if kind == SealKind::Copy {
        grow_informants(gd, st, "more", |_, _| 1.0);
    }
}

pub fn consume_seal(gd: &GameData, st: &mut TableState, seal_idx: usize) {
    if seal_def(&gd.seals[seal_idx].slug).kind == SealKind::Info {
        st.info = (st.info * 2).clamp(0, MAX_INFO);
    }
    st.seals.retain(|&s| s != seal_idx);
    grow_informants(gd, st, "seal", |_, _| 1.0);
}

pub fn apply_play_to_run(gd: &GameData, st: &mut TableState, hand_type: usize, played_ordered: &[Card], on_len: usize, score: u64) {
    let rules = build_rules(gd, &st.informants);
    let dev_idx = gd.inf_by_slug["devouring-crown"];
    let strip_ins = !st.old && st.informants.contains(&dev_idx);
    let stored: Vec<Card> = if strip_ins {
        played_ordered.iter().map(|c| c.strip_insignia()).collect()
    } else {
        played_ordered.to_vec()
    };

    st.round_score = st.round_score.saturating_add(score).min(MAX_ROUND_SCORE);
    st.plays = (st.plays - 1).clamp(0, MAX_PLAYS);
    st.hand = remove_cards_once(&st.hand, played_ordered);
    st.played_discarded.extend_from_slice(&stored);
    st.last_hand_type = Some(hand_type);
    st.last_played = Some(stored.clone());

    for (old_c, new_c) in played_ordered.iter().zip(stored.iter()) {
        if old_c != new_c {
            append_mutation(&mut st.mutations, false, *old_c);
            append_mutation(&mut st.mutations, true, *new_c);
        }
    }

    grow_informants(gd, st, "hand", |_, slug| {
        eval_growing_times(slug, hand_type, played_ordered, on_len, rules)
    });
}

pub fn apply_discard_to_run(gd: &GameData, st: &mut TableState, cards: &[Card]) {
    let rules = build_rules(gd, &st.informants);
    let face_count = cards.iter().filter(|&&c| is_face_card(c, rules)).count() as f64;
    let has_chronicle = st.informants.iter().any(|&i| gd.informants[i].slug == "commoners-chronicle");
    let chronicle_bonus = if has_chronicle && cards.iter().filter(|c| c.ins != Insignia::None).count() >= 2 {
        5
    } else {
        0
    };

    st.discards = (st.discards - 1).clamp(0, MAX_DISCARDS);
    st.info = (st.info + chronicle_bonus).clamp(0, MAX_INFO);
    st.hand = remove_cards_once(&st.hand, cards);
    st.played_discarded.extend_from_slice(cards);

    grow_informants(gd, st, "discard", |_, _| face_count);
}

pub fn compute_round_rewards(gd: &GameData, st: &TableState) -> Vec<RewardEntry> {
    let limits = compute_limits(gd, st.deck_idx, &st.informants, &st.inf_eff);
    let won_in_one = limits.plays - st.plays <= 1;
    let bind_cnt = st.hand.iter().filter(|c| c.ins == Insignia::Bind).count() as i32;
    let is_flowing = gd.decks[st.deck_idx].slug == "flowing-source";

    let mut out = vec![
        RewardEntry { slug: "win".to_string(), n: gd.lounge.win },
        RewardEntry { slug: "plays".to_string(), n: st.plays },
        if is_flowing {
            RewardEntry { slug: "discards".to_string(), n: st.discards }
        } else {
            RewardEntry { slug: "bonus".to_string(), n: 5.min(st.info / 5) }
        },
    ];
    for &idx in &st.informants {
        if gd.informants[idx].slug == "silverium-insight" {
            out.push(RewardEntry { slug: "silverium-insight".to_string(), n: 4 });
        }
    }
    if st.informants.iter().any(|&i| gd.informants[i].slug == "double-dealer") && !won_in_one {
        out.push(RewardEntry { slug: "double-dealer".to_string(), n: 3 });
    }
    if bind_cnt > 0 {
        out.push(RewardEntry { slug: "bind".to_string(), n: 3 * bind_cnt });
    }
    out.into_iter().filter(|r| r.n > 0).collect()
}

pub fn settle_round_to_shop(gd: &GameData, st: &mut TableState) -> Vec<RewardEntry> {
    let limits = compute_limits(gd, st.deck_idx, &st.informants, &st.inf_eff);
    let won_in_one = limits.plays - st.plays <= 1;
    let rewards = compute_round_rewards(gd, st);
    let total_reward: i32 = rewards.iter().map(|r| r.n).sum();
    let discards_left = st.discards;

    grow_informants(gd, st, "won", |_, slug| {
        if slug == "austerity" {
            if discards_left >= 3 { 1.0 } else { 0.0 }
        } else if won_in_one {
            1.0
        } else {
            0.0
        }
    });

    st.info = (st.info + total_reward).clamp(0, MAX_INFO);
    st.round = gd.lounge.goals.len().min(st.round + 1);
    st.round_score = 0;
    st.plays = limits.plays;
    st.discards = limits.discards;
    st.hand.clear();
    st.played_discarded.clear();
    st.rerolls = 0;
    rewards
}

pub fn sync_limits_change(st: &mut TableState, old_lim: &RunLimits, new_lim: &RunLimits) {
    st.grown.retain(|(k, _)| st.informants.contains(k));
    st.inf_eff.retain(|(k, _)| st.informants.contains(k));
    st.plays = (st.plays + new_lim.plays - old_lim.plays).clamp(0, MAX_PLAYS);
    st.discards = (st.discards + new_lim.discards - old_lim.discards).clamp(0, MAX_DISCARDS);
}

pub fn reroll_shop(gd: &GameData, st: &mut TableState) {
    let cost = refresh_cost(st.rerolls);
    st.info = (st.info - cost).clamp(0, MAX_INFO);
    st.rerolls += 1;
    st.offers = Default::default();
    grow_informants(gd, st, "refresh", |_, _| 1.0);
}

pub fn buy_shop_offer(gd: &GameData, st: &mut TableState, slot_idx: usize, offer: &ParsedOffer) {
    st.info = (st.info - offer.price).clamp(0, MAX_INFO);
    st.offers[slot_idx].clear();

    match offer.kind {
        'l' => {
            st.hand_levels[offer.idx] = (st.hand_levels[offer.idx] + 1).min(30);
        }
        's' => {
            st.seals.retain(|&s| s != offer.idx);
            st.seals.push(offer.idx);
            if st.seals.len() > 2 {
                let start = st.seals.len() - 2;
                st.seals = st.seals[start..].to_vec();
            }
        }
        'i' => {
            let old_lim = compute_limits(gd, st.deck_idx, &st.informants, &st.inf_eff);
            let mut next_inf = st.informants.clone();
            let mut refund = 0;
            if !next_inf.contains(&offer.idx) {
                next_inf.push(offer.idx);
                if offer.eff != Effect::None {
                    st.inf_eff.retain(|(k, _)| *k != offer.idx);
                    st.inf_eff.push((offer.idx, offer.eff));
                }
                let max_places = compute_limits(gd, st.deck_idx, &next_inf, &st.inf_eff).places;
                if next_inf.len() > max_places {
                    let ref_cards: Vec<Card> = if !st.hand.is_empty() {
                        st.hand.clone()
                    } else {
                        st.last_played.clone().unwrap_or_default()
                    };
                    let mut best_drop = None;
                    let mut best_sc: i128 = -1;
                    for &drop_idx in &st.informants {
                        let cand_inf: Vec<usize> = next_inf.iter().copied().filter(|&x| x != drop_idx).collect();
                        let mut tmp = st.clone();
                        tmp.informants = cand_inf;
                        let sc = find_best_hands_by_type(gd, &tmp, &ref_cards)
                            .first()
                            .map(|h| h.score as i128)
                            .unwrap_or(0);
                        if sc > best_sc {
                            best_sc = sc;
                            best_drop = Some(drop_idx);
                        }
                    }
                    if let Some(drop_idx) = best_drop {
                        next_inf.retain(|&x| x != drop_idx);
                        let drop_eff = st.inf_eff.iter().find(|&&(k, _)| k == drop_idx).map(|&(_, e)| e).unwrap_or(Effect::None);
                        refund += informant_sell_price(gd, drop_idx, drop_eff);
                    }
                }
            }
            st.informants = next_inf;
            st.info = (st.info + refund).clamp(0, MAX_INFO);
            let new_lim = compute_limits(gd, st.deck_idx, &st.informants, &st.inf_eff);
            sync_limits_change(st, &old_lim, &new_lim);
        }
        _ => {}
    }
}

pub fn generate_shop_offers(gd: &GameData, st: &TableState) -> [String; 4] {
    let rarity_weights: [f64; 5] = [0.0, 128.0, 57.0, 71.0, 89.0];
    let eff_entries: [(&str, f64); 5] = [
        ("", 8130.0),
        ("f", 800.0),
        ("u", 560.0),
        ("d", 300.0),
        ("v", 210.0),
    ];

    let is_excluded_inf = |slug: &str| {
        matches!(
            slug,
            "streak-crown"
                | "professional-quaffer"
                | "fortune-crown"
                | "horned-crown"
                | "goodwill-crown"
                | "speculator"
                | "collector"
        )
    };
    let seal_weight = |idx: usize, weights: [f64; 3]| -> f64 {
        match idx {
            3 => weights[1],
            17 => weights[2],
            15 => 0.0,
            _ => weights[0],
        }
    };
    let weighted_pick = |entries: &[(String, f64)], rand01: f64| -> String {
        let total: f64 = entries.iter().map(|(_, w)| *w).sum();
        let mut rem = rand01 * total;
        for (tok, w) in entries {
            rem -= *w;
            if rem < 0.0 {
                return tok.clone();
            }
        }
        entries.last().map(|(t, _)| t.clone()).unwrap_or_default()
    };

    let mut picked: Vec<String> = Vec::with_capacity(4);
    let already_picked = |picked: &[String], tok: &str| -> bool {
        picked.iter().any(|p| p.split(':').next() == Some(tok))
    };

    for slot in 0u32..2 {
        let mut pool: Vec<(String, f64)> = Vec::new();
        for (idx, inf) in gd.informants.iter().enumerate() {
            let tok = format!("i.{}", inf.slug);
            let w = if is_excluded_inf(&inf.slug) || st.informants.contains(&idx) {
                0.0
            } else {
                rarity_weights[inf.rarity]
            };
            if w > 0.0 && !already_picked(&picked, &tok) {
                pool.push((tok, w));
            }
        }
        for slug in HAND_SLUGS {
            let tok = format!("l.{slug}");
            if !already_picked(&picked, &tok) {
                pool.push((tok, 159.0));
            }
        }
        for (idx, seal) in gd.seals.iter().enumerate() {
            let tok = format!("s.{}", seal.slug);
            let w = if seal.slug == "opportunity" || st.seals.contains(&idx) {
                0.0
            } else {
                seal_weight(idx, [83.0, 72.0, 114.0])
            };
            if w > 0.0 && !already_picked(&picked, &tok) {
                pool.push((tok, w));
            }
        }

        let choice = weighted_pick(&pool, prng(st.seed, &[2, st.round as u32, st.rerolls as u32, slot, 0]));
        if choice.starts_with('i') {
            let eff_pool: Vec<(String, f64)> = eff_entries.iter().map(|&(e, w)| (e.to_string(), w)).collect();
            let eff = weighted_pick(&eff_pool, prng(st.seed, &[2, st.round as u32, st.rerolls as u32, slot, 1]));
            if eff.is_empty() {
                picked.push(choice);
            } else {
                picked.push(format!("{choice}:{eff}"));
            }
        } else {
            picked.push(choice);
        }
    }

    let drink_pool: Vec<(String, f64)> = HAND_SLUGS
        .iter()
        .map(|s| format!("l.{s}"))
        .filter(|tok| !already_picked(&picked, tok))
        .map(|tok| (tok, 1.0))
        .collect();
    picked.push(weighted_pick(&drink_pool, prng(st.seed, &[2, st.round as u32, st.rerolls as u32, 2, 0])));

    let seal_pool: Vec<(String, f64)> = gd
        .seals
        .iter()
        .enumerate()
        .filter_map(|(idx, seal)| {
            let tok = format!("s.{}", seal.slug);
            let w = if seal.slug == "opportunity" || st.seals.contains(&idx) {
                0.0
            } else {
                seal_weight(idx, [580.0, 500.0, 800.0])
            };
            if w > 0.0 && !already_picked(&picked, &tok) {
                Some((tok, w))
            } else {
                None
            }
        })
        .collect();
    picked.push(weighted_pick(&seal_pool, prng(st.seed, &[2, st.round as u32, st.rerolls as u32, 3, 0])));

    [picked[0].clone(), picked[1].clone(), picked[2].clone(), picked[3].clone()]
}