use crate::data::GameData;
use crate::rng::prng;
use crate::scoring::{build_deck_cards, compute_limits, hand_slug, score_hand};
use crate::shop::{
    apply_card_mutation, apply_discard_to_run, apply_play_to_run, buy_shop_offer, consume_seal,
    generate_shop_offers, informant_sell_price, parse_offer, refresh_cost, reroll_shop,
    round_goal, seal_def, settle_round_to_shop, sync_limits_change, ParsedOffer, SealKind,
};
use crate::types::{
    BestHandRecord, Card, Effect, Insignia, Phase, TableState, ACTION_STRIDE, MAX_INFO,
    MAX_TOTAL_SCORE,
};
use std::collections::HashMap;

pub fn decode_index_mask(mask: i32, hand_len: usize) -> Option<Vec<usize>> {
    if mask < 0 || (hand_len < 31 && (mask >> hand_len) != 0) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..hand_len {
        if (mask & (1 << i)) != 0 {
            out.push(i);
        }
    }
    Some(out)
}

pub fn shuffle_deck(gd: &GameData, st: &TableState) -> Vec<Card> {
    let cards = build_deck_cards(&gd.decks[st.deck_idx].slug, &st.mutations);
    let mut counts: HashMap<u32, u32> = HashMap::new();
    let mut keyed: Vec<(Card, f64)> = cards
        .into_iter()
        .map(|c| {
            let ord = c.order_index();
            let dup = counts.entry(ord).or_insert(0);
            let cur_dup = *dup;
            *dup += 1;
            let at = prng(st.seed, &[1, st.round as u32, ord, cur_dup]);
            (c, at)
        })
        .collect();
    keyed.sort_by(|a, b| a.1.total_cmp(&b.1));
    keyed.into_iter().map(|(c, _)| c).collect()
}

pub fn draw_to_hand(gd: &GameData, st: &mut TableState) {
    let lim = compute_limits(gd, st.deck_idx, &st.informants, &st.inf_eff);
    let max_hand = lim.hand.min(13);
    let need = max_hand.saturating_sub(st.hand.len()).min(st.pile.len());
    if need > 0 {
        st.hand.extend_from_slice(&st.pile[..need]);
        st.pile.drain(..need);
    }
}

pub fn start_round(gd: &GameData, st: &mut TableState) {
    let summoner_idx = gd.inf_by_slug["chaos-summoner"];
    if st.informants.contains(&summoner_idx) {
        let idx = (prng(st.seed, &[5, st.round as u32]) * 52.0).floor() as u8;
        let card = Card::new(idx >> 2, idx & 3, Insignia::Chaos, Effect::None);
        apply_card_mutation(gd, st, card, None, None, None, SealKind::Copy);
    }
    st.pile = shuffle_deck(gd, st);
    st.phase = Phase::Play;
    st.won_rewards.clear();
    st.marks = 0;
    draw_to_hand(gd, st);
}

pub fn create_run(gd: &GameData, seed: u64, deck_index: Option<usize>, old: bool) -> TableState {
    let deck_idx = deck_index.unwrap_or_else(|| (prng(seed, &[0]) * (gd.decks.len() as f64)).floor() as usize);
    let lim = compute_limits(gd, deck_idx, &[], &[]);
    let start_info = 5 + if gd.decks[deck_idx].slug == "lone-thorn" { 10 } else { 0 };
    let mut st = TableState {
        seed,
        deck_idx,
        informants: Vec::new(),
        seals: Vec::new(),
        round: 1,
        info: start_info,
        plays: lim.plays,
        discards: lim.discards,
        round_score: 0,
        hand: Vec::new(),
        played_discarded: Vec::new(),
        hand_levels: [1; 9],
        offers: Default::default(),
        rerolls: 0,
        grown: Vec::new(),
        inf_eff: Vec::new(),
        mutations: Vec::new(),
        last_hand_type: None,
        last_played: None,
        pile: Vec::new(),
        phase: Phase::Play,
        total: 0,
        hands_played: 0,
        best: None,
        won_rewards: Vec::new(),
        marks: 0,
        pairs: 0,
        done: false,
        old,
    };
    start_round(gd, &mut st);
    st
}

pub fn create_endless_continuation(gd: &GameData, completed: &TableState, new_seed: u64) -> TableState {
    let mut st = completed.clone();
    st.done = false;
    st.seed = new_seed;
    st.phase = Phase::Shop;
    st.offers = generate_shop_offers(gd, &st);
    st
}

pub fn can_buy_reason(gd: &GameData, st: &TableState, offer: &ParsedOffer) -> &'static str {
    if offer.price > st.info {
        return "dear";
    }
    match offer.kind {
        's' => {
            if st.seals.contains(&offer.idx) { "own" } else if st.seals.len() >= 2 { "full" } else { "" }
        }
        'l' => "",
        'i' => {
            if st.informants.contains(&offer.idx) {
                return "own";
            }
            let mut next_inf = st.informants.clone();
            next_inf.push(offer.idx);
            let mut next_eff = st.inf_eff.clone();
            if offer.eff != Effect::None {
                next_eff.retain(|(k, _)| *k != offer.idx);
                next_eff.push((offer.idx, offer.eff));
            }
            let max_places = compute_limits(gd, st.deck_idx, &next_inf, &next_eff).places;
            if next_inf.len() > max_places { "full" } else { "" }
        }
        _ => "gone",
    }
}

fn play_hand_step(gd: &GameData, st: &mut TableState, indices: &[usize]) {
    let played: Vec<Card> = indices.iter().map(|&i| st.hand[i]).collect();
    let held: Vec<Card> = st
        .hand
        .iter()
        .enumerate()
        .filter(|(i, _)| !indices.contains(i))
        .map(|(_, &c)| c)
        .collect();
    let scored = score_hand(gd, st, &played, &held);
    let round = st.round;
    let plays_left = st.plays;

    apply_play_to_run(gd, st, scored.hand_type, &scored.cards, scored.on.len(), scored.score);
    st.total = st.total.saturating_add(scored.score).min(MAX_TOTAL_SCORE);
    st.hands_played += 1;
    let update_best = match &st.best {
        None => true,
        Some(b) => scored.score > b.score,
    };
    if update_best {
        st.best = Some(BestHandRecord {
            hand_type: hand_slug(scored.hand_type).to_string(),
            score: scored.score,
        });
    }

    let dev_idx = gd.inf_by_slug["devouring-crown"];
    if st.old || !st.informants.contains(&dev_idx) {
        for &c in &scored.on {
            if c.ins == Insignia::Sacrifice && prng(st.seed, &[3, round as u32, plays_left as u32, c.order_index()]) < 0.25 {
                apply_card_mutation(gd, st, c, None, None, None, SealKind::Destroy);
            }
        }
    }

    let ouro_idx = gd.inf_by_slug["ouroboros-crown"];
    if st.informants.contains(&ouro_idx) {
        let new_marks = st.marks + (scored.cards.iter().filter(|c| c.ins != Insignia::None).count() as u32);
        let extra = (new_marks / 2) - (st.marks / 2);
        st.marks = new_marks;
        st.discards += extra as i32;
    }

    if scored.hand_type == 6 {
        st.pairs += 1;
        let fav_idx = gd.inf_by_slug["favoured-crown"];
        if st.informants.contains(&fav_idx) && st.pairs % 4 == 0 {
            st.hand_levels[6] = (st.hand_levels[6] + 1).min(30);
        }
    }

    let goal = round_goal(gd, round);
    if st.round_score > 0 && st.round_score >= goal {
        st.won_rewards = settle_round_to_shop(gd, st);
        st.pile.clear();
        st.phase = Phase::Shop;
        if !st.old && round == 24 {
            st.phase = Phase::Over;
            st.done = true;
        } else {
            st.offers = generate_shop_offers(gd, st);
        }
        return;
    }

    if st.plays == 0 {
        st.phase = Phase::Over;
        return;
    }
    draw_to_hand(gd, st);
    if st.hand.is_empty() {
        st.phase = Phase::Over;
    }
}

pub fn step_run(gd: &GameData, st: &TableState, action: i32) -> Option<TableState> {
    if st.phase == Phase::Over || action < 0 {
        return None;
    }
    let group = action / ACTION_STRIDE;
    let payload = action % ACTION_STRIDE;

    if group == 2 && payload == 6 {
        let mut next = st.clone();
        next.phase = Phase::Over;
        return Some(next);
    }

    if group == 0 || group == 1 {
        if st.phase != Phase::Play {
            return None;
        }
        let indices = decode_index_mask(payload, st.hand.len())?;
        if indices.is_empty() || indices.len() > 5 {
            return None;
        }
        if group == 0 {
            let mut next = st.clone();
            play_hand_step(gd, &mut next, &indices);
            return Some(next);
        }
        if st.discards <= 0 {
            return None;
        }
        let mut next = st.clone();
        let cards: Vec<Card> = indices.iter().map(|&i| next.hand[i]).collect();
        apply_discard_to_run(gd, &mut next, &cards);
        draw_to_hand(gd, &mut next);
        return Some(next);
    }

    if group == 3 || group == 4 {
        let seal_slot = (group - 3) as usize;
        let seal_idx = *st.seals.get(seal_slot)?;
        let seal = seal_def(&gd.seals[seal_idx].slug);
        if seal.kind == SealKind::Info {
            if payload != 0 {
                return None;
            }
            let mut next = st.clone();
            consume_seal(gd, &mut next, seal_idx);
            return Some(next);
        }
        if st.phase != Phase::Play {
            return None;
        }
        let indices = decode_index_mask(payload, st.hand.len())?;
        if indices.is_empty() || indices.len() > seal.n || (seal.kind == SealKind::Copy && st.hand.len() >= 13) {
            return None;
        }
        let mut next = st.clone();
        let targets: Vec<Card> = indices.iter().map(|&i| next.hand[i]).collect();
        consume_seal(gd, &mut next, seal_idx);
        for target in targets {
            apply_card_mutation(gd, &mut next, target, seal.suit, seal.ins, seal.eff, seal.kind);
        }
        if next.hand.is_empty() {
            draw_to_hand(gd, &mut next);
        }
        return Some(next);
    }

    if group != 2 || st.phase != Phase::Shop {
        return None;
    }

    if payload == 5 {
        let mut next = st.clone();
        next.offers = Default::default();
        start_round(gd, &mut next);
        return Some(next);
    }

    if payload == 4 {
        if st.info < refresh_cost(st.rerolls) {
            return None;
        }
        let mut next = st.clone();
        reroll_shop(gd, &mut next);
        next.offers = generate_shop_offers(gd, &next);
        return Some(next);
    }

    if payload < 4 {
        let slot = payload as usize;
        let offer = parse_offer(gd, &st.offers[slot])?;
        if !can_buy_reason(gd, st, &offer).is_empty() {
            return None;
        }
        let mut next = st.clone();
        buy_shop_offer(gd, &mut next, slot, &offer);
        return Some(next);
    }

    if payload >= 16 {
        let sell_slot = (payload - 16) as usize;
        let inf_idx = *st.informants.get(sell_slot)?;
        let mut next = st.clone();
        let old_lim = compute_limits(gd, next.deck_idx, &next.informants, &next.inf_eff);
        let eff = next.inf_eff.iter().find(|&&(k, _)| k == inf_idx).map(|&(_, e)| e).unwrap_or(Effect::None);
        let price = informant_sell_price(gd, inf_idx, eff);
        next.informants.retain(|&x| x != inf_idx);
        next.info = MAX_INFO.min(next.info + price);
        let new_lim = compute_limits(gd, next.deck_idx, &next.informants, &next.inf_eff);
        sync_limits_change(&mut next, &old_lim, &new_lim);
        return Some(next);
    }

    None
}