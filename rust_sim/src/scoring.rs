use crate::data::GameData;
use crate::types::{Card, Effect, Insignia, Rules, TableState, HAND_SLUGS, MAX_FERVOUR_SLOTS};
use std::collections::HashMap;

pub fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

pub fn matches_suit(card: Card, suit: u8, rules: Rules) -> bool {
    if let Some(s) = card.suit_opt() {
        if card.ins == Insignia::Morph || s == suit {
            return true;
        }
        if rules.merge {
            return (suit <= 1 && s <= 1) || (suit >= 2 && s >= 2);
        }
    }
    false
}

pub fn is_face_card(card: Card, rules: Rules) -> bool {
    let n = card.n();
    rules.faces || (11..=13).contains(&n)
}

pub fn is_odd_card(card: Card) -> bool {
    let n = card.n();
    n == 14 || (n > 0 && n < 10 && n % 2 == 1)
}

pub fn is_even_card(card: Card) -> bool {
    let n = card.n();
    n > 0 && n <= 10 && n % 2 == 0
}

pub fn is_unenhanced(card: Card) -> bool {
    card.ins == Insignia::None && card.eff == Effect::None
}

pub fn build_deck_cards(deck_slug: &str, mutations: &[(bool, Card)]) -> Vec<Card> {
    let suits: [u8; 4] = if deck_slug == "pure-of-heart" {
        [1, 1, 2, 2]
    } else {
        [0, 1, 2, 3]
    };
    let mut cards = Vec::with_capacity(64);
    for s in suits {
        for r in 0u8..13 {
            if deck_slug == "the-crownless" && (1..=3).contains(&r) {
                continue;
            }
            cards.push(Card::new(r, s, Insignia::None, Effect::None));
        }
    }
    for &(is_add, card) in mutations {
        if is_add {
            cards.push(card);
        } else if let Some(pos) = cards.iter().position(|&c| c == card) {
            cards.remove(pos);
        }
    }
    cards
}

pub fn remove_cards_once(list: &[Card], remove: &[Card]) -> Vec<Card> {
    let mut out = list.to_vec();
    for &item in remove {
        if let Some(pos) = out.iter().position(|&c| c == item) {
            out.remove(pos);
        }
    }
    out
}

pub fn has_subhand(hand_type: usize, target_slug: &str) -> bool {
    match hand_type {
        0 => matches!(target_slug, "straight-flush" | "flush" | "straight"),
        1 => matches!(target_slug, "four-of-a-kind" | "three-of-a-kind" | "two-pair" | "one-pair"),
        2 => matches!(target_slug, "full-house" | "two-pair" | "one-pair"),
        3 => target_slug == "flush",
        4 => target_slug == "straight",
        5 => matches!(target_slug, "three-of-a-kind" | "one-pair"),
        6 => matches!(target_slug, "two-pair" | "one-pair"),
        7 => target_slug == "one-pair",
        8 => target_slug == "high-card",
        _ => false,
    }
}

pub fn growing_defaults(slug: &str) -> Option<(f64, &'static str, f64, &'static str)> {
    // (step_n, unit, from, at)
    match slug {
        "rhythm-crown" => Some((15.0, "c", 0.0, "hand")),
        "twin-crown" => Some((8.0, "i", 0.0, "hand")),
        "cajoling" => Some((50.0, "c", 50.0, "hand")),
        "solitary-crown" => Some((4.0, "i", 5.0, "hand")),
        "high-stability" => Some((10.0, "i", 0.0, "hand")),
        "devouring-crown" => Some((0.1, "p", 1.0, "hand")),
        "betrayal" => Some((5.0, "c", 0.0, "discard")),
        "refreshing-approach" => Some((20.0, "c", 20.0, "refresh")),
        "wax-collector" => Some((0.1, "p", 1.0, "seal")),
        "austerity" => Some((0.3, "p", 1.0, "won")),
        "double-dealer" => Some((0.1, "p", 1.0, "won")),
        "thief" => Some((20.0, "c", 0.0, "gone")),
        "spy" => Some((0.3, "p", 1.0, "gone")),
        "the-benevolent" => Some((0.2, "p", 1.0, "more")),
        "speculator" => Some((0.2, "p", 1.0, "own")),
        "collector" => Some((0.3, "p", 1.0, "own")),
        _ => None,
    }
}

pub fn is_multiplicative_informant(slug: &str, eff: Effect) -> bool {
    eff == Effect::Delight
        || slug == "refreshing-approach"
        || matches!(growing_defaults(slug), Some((_, "p", _, _)))
        || matches!(slug, "the-lurker" | "family-ties" | "straight-and-narrow" | "final-throes")
}

pub fn sort_informant_order(gd: &GameData, informants: &[usize], inf_eff: &[(usize, Effect)]) -> Vec<usize> {
    let get_eff = |idx: usize| -> Effect {
        inf_eff.iter().find(|&&(k, _)| k == idx).map(|&(_, e)| e).unwrap_or(Effect::None)
    };
    let mut out = Vec::with_capacity(informants.len());
    for &idx in informants {
        if !is_multiplicative_informant(&gd.informants[idx].slug, get_eff(idx)) {
            out.push(idx);
        }
    }
    for &idx in informants {
        if is_multiplicative_informant(&gd.informants[idx].slug, get_eff(idx)) {
            out.push(idx);
        }
    }
    out
}

pub struct RunLimits {
    pub hand: usize,
    pub plays: i32,
    pub discards: i32,
    pub places: usize,
}

pub fn compute_limits(gd: &GameData, deck_idx: usize, informants: &[usize], inf_eff: &[(usize, Effect)]) -> RunLimits {
    let deck_slug = &gd.decks[deck_idx].slug;
    let base_places = gd.decks[deck_idx].informants;
    let mut hand_mod: i32 = if deck_slug == "hearty-banquet" { 2 } else { 0 };
    let mut play_mod: i32 = if deck_slug == "unsated-curiosity" { -1 } else { 0 };
    let mut disc_mod: i32 = 0;

    for &idx in informants {
        match gd.informants[idx].slug.as_str() {
            "the-privileged" => hand_mod += 1,
            "the-deal" => {
                hand_mod -= 1;
                disc_mod += 3;
            }
            "miser" => {
                hand_mod += 2;
                play_mod -= 1;
            }
            "the-fastidious" => disc_mod += 1,
            _ => {}
        }
    }

    let fervour_count = informants
        .iter()
        .filter(|&&idx| inf_eff.iter().any(|&(k, e)| k == idx && e == Effect::Fervour))
        .count();

    RunLimits {
        hand: (8 + hand_mod).max(0) as usize,
        plays: (4 + play_mod).max(1),
        discards: gd.lounge.discards + disc_mod,
        places: base_places + fervour_count.min(MAX_FERVOUR_SLOTS),
    }
}

pub fn build_rules(gd: &GameData, informants: &[usize]) -> Rules {
    let mut rules = Rules::default();
    for &idx in informants {
        match gd.informants[idx].slug.as_str() {
            "radiatio" => rules.all = true,
            "clemency" => rules.four = true,
            "leap-of-faith" => rules.gap = true,
            "alliance" => rules.merge = true,
            "ensemble" => rules.faces = true,
            _ => {}
        }
    }
    rules
}

fn find_straight(ranked: &[(usize, Card)], min_len: usize, max_gap: u8) -> Option<Vec<(usize, Card)>> {
    let mut by_rank: HashMap<u8, (usize, Card)> = HashMap::new();
    for &(orig_idx, c) in ranked {
        let n = c.n();
        by_rank.entry(n).or_insert((orig_idx, c));
        if n == 14 {
            by_rank.entry(1).or_insert((orig_idx, c));
        }
    }
    let mut keys: Vec<u8> = by_rank.keys().copied().collect();
    keys.sort_by(|a, b| b.cmp(a));
    if keys.len() < min_len {
        return None;
    }
    for start in 0..=(keys.len() - min_len) {
        let mut end = start;
        while end + 1 < keys.len() && keys[end] - keys[end + 1] <= max_gap {
            end += 1;
        }
        let mut seq: Vec<(usize, Card)> = Vec::new();
        for &k in &keys[start..=end] {
            let item = by_rank[&k];
            if !seq.iter().any(|&(oi, _)| oi == item.0) {
                seq.push(item);
            }
        }
        if seq.len() >= min_len {
            seq.truncate(5);
            return Some(seq);
        }
    }
    None
}

pub struct HandRecognition {
    pub hand_type: usize,
    pub on_indices: Vec<usize>, // indices into played slice
}

pub fn recognize_hand(played: &[Card], rules: Rules) -> HandRecognition {
    let ranked: Vec<(usize, Card)> = played
        .iter()
        .enumerate()
        .filter(|(_, c)| c.n() > 0)
        .map(|(i, &c)| (i, c))
        .collect();
    let min_run = if rules.four { 4 } else { 5 };
    let max_gap = if rules.gap { 2 } else { 1 };

    let mut groups: Vec<(u8, Vec<(usize, Card)>)> = Vec::new();
    for &(i, c) in &ranked {
        let n = c.n();
        if let Some(g) = groups.iter_mut().find(|(k, _)| *k == n) {
            g.1.push((i, c));
        } else {
            groups.push((n, vec![(i, c)]));
        }
    }
    groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));

    let flush_cards: Option<Vec<(usize, Card)>> = if ranked.len() >= min_run {
        (0u8..4)
            .map(|suit| {
                ranked
                    .iter()
                    .copied()
                    .filter(|&(_, c)| matches_suit(c, suit, rules))
                    .collect::<Vec<_>>()
            })
            .find(|v| v.len() >= min_run)
    } else {
        None
    };

    let straight_cards = if ranked.len() >= min_run {
        find_straight(&ranked, min_run, max_gap)
    } else {
        None
    };

    let g1 = groups.first().map(|g| &g.1);
    let g2 = groups.get(1).map(|g| &g.1);

    let (hand_type, mut on_pairs): (usize, Vec<(usize, Card)>) = if let (Some(fl), Some(st)) = (&flush_cards, &straight_cards) {
        let mut combined = st.clone();
        for &item in fl {
            if !combined.iter().any(|&(oi, _)| oi == item.0) {
                combined.push(item);
            }
        }
        combined.sort_by(|a, b| b.1.n().cmp(&a.1.n()));
        (0, combined)
    } else if g1.is_some_and(|g| g.len() >= 4) {
        (1, g1.unwrap()[..4].to_vec())
    } else if g1.is_some_and(|g| g.len() == 3) && g2.is_some_and(|g| g.len() >= 2) {
        let mut v = g1.unwrap().clone();
        v.extend_from_slice(&g2.unwrap()[..2]);
        (2, v)
    } else if let Some(mut fl) = flush_cards {
        fl.sort_by(|a, b| b.1.n().cmp(&a.1.n()));
        (3, fl)
    } else if let Some(st) = straight_cards {
        (4, st)
    } else if g1.is_some_and(|g| g.len() == 3) {
        (5, g1.unwrap().clone())
    } else if g1.is_some_and(|g| g.len() == 2) && g2.is_some_and(|g| g.len() == 2) {
        let mut v = g1.unwrap().clone();
        v.extend_from_slice(g2.unwrap());
        (6, v)
    } else if g1.is_some_and(|g| g.len() == 2) {
        (7, g1.unwrap().clone())
    } else if let Some(g) = g1 {
        (8, vec![g[0]])
    } else {
        (8, vec![])
    };

    for (i, &c) in played.iter().enumerate() {
        if !on_pairs.iter().any(|&(oi, _)| oi == i) && (rules.all || c.n() == 0) {
            on_pairs.push((i, c));
        }
    }

    HandRecognition {
        hand_type,
        on_indices: on_pairs.into_iter().map(|(i, _)| i).collect(),
    }
}

pub struct ScoredHand {
    pub hand_type: usize,
    pub cards: Vec<Card>, // ordered scored first, then unscored
    pub on: Vec<Card>,    // ordered scored cards (unstripped)
    pub lv: u8,
    pub chips: f64,
    pub integrity: f64,
    pub score: u64,
}

fn card_trigger_specs(slug: &str) -> &'static [(f64, char, u8)] {
    // (val, unit, predicate_id)
    match slug {
        "frost-crown" => &[(3.0, 'i', 0)],
        "bloodrose-crown" => &[(3.0, 'i', 1)],
        "crescent-crown" => &[(3.0, 'i', 2)],
        "windswept-crown" => &[(3.0, 'i', 3)],
        "elite-privilege" => &[(30.0, 'c', 4)],
        "grand-debut" => &[(6.0, 'i', 4)],
        "convergence-crown" => &[(4.0, 'i', 5)],
        "wonder-crown" => &[(31.0, 'c', 6)],
        "heir-crown" => &[(3.0, 'c', 7), (2.0, 'i', 7)],
        "coronation" => &[(2.0, 'x', 8)],
        _ => &[],
    }
}

fn eval_card_pred(pred_id: u8, card: Card, rules: Rules) -> bool {
    match pred_id {
        0 => matches_suit(card, 3, rules),
        1 => matches_suit(card, 0, rules),
        2 => matches_suit(card, 1, rules),
        3 => matches_suit(card, 2, rules),
        4 => is_face_card(card, rules),
        5 => is_even_card(card),
        6 => is_odd_card(card),
        7 => is_unenhanced(card),
        8 => {
            let n = card.n();
            n == 13 || n == 12
        }
        _ => false,
    }
}

pub fn eval_growing_times(slug: &str, hand_type: usize, cards: &[Card], on_len: usize, rules: Rules) -> f64 {
    match slug {
        "rhythm-crown" => if has_subhand(hand_type, "straight") { 1.0 } else { 0.0 },
        "twin-crown" => if has_subhand(hand_type, "one-pair") { 1.0 } else { 0.0 },
        "cajoling" => {
            let has_st = has_subhand(hand_type, "straight");
            let has_3suit = (0u8..4).any(|s| cards.iter().filter(|&&c| matches_suit(c, s, rules)).count() >= 3);
            if has_st && has_3suit { 1.0 } else { 0.0 }
        }
        "solitary-crown" => (cards.len() - on_len) as f64,
        "high-stability" => if cards.len() - on_len == 2 { 1.0 } else { 0.0 },
        "devouring-crown" => cards.iter().filter(|c| c.ins != Insignia::None).count() as f64,
        _ => 0.0,
    }
}

pub fn score_hand(gd: &GameData, st: &TableState, played: &[Card], held: &[Card]) -> ScoredHand {
    let rules = build_rules(gd, &st.informants);
    let rec = recognize_hand(played, rules);
    let lv = st.hand_levels[rec.hand_type];
    let hand_def = &gd.hands[rec.hand_type];
    let mut total_chips = hand_def.chips + hand_def.up.chips * ((lv - 1) as f64);
    let mut total_integrity = hand_def.integrity + hand_def.up.integrity * ((lv - 1) as f64);

    let order = sort_informant_order(gd, &st.informants, &st.inf_eff);
    let devour_idx = gd.inf_by_slug["devouring-crown"];
    let has_devour = order.contains(&devour_idx);
    let old_devour = has_devour && st.old;
    let strip_devour = has_devour && !st.old;
    let maybe_strip = |c: Card| if strip_devour && c.ins != Insignia::None { c.strip_insignia() } else { c };

    let base_deck = build_deck_cards(&gd.decks[st.deck_idx].slug, &st.mutations);
    let effective_deck: Vec<Card> = if strip_devour {
        let mut d = remove_cards_once(&base_deck, played);
        for &c in played {
            d.push(maybe_strip(c));
        }
        d
    } else {
        Vec::new()
    };
    let full_deck_len = build_deck_cards(&gd.decks[st.deck_idx].slug, &[]).len();

    let card_triggers: Vec<(f64, char, u8)> = order
        .iter()
        .flat_map(|&idx| card_trigger_specs(&gd.informants[idx].slug).iter().copied())
        .collect();

    let retrigger_preds: Vec<u8> = order
        .iter()
        .filter_map(|&idx| match gd.informants[idx].slug.as_str() {
            "odd-supremacy" => Some(0u8),
            "even-supremacy" => Some(1u8),
            "encore" => Some(2u8),
            _ => None,
        })
        .collect();

    let count_mults = |c: Card| -> usize {
        let m_x = usize::from(!old_devour && c.ins == Insignia::Sacrifice);
        let m_d = usize::from(c.eff == Effect::Delight);
        let m_t = card_triggers.iter().filter(|&&(_, unit, pid)| unit == 'x' && eval_card_pred(pid, c, rules)).count();
        m_x + m_d + m_t
    };

    let mut ordered_on_idx: Vec<(usize, usize, usize)> = rec
        .on_indices
        .iter()
        .enumerate()
        .map(|(pos, &p_idx)| (p_idx, pos, count_mults(maybe_strip(played[p_idx]))))
        .collect();
    ordered_on_idx.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.1.cmp(&b.1)));

    let on_cards: Vec<Card> = ordered_on_idx.iter().map(|&(p_idx, _, _)| played[p_idx]).collect();
    let mut reordered_played = on_cards.clone();
    for (p_idx, &c) in played.iter().enumerate() {
        if !ordered_on_idx.iter().any(|&(oi, _, _)| oi == p_idx) {
            reordered_played.push(c);
        }
    }

    for &raw_card in &on_cards {
        let card = maybe_strip(raw_card);
        let active_ins = if old_devour { Insignia::None } else { card.ins };
        let retriggers = 1 + retrigger_preds
            .iter()
            .filter(|&&pid| match pid {
                0 => is_odd_card(card),
                1 => is_even_card(card),
                2 => is_face_card(card, rules),
                _ => false,
            })
            .count();

        for _ in 0..retriggers {
            total_chips += card.rank_chips()
                + if card.ins == Insignia::Chaos { 50.0 } else { 0.0 }
                + if active_ins == Insignia::Seize { 30.0 } else { 0.0 }
                + if card.eff == Effect::Fear { 50.0 } else { 0.0 };
            total_integrity += if active_ins == Insignia::Bellow { 4.0 } else { 0.0 }
                + if card.eff == Effect::Cunning { 10.0 } else { 0.0 };
            total_integrity *= (if active_ins == Insignia::Sacrifice { 2.0 } else { 1.0 })
                * (if card.eff == Effect::Delight { 1.5 } else { 1.0 });

            for &(val, unit, pid) in &card_triggers {
                if eval_card_pred(pid, card, rules) {
                    match unit {
                        'c' => total_chips += val,
                        'i' => total_integrity += val,
                        _ => total_integrity *= val,
                    }
                }
            }
        }
    }

    for &h in held {
        if h.ins == Insignia::Lurk {
            total_integrity *= 1.5;
        }
    }

    let stripped_played: Vec<Card> = reordered_played.iter().map(|&c| maybe_strip(c)).collect();
    let stripped_on: Vec<Card> = on_cards.iter().map(|&c| maybe_strip(c)).collect();

    for &inf_idx in &order {
        let slug = gd.informants[inf_idx].slug.as_str();
        let eff = st.inf_eff.iter().find(|&&(k, _)| k == inf_idx).map(|&(_, e)| e).unwrap_or(Effect::None);
        let mut c_add = if eff == Effect::Fear { 50.0 } else { 0.0 };
        let mut i_add = if eff == Effect::Cunning { 10.0 } else { 0.0 };
        let mut x_mul = 1.0;

        let (eval_cards, eval_on, eval_deck): (&[Card], &[Card], &[Card]) = if slug == "devouring-crown" || !strip_devour {
            (&reordered_played, &on_cards, &base_deck)
        } else {
            (&stripped_played, &stripped_on, &effective_deck)
        };

        match slug {
            "pair-crown" => if has_subhand(rec.hand_type, "one-pair") { i_add += 8.0; },
            "trio-crown" => if has_subhand(rec.hand_type, "three-of-a-kind") { i_add += 12.0; },
            "mirror-crown" => if has_subhand(rec.hand_type, "two-pair") { i_add += 10.0; },
            "flow-crown" => if has_subhand(rec.hand_type, "straight") { i_add += 12.0; },
            "family-crown" => if has_subhand(rec.hand_type, "flush") { i_add += 10.0; },
            "gemini-crown" => if has_subhand(rec.hand_type, "one-pair") { c_add += 50.0; },
            "triple-crown" => if has_subhand(rec.hand_type, "three-of-a-kind") { c_add += 80.0; },
            "synergy-crown" => if has_subhand(rec.hand_type, "two-pair") { c_add += 60.0; },
            "consecutive-crown" => if has_subhand(rec.hand_type, "straight") { c_add += 60.0; },
            "lineage-crown" => if has_subhand(rec.hand_type, "flush") { c_add += 60.0; },
            "frugality" => c_add += 25.0 * (st.discards as f64),
            "cornered-crown" => if st.discards >= 2 { i_add += 15.0; },
            "acquaintances" => i_add += 3.0 * (order.len() as f64),
            "sacrificial-crown" => c_add += 20.0 * ((eval_cards.len() - eval_on.len()) as f64),
            "diversity-set" => {
                if eval_on.len() >= 2 {
                    let mut pts = Vec::with_capacity(eval_on.len());
                    let mut unique = true;
                    for &c in eval_on {
                        let p = c.point_val();
                        if pts.contains(&p) {
                            unique = false;
                            break;
                        }
                        pts.push(p);
                    }
                    if unique {
                        c_add += 60.0;
                    }
                }
            }
            "complete-set" => if eval_cards.len() == 5 && eval_on.len() == 5 { i_add += 4.0; },
            "duality-crown" => if eval_on.len() == 2 { i_add += 15.0; },
            "higher-education" => c_add += 15.0 * (lv as f64),
            "chaos-crown" => c_add += 25.0 * (eval_deck.iter().filter(|c| c.ins == Insignia::Chaos).count() as f64),
            "assassin" => {
                if full_deck_len > eval_deck.len() {
                    i_add += 10.0 * ((full_deck_len - eval_deck.len()) as f64);
                }
            }
            "the-lurker" => {
                let ins_cnt = eval_deck.iter().filter(|c| c.ins != Insignia::None).count();
                x_mul *= 1.0 + 0.15 * ((ins_cnt / 2) as f64);
            }
            "family-ties" => if has_subhand(rec.hand_type, "flush") { x_mul *= 2.0; },
            "straight-and-narrow" => if has_subhand(rec.hand_type, "straight") { x_mul *= 3.0; },
            "final-throes" => if st.plays == 1 { x_mul *= 3.0; },
            _ => {}
        }

        if let Some((step_n, unit, from, _at)) = growing_defaults(slug) {
            let base_w = st.grown.iter().find(|&&(k, _)| k == inf_idx).map(|&(_, v)| v).unwrap_or(from);
            let times = eval_growing_times(slug, rec.hand_type, eval_cards, eval_on.len(), rules);
            let val = base_w + step_n * times;
            match unit {
                "c" => c_add += val,
                "i" => i_add += val,
                _ => x_mul *= val,
            }
            if slug == "refreshing-approach" {
                x_mul *= 1.0 + (val - 20.0) / 200.0;
            }
        }

        if eff == Effect::Delight {
            x_mul *= 1.5;
        }

        total_chips += c_add;
        total_integrity = (total_integrity + i_add) * x_mul;
    }

    let final_i = round4(total_integrity);
    let score = round4(total_chips * final_i).floor() as u64;

    ScoredHand {
        hand_type: rec.hand_type,
        cards: reordered_played,
        on: on_cards,
        lv,
        chips: total_chips,
        integrity: final_i,
        score,
    }
}

pub fn find_best_hands_by_type(gd: &GameData, st: &TableState, cards: &[Card]) -> Vec<ScoredHand> {
    let mut best: [Option<ScoredHand>; 9] = Default::default();
    let len = cards.len();

    fn dfs(
        start: usize,
        len: usize,
        buf: &mut Vec<usize>,
        gd: &GameData,
        st: &TableState,
        cards: &[Card],
        best: &mut [Option<ScoredHand>; 9],
    ) {
        for i in start..len {
            buf.push(i);
            let played: Vec<Card> = buf.iter().map(|&idx| cards[idx]).collect();
            let held: Vec<Card> = cards.iter().enumerate().filter(|(idx, _)| !buf.contains(idx)).map(|(_, &c)| c).collect();
            let scored = score_hand(gd, st, &played, &held);
            let ht = scored.hand_type;
            let replace = match &best[ht] {
                None => true,
                Some(prev) => scored.score > prev.score || (scored.score == prev.score && scored.cards.len() < prev.cards.len()),
            };
            if replace {
                best[ht] = Some(scored);
            }
            if buf.len() < 5 {
                dfs(i + 1, len, buf, gd, st, cards, best);
            }
            buf.pop();
        }
    }

    let mut buf = Vec::with_capacity(5);
    dfs(0, len, &mut buf, gd, st, cards, &mut best);

    let mut out: Vec<ScoredHand> = best.into_iter().flatten().collect();
    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.cards.len().cmp(&b.cards.len())));
    out
}

pub fn hand_slug(ht: usize) -> &'static str {
    HAND_SLUGS[ht]
}