use serde::{Deserialize, Serialize};

pub const ACTION_STRIDE: i32 = 8192;
pub const MAX_TOTAL_SCORE: u64 = 0x38d7ea4c67fff;
pub const MAX_ROUND_SCORE: u64 = 1_000_000_000_000_000;
pub const MAX_INFO: i32 = 500;
pub const MAX_PLAYS: i32 = 12;
pub const MAX_DISCARDS: i32 = 20;
pub const MAX_LEVEL: u8 = 30;
pub const MAX_FERVOUR_SLOTS: usize = 5;

pub const RANK_STRS: [&str; 13] = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"];
pub const SUIT_STRS: [&str; 4] = ["r", "m", "f", "n"];
pub const HAND_SLUGS: [&str; 9] = [
    "straight-flush",
    "four-of-a-kind",
    "full-house",
    "flush",
    "straight",
    "three-of-a-kind",
    "two-pair",
    "one-pair",
    "high-card",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Insignia {
    None = 0,
    Seize = 1,   // s
    Bellow = 2,  // b
    Sacrifice = 3, // x
    Chaos = 4,   // c
    Morph = 5,   // w
    Lurk = 6,    // l
    Bind = 7,    // h
    Chance = 8,  // o
}

impl Insignia {
    pub fn from_char(c: char) -> Option<Self> {
        match c {
            's' => Some(Self::Seize),
            'b' => Some(Self::Bellow),
            'x' => Some(Self::Sacrifice),
            'c' => Some(Self::Chaos),
            'w' => Some(Self::Morph),
            'l' => Some(Self::Lurk),
            'h' => Some(Self::Bind),
            'o' => Some(Self::Chance),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Seize => "s",
            Self::Bellow => "b",
            Self::Sacrifice => "x",
            Self::Chaos => "c",
            Self::Morph => "w",
            Self::Lurk => "l",
            Self::Bind => "h",
            Self::Chance => "o",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    None = 0,
    Fear = 1,    // f
    Cunning = 2, // u
    Delight = 3, // d
    Fervour = 4, // v (informants only)
}

impl Effect {
    pub fn from_char(c: char) -> Option<Self> {
        match c {
            'f' => Some(Self::Fear),
            'u' => Some(Self::Cunning),
            'd' => Some(Self::Delight),
            'v' => Some(Self::Fervour),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Fear => "f",
            Self::Cunning => "u",
            Self::Delight => "d",
            Self::Fervour => "v",
        }
    }
    pub fn extra_price(self) -> i32 {
        match self {
            Self::None => 0,
            Self::Fear => 2,
            Self::Cunning => 3,
            Self::Delight => 5,
            Self::Fervour => 5,
        }
    }
}

/// Compact representation preserving exact JS string IDs (including Chaos underlying rank+suit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Card {
    pub raw_rank: u8, // 0..12 index into RANK_STRS
    pub raw_suit: u8, // 0..3 index into SUIT_STRS
    pub ins: Insignia,
    pub eff: Effect,
}

impl Card {
    pub fn new(raw_rank: u8, raw_suit: u8, ins: Insignia, eff: Effect) -> Self {
        Self { raw_rank, raw_suit, ins, eff }
    }

    pub fn is_chaos(self) -> bool {
        self.ins == Insignia::Chaos
    }

    pub fn n(self) -> u8 {
        if self.is_chaos() { 0 } else { 14 - self.raw_rank }
    }

    pub fn rank_chips(self) -> f64 {
        if self.is_chaos() {
            0.0
        } else {
            let v = 14 - self.raw_rank;
            if v == 14 { 11.0 } else if v >= 10 { 10.0 } else { v as f64 }
        }
    }

    pub fn point_val(self) -> u8 {
        let v = self.n();
        if v == 14 { 11 } else { v.min(10) }
    }

    pub fn suit_opt(self) -> Option<u8> {
        if self.is_chaos() { None } else { Some(self.raw_suit) }
    }

    pub fn order_index(self) -> u32 {
        (self.raw_rank as u32) * 4 + (self.raw_suit as u32)
    }

    pub fn strip_insignia(self) -> Self {
        Self { ins: Insignia::None, ..self }
    }

    pub fn to_id(self) -> String {
        format!(
            "{}{}{}{}",
            RANK_STRS[self.raw_rank as usize],
            SUIT_STRS[self.raw_suit as usize],
            self.ins.as_str(),
            self.eff.as_str()
        )
    }

    pub fn from_id(s: &str) -> Option<Self> {
        let (raw_rank, rest) = if let Some(r) = s.strip_prefix("10") {
            (4u8, r)
        } else {
            let first = s.chars().next()?;
            let idx = match first {
                'A' => 0, 'K' => 1, 'Q' => 2, 'J' => 3,
                '9' => 5, '8' => 6, '7' => 7, '6' => 8, '5' => 9, '4' => 10, '3' => 11, '2' => 12,
                _ => return None,
            };
            (idx, &s[first.len_utf8()..])
        };
        let mut chars = rest.chars();
        let suit_c = chars.next()?;
        let raw_suit = match suit_c {
            'r' => 0, 'm' => 1, 'f' => 2, 'n' => 3,
            _ => return None,
        };
        let mut ins = Insignia::None;
        let mut eff = Effect::None;
        if let Some(c1) = chars.next() {
            if let Some(i) = Insignia::from_char(c1) {
                ins = i;
                if let Some(c2) = chars.next() {
                    eff = Effect::from_char(c2)?;
                    if eff == Effect::Fervour || chars.next().is_some() {
                        return None;
                    }
                }
            } else if let Some(e) = Effect::from_char(c1) {
                if e == Effect::Fervour || chars.next().is_some() {
                    return None;
                }
                eff = e;
            } else {
                return None;
            }
        }
        Some(Self { raw_rank, raw_suit, ins, eff })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Play = 0,
    Shop = 1,
    Over = 2,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Play => "play",
            Self::Shop => "shop",
            Self::Over => "over",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Rules {
    pub all: bool,
    pub four: bool,
    pub gap: bool,
    pub merge: bool,
    pub faces: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BestHandRecord {
    #[serde(rename = "type")]
    pub hand_type: String,
    pub score: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RewardEntry {
    pub slug: String,
    pub n: i32,
}

#[derive(Clone, Debug)]
pub struct TableState {
    pub seed: u64,
    pub deck_idx: usize,
    pub informants: Vec<usize>, // indices into GameData.informants
    pub seals: Vec<usize>,      // indices into GameData.seals
    pub round: usize,           // 1-based (1..80)
    pub info: i32,
    pub plays: i32,
    pub discards: i32,
    pub round_score: u64,
    pub hand: Vec<Card>,
    pub played_discarded: Vec<Card>, // run.x
    pub hand_levels: [u8; 9],
    pub offers: [String; 4],
    pub rerolls: i32,                // run.n
    pub grown: Vec<(usize, f64)>,    // run.w keyed by informant idx
    pub inf_eff: Vec<(usize, Effect)>, // run.e keyed by informant idx
    pub mutations: Vec<(bool, Card)>,  // run.z: true='+', false='-'
    pub last_hand_type: Option<usize>, // run.k
    pub last_played: Option<Vec<Card>>, // run.j
    pub pile: Vec<Card>,
    pub phase: Phase,
    pub total: u64,
    pub hands_played: u32,
    pub best: Option<BestHandRecord>,
    pub won_rewards: Vec<RewardEntry>,
    pub marks: u32,
    pub pairs: u32,
    pub done: bool,
    pub old: bool,
}