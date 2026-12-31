use serde::Deserialize;
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Debug, Deserialize)]
pub struct RawUp {
    pub chips: f64,
    pub integrity: f64,
}

#[derive(Debug, Deserialize)]
pub struct RawHand {
    pub slug: String,
    pub chips: f64,
    pub integrity: f64,
    pub up: RawUp,
}

#[derive(Debug, Deserialize)]
pub struct RawDeck {
    pub slug: String,
    pub informants: usize,
}

#[derive(Debug, Deserialize)]
pub struct RawInformant {
    pub slug: String,
    pub rarity: usize,
    pub price: i32,
}

#[derive(Debug, Deserialize)]
pub struct RawSeal {
    pub slug: String,
    pub price: i32,
}

#[derive(Debug, Deserialize)]
pub struct RawLounge {
    pub slug: String,
    pub goals: Vec<u64>,
    pub win: i32,
    pub discards: i32,
}

#[derive(Debug, Deserialize)]
struct RawGameData {
    decks: Vec<RawDeck>,
    informants: Vec<RawInformant>,
    seals: Vec<RawSeal>,
    hands: Vec<RawHand>,
    lounges: Vec<RawLounge>,
}

#[derive(Debug)]
pub struct GameData {
    pub decks: Vec<RawDeck>,
    pub informants: Vec<RawInformant>,
    pub seals: Vec<RawSeal>,
    pub hands: Vec<RawHand>,
    pub lounge: RawLounge, // scarlet-depths extended to 80 goals
    pub inf_by_slug: HashMap<String, usize>,
    pub seal_by_slug: HashMap<String, usize>,
    pub hand_by_slug: HashMap<String, usize>,
    pub deck_by_slug: HashMap<String, usize>,
}

static GAME_DATA: OnceLock<GameData> = OnceLock::new();

pub fn game_data() -> &'static GameData {
    GAME_DATA.get_or_init(|| {
        let json_str = include_str!("../data/game_data.json");
        let raw: RawGameData = serde_json::from_str(json_str).expect("valid game_data.json");
        let mut lounge = raw.lounges.into_iter().last().expect("at least one lounge");
        while lounge.goals.len() < 80 {
            let prev = *lounge.goals.last().unwrap() as f64;
            let next = ((prev * 1.5) / 5000.0).ceil() * 5000.0;
            lounge.goals.push(next as u64);
        }
        let inf_by_slug = raw.informants.iter().enumerate().map(|(i, x)| (x.slug.clone(), i)).collect();
        let seal_by_slug = raw.seals.iter().enumerate().map(|(i, x)| (x.slug.clone(), i)).collect();
        let hand_by_slug = raw.hands.iter().enumerate().map(|(i, x)| (x.slug.clone(), i)).collect();
        let deck_by_slug = raw.decks.iter().enumerate().map(|(i, x)| (x.slug.clone(), i)).collect();
        GameData {
            decks: raw.decks,
            informants: raw.informants,
            seals: raw.seals,
            hands: raw.hands,
            lounge,
            inf_by_slug,
            seal_by_slug,
            hand_by_slug,
            deck_by_slug,
        }
    })
}