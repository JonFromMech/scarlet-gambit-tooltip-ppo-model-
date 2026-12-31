/// Bit-exact replica of SpGambitDuel's K(seed, ...args).
pub fn prng(seed: u64, args: &[u32]) -> f64 {
    let mut h = (seed as u32) ^ 0x9e3779b9;
    for &x in args {
        h = (h ^ x.wrapping_add(0x7f4a7c15)).wrapping_mul(0x85ebca6b);
        h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
        h ^= h >> 16;
    }
    let hi = (seed >> 32) as u32;
    if hi != 0 {
        h = (h ^ hi.wrapping_mul(0x9e3779b1)).wrapping_mul(0x85ebca6b);
        h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
        h ^= h >> 16;
    }
    (h as f64) / 4294967296.0
}