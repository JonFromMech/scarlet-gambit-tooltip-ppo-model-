import { loadRawGameData, buildEffectiveGameData } from "../../TooltipRemake/src/engine/data.mjs";
import { prng } from "../../TooltipRemake/src/engine/rng.mjs";
import { createRun, encodeAction, encodeIndexMask, stepRun, canBuyReason } from "../../TooltipRemake/src/engine/run.mjs";
import { getRefreshCost, parseOffer, SEALS } from "../../TooltipRemake/src/engine/shop.mjs";
import { findBestHandsByType } from "../../TooltipRemake/src/engine/scoring.mjs";
import { buildScoringContext } from "../../TooltipRemake/src/engine/informants.mjs";
import { parseCard } from "../../TooltipRemake/src/engine/cards.mjs";

const eff = buildEffectiveGameData(loadRawGameData());
const totalGames = Number(process.argv[2] ?? 300);

function makeRng(seed) {
  let x = seed >>> 0;
  return () => {
    x = (Math.imul(x ^ (x >>> 15), 0x85ebca6b) + 0x9e3779b9) >>> 0;
    return x / 4294967296;
  };
}

for (let g = 0; g < totalGames; g++) {
  const seed = 100000 + g * 104729;
  const deckIdx = g % eff.decks.length;
  const rng = makeRng(seed);
  let st = createRun(eff, seed, deckIdx, "2026-12-29");
  const actions = [];
  const trace = [st];

  for (let step = 0; step < 120 && st.phase !== "over"; step++) {
    let act = null;
    if (st.phase === "play") {
      if (st.b.plan.s.length > 0 && rng() < 0.35 && st.b.run.h.length > 0) {
        const slot = Math.floor(rng() * st.b.plan.s.length);
        const seal = SEALS[st.b.plan.s[slot]];
        if (seal.is === "info") {
          act = encodeAction(3 + slot, 0);
        } else if (seal.is !== "copy" || st.b.run.h.length < 13) {
          const cnt = Math.min(seal.n, st.b.run.h.length);
          act = encodeAction(3 + slot, encodeIndexMask(Array.from({ length: cnt }, (_, i) => i)));
        }
      }
      if (act === null) {
        if (st.b.run.q > 0 && rng() < 0.28) {
          const cnt = 1 + Math.floor(rng() * Math.min(5, st.b.run.h.length));
          act = encodeAction(1, encodeIndexMask(Array.from({ length: cnt }, (_, i) => i)));
        } else if (rng() < 0.85) {
          const ctx = buildScoringContext(eff, st.b.plan, st.b.run, st.old);
          const best = findBestHandsByType(ctx, st.b.run.h.map(parseCard))[0];
          const idxs = best.cards.map((c) => st.b.run.h.indexOf(c.id));
          act = encodeAction(0, encodeIndexMask(idxs));
        } else {
          const cnt = 1 + Math.floor(rng() * Math.min(5, st.b.run.h.length));
          act = encodeAction(0, encodeIndexMask(Array.from({ length: cnt }, (_, i) => i)));
        }
      }
    } else if (st.phase === "shop") {
      const r = rng();
      if (r < 0.65) {
        for (let s = 0; s < 4; s++) {
          const offer = parseOffer(eff, st.b.run.o[s]);
          if (offer && !canBuyReason(eff, st, offer)) {
            act = encodeAction(2, s);
            break;
          }
        }
      }
      if (act === null && r >= 0.65 && r < 0.78 && st.b.run.m >= getRefreshCost(st.b.run)) {
        act = encodeAction(2, 4);
      }
      if (act === null && r >= 0.78 && r < 0.85 && st.b.plan.i.length > 0) {
        act = encodeAction(2, 16 + Math.floor(rng() * st.b.plan.i.length));
      }
      if (act === null) {
        act = encodeAction(2, 5);
      }
    }
    const next = stepRun(eff, st, act);
    if (!next) throw new Error(`Invalid JS action ${act} in game ${g} step ${step}`);
    actions.push(act);
    st = next;
    trace.push(st);
  }

  process.stdout.write(JSON.stringify({ seed, deckIdx, actions, trace }) + "\n");
}