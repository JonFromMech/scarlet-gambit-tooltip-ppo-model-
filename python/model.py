import torch
import torch.nn as nn
from torch.distributions import Categorical


class SetAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.ln1(x + attn_out)
        x = self.ln2(x + self.ff(x))
        return x


class ScarletSetActorCritic(nn.Module):
    def __init__(self, layout: dict, d_card: int = 128, d_slot: int = 96, d_trunk: int = 256):
        super().__init__()
        self.layout = layout
        self.d_card = d_card
        self.d_slot = d_slot

        # Hand cards (13 x 32)
        self.card_in = nn.Sequential(nn.Linear(layout["card_dim"], d_card), nn.LayerNorm(d_card), nn.GELU())
        self.card_pos = nn.Parameter(torch.randn(1, layout["hand_slots"] + 1, d_card) * 0.02)
        self.card_cls = nn.Parameter(torch.randn(1, 1, d_card) * 0.02)
        self.card_blk1 = SetAttentionBlock(d_card, 4, d_card * 2)
        self.card_blk2 = SetAttentionBlock(d_card, 4, d_card * 2)

        # Owned informants (10 x inf_stride)
        self.inf_in = nn.Sequential(nn.Linear(layout["inf_stride"], d_slot), nn.LayerNorm(d_slot), nn.GELU())
        self.inf_cls = nn.Parameter(torch.randn(1, 1, d_slot) * 0.02)
        self.inf_blk = SetAttentionBlock(d_slot, 4, d_slot * 2)

        # Owned seals (2 x seal_stride) & Shop offers (4 x shop_stride)
        self.seal_in = nn.Sequential(nn.Linear(layout["seal_stride"], d_slot), nn.LayerNorm(d_slot), nn.GELU())
        self.shop_in = nn.Sequential(nn.Linear(layout["shop_stride"], d_slot), nn.LayerNorm(d_slot), nn.GELU())

        deck_dim = layout["preview_offset"] - layout["deck_offset"]      # 31
        prev_dim = layout["inf_offset"] - layout["preview_offset"]       # 14
        glob_dim = layout["obs_dim"] - layout["global_offset"]           # 30
        context_in = d_card + d_slot + d_slot + d_slot + deck_dim + prev_dim + glob_dim

        self.trunk = nn.Sequential(
            nn.Linear(context_in, d_trunk),
            nn.LayerNorm(d_trunk),
            nn.GELU(),
            nn.Linear(d_trunk, d_trunk),
            nn.LayerNorm(d_trunk),
            nn.GELU(),
        )

        # Action heads (assembled to exact 33-dim vector)
        self.card_head = nn.Sequential(
            nn.Linear(d_card + d_trunk, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.seal_head = nn.Sequential(nn.Linear(d_slot + d_trunk, 64), nn.GELU(), nn.Linear(64, 1))
        self.buy_head = nn.Sequential(nn.Linear(d_slot + d_trunk, 64), nn.GELU(), nn.Linear(64, 1))
        self.sell_head = nn.Sequential(nn.Linear(d_slot + d_trunk, 64), nn.GELU(), nn.Linear(64, 1))
        # [Play(13), Discard(14), Reroll(21), Next(22)]
        self.cmd_head = nn.Linear(d_trunk, 4)

        self.value_head = nn.Sequential(
            nn.Linear(d_trunk, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs: torch.Tensor):
        B = obs.shape[0]
        L = self.layout

        hand = obs[:, L["hand_offset"] : L["deck_offset"]].view(B, L["hand_slots"], L["card_dim"])
        deck = obs[:, L["deck_offset"] : L["preview_offset"]]
        prev = obs[:, L["preview_offset"] : L["inf_offset"]]
        inf = obs[:, L["inf_offset"] : L["seal_offset"]].view(B, L["inf_slots"], L["inf_stride"])
        seal = obs[:, L["seal_offset"] : L["shop_offset"]].view(B, L["seal_slots"], L["seal_stride"])
        shop = obs[:, L["shop_offset"] : L["global_offset"]].view(B, L["shop_slots"], L["shop_stride"])
        glob = obs[:, L["global_offset"] :]

        # Card Set-Attention with [CLS]
        card_present = hand[:, :, 0] > 0.5
        c_tok = self.card_in(hand)
        c_seq = torch.cat([self.card_cls.expand(B, 1, -1), c_tok], dim=1) + self.card_pos
        c_pad = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=obs.device), ~card_present], dim=1)
        c_seq = self.card_blk1(c_seq, c_pad)
        c_seq = self.card_blk2(c_seq, c_pad)
        c_cls, c_cards = c_seq[:, 0], c_seq[:, 1:]

        # Informant Set-Attention with [CLS]
        inf_present = inf[:, :, 0] > 0.5
        i_tok = self.inf_in(inf)
        i_seq = torch.cat([self.inf_cls.expand(B, 1, -1), i_tok], dim=1)
        i_pad = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=obs.device), ~inf_present], dim=1)
        i_seq = self.inf_blk(i_seq, i_pad)
        i_cls, i_slots = i_seq[:, 0], i_seq[:, 1:]

        # Seals & Shop embeddings
        s_slots = self.seal_in(seal)
        o_slots = self.shop_in(shop)
        s_pool = s_slots.mean(dim=1)
        o_pool = o_slots.mean(dim=1)

        trunk = self.trunk(torch.cat([c_cls, i_cls, s_pool, o_pool, deck, prev, glob], dim=-1))

        # Assemble 33 action logits
        t_cards = trunk.unsqueeze(1).expand(-1, L["hand_slots"], -1)
        card_logits = self.card_head(torch.cat([c_cards, t_cards], dim=-1)).squeeze(-1)

        t_seals = trunk.unsqueeze(1).expand(-1, L["seal_slots"], -1)
        seal_logits = self.seal_head(torch.cat([s_slots, t_seals], dim=-1)).squeeze(-1)

        t_shop = trunk.unsqueeze(1).expand(-1, L["shop_slots"], -1)
        buy_logits = self.buy_head(torch.cat([o_slots, t_shop], dim=-1)).squeeze(-1)

        t_inf = trunk.unsqueeze(1).expand(-1, L["inf_slots"], -1)
        sell_logits = self.sell_head(torch.cat([i_slots, t_inf], dim=-1)).squeeze(-1)

        cmd = self.cmd_head(trunk)  # [Play, Discard, Reroll, Next]
        logits = torch.cat(
            [
                card_logits,       # 0..12
                cmd[:, 0:2],       # 13: Play, 14: Discard
                seal_logits,       # 15..16
                buy_logits,        # 17..20
                cmd[:, 2:4],       # 21: Reroll, 22: Next
                sell_logits,       # 23..32
            ],
            dim=-1,
        )
        value = self.value_head(trunk).squeeze(-1)
        return logits.float(), value.float()

    def get_action_and_value(self, obs: torch.Tensor, mask: torch.Tensor, action: torch.Tensor = None):
        logits, value = self.forward(obs)
        masked_logits = torch.where(mask, logits, torch.full_like(logits, -1e9))
        dist = Categorical(logits=masked_logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def act_deterministic(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward(obs)
        masked_logits = torch.where(mask, logits, torch.full_like(logits, -1e9))
        return masked_logits.argmax(dim=-1)

def transfer_v1_to_v2(v1_state_dict: dict, v2_model: ScarletSetActorCritic) -> None:
    """Exact weight surgery from v1 (10 inf slots, 30 globals) to v2 (11 inf slots, 36 globals)."""
    v2_sd = v2_model.state_dict()
    for k, v1_w in v1_state_dict.items():
        if k not in v2_sd:
            continue
        v2_w = v2_sd[k]
        if v1_w.shape == v2_w.shape:
            v2_w.copy_(v1_w)
        elif k == "trunk.0.weight" and v1_w.shape[0] == v2_w.shape[0] and v2_w.shape[1] == v1_w.shape[1] + 6:
            v2_w.zero_()
            v2_w[:, : v1_w.shape[1]].copy_(v1_w)
        else:
            raise ValueError(f"Unexpected shape mismatch for {k}: {v1_w.shape} vs {v2_w.shape}")
    v2_model.load_state_dict(v2_sd)
