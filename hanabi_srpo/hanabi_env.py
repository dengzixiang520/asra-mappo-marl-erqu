"""
Fast vectorized 3-color, 3-rank Hanabi environment (2-player and 4-player)
matching Section 6.3 & Appendix D.4 of:
'Training Generalizable Collaborative Agents via Strategic Risk Aversion'
(arXiv:2602.21515v2).

Deck per color (3 colors x 3 ranks = 9 max score): [3, 2, 1] -> 18 cards total.
Hand size: 3 (fits both 2p and 4p cleanly with 18 cards; 4p deals 12, deck=6).
Legal-action masking is returned at every step.
"""

import numpy as np


CARDS_OF_RANK = (3, 2, 1)  # 3x1, 2x2, 1x3 per color -> 6 cards/color, 18 total


def _build_base_deck(num_colors: int, num_ranks: int, cards_of_rank):
    cards = []
    for c in range(num_colors):
        for r in range(num_ranks):
            for _ in range(cards_of_rank[r]):
                cards.append((c, r))
    return np.array(cards, dtype=np.int32)  # (deck_size, 2)


class VecHanabiEnv:
    """Turn-based vectorized Hanabi environment in pure NumPy."""

    def __init__(
        self,
        num_envs: int = 128,
        num_players: int = 2,
        num_colors: int = 3,
        num_ranks: int = 3,
        hand_size: int = 3,
        max_info_tokens: int = 8,
        max_life_tokens: int = 3,
        seed: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.N = int(num_players)
        self.C = int(num_colors)
        self.R = int(num_ranks)
        self.H = int(hand_size)
        self.max_info = int(max_info_tokens)
        self.max_life = int(max_life_tokens)
        self.rng = np.random.default_rng(seed)

        self.base_deck = _build_base_deck(self.C, self.R, CARDS_OF_RANK[: self.R])
        self.deck_size = len(self.base_deck)
        self.n_card_types = self.C * self.R

        # Action layout:
        #   [0, H)                     : discard slot s
        #   [H, 2H)                    : play slot s
        #   [2H, 2H+(N-1)*C)           : hint color c to relative player p (1..N-1)
        #   [2H+(N-1)*C, 2H+(N-1)*(C+R)): hint rank r to relative player p (1..N-1)
        self.n_actions = 2 * self.H + (self.N - 1) * (self.C + self.R)

        # Observation size (canonical active-player view):
        #   other hands OH: (N-1)*H*(C*R)
        #   all players' card hint knowledge (color_hint C + rank_hint R + known_absent_C + known_absent_R): N*H*(C+R)
        #     plus simplified belief mask (possible card types C*R): N*H*(C*R)
        #   fireworks OH: C * (R + 1)
        #   discard counts (normalized): C * R
        #   info tokens OH: max_info + 1
        #   life tokens OH: max_life + 1
        #   deck fraction: 1
        #   last turns left flag: 1
        self.obs_dim = (
            (self.N - 1) * self.H * self.n_card_types
            + self.N * self.H * (self.C + self.R + self.n_card_types)
            + self.C * (self.R + 1)
            + self.n_card_types
            + (self.max_info + 1)
            + (self.max_life + 1)
            + 2
        )

        # State buffers
        self.deck_c = np.zeros((self.num_envs, self.deck_size), dtype=np.int32)
        self.deck_r = np.zeros((self.num_envs, self.deck_size), dtype=np.int32)
        self.deck_ptr = np.zeros(self.num_envs, dtype=np.int32)

        # Hand cards: -1 = empty slot
        self.hand_c = np.full((self.num_envs, self.N, self.H), -1, dtype=np.int32)
        self.hand_r = np.full((self.num_envs, self.N, self.H), -1, dtype=np.int32)

        # Belief possibility mask per card slot: True = card could be (c, r)
        self.possible = np.ones((self.num_envs, self.N, self.H, self.C, self.R), dtype=np.bool_)
        # Explicit positive hints received (for clear signal)
        self.hinted_c = np.zeros((self.num_envs, self.N, self.H, self.C), dtype=np.float32)
        self.hinted_r = np.zeros((self.num_envs, self.N, self.H, self.R), dtype=np.float32)

        self.fireworks = np.zeros((self.num_envs, self.C), dtype=np.int32)
        self.discards = np.zeros((self.num_envs, self.C, self.R), dtype=np.float32)
        self.info_tok = np.full(self.num_envs, self.max_info, dtype=np.int32)
        self.life_tok = np.full(self.num_envs, self.max_life, dtype=np.int32)
        self.cur_player = np.zeros(self.num_envs, dtype=np.int32)
        self.turns_left = np.full(self.num_envs, -1, dtype=np.int32)  # -1 = deck not empty
        self.score = np.zeros(self.num_envs, dtype=np.float32)

        self.reset()

    def _reset_indices(self, idxs):
        for e in idxs:
            perm = self.rng.permutation(self.deck_size)
            self.deck_c[e] = self.base_deck[perm, 0]
            self.deck_r[e] = self.base_deck[perm, 1]
            ptr = 0
            for p in range(self.N):
                for s in range(self.H):
                    self.hand_c[e, p, s] = self.deck_c[e, ptr]
                    self.hand_r[e, p, s] = self.deck_r[e, ptr]
                    ptr += 1
            self.deck_ptr[e] = ptr
            self.possible[e] = True
            self.hinted_c[e] = 0.0
            self.hinted_r[e] = 0.0
            self.fireworks[e] = 0
            self.discards[e] = 0.0
            self.info_tok[e] = self.max_info
            self.life_tok[e] = self.max_life
            self.cur_player[e] = 0
            self.turns_left[e] = -1
            self.score[e] = 0.0

    def reset(self):
        self._reset_indices(range(self.num_envs))
        return self.get_obs(), self.get_legal_mask()

    def get_legal_mask(self) -> np.ndarray:
        mask = np.zeros((self.num_envs, self.n_actions), dtype=np.bool_)
        e_idx = np.arange(self.num_envs)
        cp = self.cur_player

        # Discard / Play legal for occupied slots (discard only if info < max_info)
        for s in range(self.H):
            has_card = self.hand_c[e_idx, cp, s] >= 0
            mask[:, s] = has_card & (self.info_tok < self.max_info)
            mask[:, self.H + s] = has_card

        has_info = self.info_tok > 0
        offset = 2 * self.H
        # Color hints
        for rel in range(1, self.N):
            tgt_p = (cp + rel) % self.N
            tc = self.hand_c[e_idx, tgt_p, :]  # (E, H)
            for c in range(self.C):
                mask[:, offset] = has_info & np.any(tc == c, axis=1)
                offset += 1
        # Rank hints
        for rel in range(1, self.N):
            tgt_p = (cp + rel) % self.N
            tr = self.hand_r[e_idx, tgt_p, :]  # (E, H)
            for r in range(self.R):
                mask[:, offset] = has_info & np.any(tr == r, axis=1)
                offset += 1
        return mask

    def get_obs(self) -> np.ndarray:
        E = self.num_envs
        obs = np.zeros((E, self.obs_dim), dtype=np.float32)
        e_idx = np.arange(E)
        cp = self.cur_player
        pos = 0

        # 1. Other players' hands (relative order 1..N-1)
        for rel in range(1, self.N):
            tp = (cp + rel) % self.N
            for s in range(self.H):
                c = self.hand_c[e_idx, tp, s]
                r = self.hand_r[e_idx, tp, s]
                valid = c >= 0
                if np.any(valid):
                    ve = e_idx[valid]
                    obs[ve, pos + c[valid] * self.R + r[valid]] = 1.0
                pos += self.n_card_types

        # 2. All players' hint knowledge + possibility belief (relative order 0..N-1)
        for rel in range(self.N):
            tp = (cp + rel) % self.N
            hc = self.hinted_c[e_idx, tp]  # (E, H, C)
            hr = self.hinted_r[e_idx, tp]  # (E, H, R)
            ps = self.possible[e_idx, tp].astype(np.float32)  # (E, H, C, R)
            block = np.concatenate([hc, hr, ps.reshape(E, self.H, self.n_card_types)], axis=-1)
            flat_w = self.H * (self.C + self.R + self.n_card_types)
            obs[:, pos : pos + flat_w] = block.reshape(E, flat_w)
            pos += flat_w

        # 3. Fireworks one-hot per color
        for c in range(self.C):
            obs[e_idx, pos + self.fireworks[:, c]] = 1.0
            pos += self.R + 1

        # 4. Discards normalized
        obs[:, pos : pos + self.n_card_types] = (self.discards / 3.0).reshape(E, self.n_card_types)
        pos += self.n_card_types

        # 5. Info tokens OH & life tokens OH
        obs[e_idx, pos + self.info_tok] = 1.0
        pos += self.max_info + 1
        obs[e_idx, pos + self.life_tok] = 1.0
        pos += self.max_life + 1

        # 6. Deck remaining & final-round flag
        obs[:, pos] = (self.deck_size - self.deck_ptr).astype(np.float32) / self.deck_size
        obs[:, pos + 1] = (self.turns_left >= 0).astype(np.float32)
        return obs

    def _draw(self, e: int, p: int, s: int):
        ptr = self.deck_ptr[e]
        if ptr < self.deck_size:
            self.hand_c[e, p, s] = self.deck_c[e, ptr]
            self.hand_r[e, p, s] = self.deck_r[e, ptr]
            self.deck_ptr[e] = ptr + 1
            if self.deck_ptr[e] == self.deck_size and self.turns_left[e] < 0:
                self.turns_left[e] = self.N
        else:
            self.hand_c[e, p, s] = -1
            self.hand_r[e, p, s] = -1
        self.possible[e, p, s] = True
        self.hinted_c[e, p, s] = 0.0
        self.hinted_r[e, p, s] = 0.0

    def step(self, actions: np.ndarray):
        """
        Execute one turn per env for the current active player.
        Returns: (next_obs, next_legal, rewards, dones, finished_scores)
        """
        E = self.num_envs
        rewards = np.zeros(E, dtype=np.float32)
        dones = np.zeros(E, dtype=np.bool_)
        finished_scores = []

        for e in range(E):
            a = int(actions[e])
            p = int(self.cur_player[e])

            if a < self.H:
                # Discard
                s = a
                c, r = self.hand_c[e, p, s], self.hand_r[e, p, s]
                if c >= 0:
                    self.discards[e, c, r] += 1.0
                    self.info_tok[e] = min(self.max_info, self.info_tok[e] + 1)
                    self._draw(e, p, s)
            elif a < 2 * self.H:
                # Play
                s = a - self.H
                c, r = self.hand_c[e, p, s], self.hand_r[e, p, s]
                if c >= 0:
                    if r == self.fireworks[e, c]:
                        self.fireworks[e, c] += 1
                        self.score[e] += 1.0
                        rewards[e] = 1.0
                        if self.fireworks[e, c] == self.R and self.info_tok[e] < self.max_info:
                            self.info_tok[e] += 1
                    else:
                        self.discards[e, c, r] += 1.0
                        self.life_tok[e] -= 1
                        rewards[e] = 0.0
                    self._draw(e, p, s)
            else:
                # Hint
                self.info_tok[e] -= 1
                idx = a - 2 * self.H
                color_block = (self.N - 1) * self.C
                if idx < color_block:
                    rel = idx // self.C + 1
                    col = idx % self.C
                    tp = (p + rel) % self.N
                    for s in range(self.H):
                        if self.hand_c[e, tp, s] == col:
                            self.hinted_c[e, tp, s, col] = 1.0
                            for oc in range(self.C):
                                if oc != col:
                                    self.possible[e, tp, s, oc, :] = False
                        elif self.hand_c[e, tp, s] >= 0:
                            self.possible[e, tp, s, col, :] = False
                else:
                    idx2 = idx - color_block
                    rel = idx2 // self.R + 1
                    rnk = idx2 % self.R
                    tp = (p + rel) % self.N
                    for s in range(self.H):
                        if self.hand_r[e, tp, s] == rnk:
                            self.hinted_r[e, tp, s, rnk] = 1.0
                            for or_ in range(self.R):
                                if or_ != rnk:
                                    self.possible[e, tp, s, :, or_] = False
                        elif self.hand_r[e, tp, s] >= 0:
                            self.possible[e, tp, s, :, rnk] = False

            if self.turns_left[e] > 0:
                self.turns_left[e] -= 1

            # Check terminal conditions
            is_win = int(self.fireworks[e].sum()) == self.C * self.R
            is_bomb = self.life_tok[e] <= 0
            is_out = self.turns_left[e] == 0
            if is_win or is_bomb or is_out:
                dones[e] = True
                if is_bomb:
                    rewards[e] -= float(self.fireworks[e].sum())
                final_sc = 0.0 if is_bomb else float(self.fireworks[e].sum())
                finished_scores.append(final_sc)
            else:
                self.cur_player[e] = (p + 1) % self.N

        done_idxs = np.nonzero(dones)[0]
        if done_idxs.size > 0:
            self._reset_indices(done_idxs)

        return self.get_obs(), self.get_legal_mask(), rewards, dones, finished_scores
