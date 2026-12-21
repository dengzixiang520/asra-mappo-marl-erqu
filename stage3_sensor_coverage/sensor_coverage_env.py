"""
Main Testbed (v2): Vectorized 12x12 Multi-Mobile-Sensor Dynamic Cooperative Coverage (AoI)
(for Applied Soft Computing / IEEE Sensors Journal ASRA-MAPPO paper).

Key v2 physical modeling fixes (preventing standing-still PoI camping):
1. Dynamic PoI respawn: once a PoI target is captured, it respawns at a random
   FREE cell NOT currently covered by any alive sensor's vision disk R_s.
2. Age-of-Information (AoI) periodic coverage reward: each scanned cell enters a
   cooldown of `aoi_cooldown` steps (default 25); scanning a never-visited or expired
   cell yields `explore_reward` (default 0.13), `target_reward=1.0`, `move_cost=0.14`.
3. Local obs includes local 5x5 AoI staleness map + 2x2 coarse sector staleness
   so decentralized agents can plan intelligent patrols instead of blind wandering.

Features retained:
- 12x12 2D grid with 6 static obstacles and M=8 dynamic PoI targets.
- Supports num_agents in {4, 6, 8} cleanly via a single constructor arg.
- Limited Euclidean sensing disk R_s=2 and communication radius R_c=4.
- Unified 5 discrete actions: 0=up, 1=down, 2=left, 3=right, 4=stay.
- Built-in test-time stress switches: dropout_k, obs_noise_std.
- Reports both fresh AoI `coverage_rate` and cumulative `unique_coverage_rate`.
"""

import numpy as np


GRID_SIZE = 12
ACTION_DELTAS = np.array(
    [
        [-1, 0],  # 0: up
        [1, 0],   # 1: down
        [0, -1],  # 2: left
        [0, 1],   # 3: right
        [0, 0],   # 4: stay
    ],
    dtype=np.int32,
)

STATIC_OBSTACLES = (
    (3, 3), (3, 8),
    (8, 3), (8, 8),
    (5, 5), (6, 6),
)

DEFAULT_TARGETS = (
    (1, 1), (1, 6), (1, 10),
    (6, 1), (6, 10),
    (10, 1), (10, 5), (10, 10),
)

SPAWN_SLOTS_8 = (
    (2, 5), (2, 6),
    (5, 2), (6, 2),
    (5, 9), (6, 9),
    (9, 5), (9, 6),
)


class VecSensorCoverageEnv:
    """Fast vectorized multi-mobile-sensor dynamic AoI coverage environment."""

    def __init__(
        self,
        num_envs: int = 64,
        num_agents: int = 4,
        max_steps: int = 100,
        sensing_radius: int = 2,
        comm_radius: float = 4.0,
        move_cost: float = 0.14,
        collision_cost: float = 1.0,
        target_reward: float = 1.0,
        explore_reward: float = 0.13,
        aoi_cooldown: int = 25,
        respawn_prob: float = 0.20,
        dropout_k: int = 0,
        dropout_step_frac: float = 0.3,
        obs_noise_std: float = 0.0,
        seed: int = 0,
    ):
        assert num_agents in (4, 6, 8) or (1 <= num_agents <= 8)
        self.num_envs = int(num_envs)
        self.N = int(num_agents)
        self.M = len(DEFAULT_TARGETS)
        self.G = GRID_SIZE
        self.max_steps = int(max_steps)
        self.R_s = int(sensing_radius)
        self.R_c = float(comm_radius)
        self.move_cost = float(move_cost)
        self.collision_cost = float(collision_cost)
        self.target_reward = float(target_reward)
        self.explore_reward = float(explore_reward)
        self.aoi_cooldown = int(aoi_cooldown)
        self.respawn_prob = float(respawn_prob)
        self.dropout_k = int(dropout_k)
        self.dropout_step = int(dropout_step_frac * max_steps)
        self.obs_noise_std = float(obs_noise_std)
        self.rng = np.random.default_rng(seed)

        self.obs_grid = np.zeros((self.G, self.G), dtype=np.float32)
        for r, c in STATIC_OBSTACLES:
            self.obs_grid[r, c] = 1.0
        self.free_mask = self.obs_grid == 0.0
        self.free_cells = np.argwhere(self.free_mask).astype(np.int32)  # (F, 2)
        self.num_free_cells = int(len(self.free_cells))

        self.default_target_pos = np.array(DEFAULT_TARGETS, dtype=np.int32)  # (M, 2)
        self.win = 2 * self.R_s + 1
        self.win_size = self.win * self.win

        # Local obs:
        #   self pos (2)
        #   + local obstacle map (win^2)
        #   + local target map (win^2)
        #   + local AoI staleness map (win^2, clipped age/cooldown in [0,1])
        #   + 2x2 coarse sector active-target density (4)
        #   + 2x2 coarse sector AoI staleness mean (4)
        #   + dropped_flag (1) + t/T (1)
        self.obs_dim = 2 + 3 * self.win_size + 8 + 2
        # Neighbor message feature: (dr, dc, dist, last_moved, sees_target)
        self.nbr_dim = 5
        # Centralized global state: agents (r,c,dropped) + targets (r,c,active) + 4 sector AoI + t/T
        self.state_dim = 3 * self.N + 3 * self.M + 4 + 1
        self.n_actions = 5

        # Precompute sector masks for fast coarse AoI stats
        half = self.G // 2
        rr = np.arange(self.G)[:, None]
        cc = np.arange(self.G)[None, :]
        self.sector_masks = [
            self.free_mask & (rr < half) & (cc < half),
            self.free_mask & (rr < half) & (cc >= half),
            self.free_mask & (rr >= half) & (cc < half),
            self.free_mask & (rr >= half) & (cc >= half),
        ]
        self.sector_counts = np.array([max(1, int(m.sum())) for m in self.sector_masks], dtype=np.float32)

        # Precompute grid coordinates for fast disk coverage masks
        self.grid_r = np.broadcast_to(rr, (self.G, self.G))
        self.grid_c = np.broadcast_to(cc, (self.G, self.G))

        # State arrays
        self.pos = np.zeros((self.num_envs, self.N, 2), dtype=np.int32)
        self.dropped = np.zeros((self.num_envs, self.N), dtype=np.bool_)
        self.last_moved = np.zeros((self.num_envs, self.N), dtype=np.float32)
        self.target_pos = np.zeros((self.num_envs, self.M, 2), dtype=np.int32)
        self.target_active = np.ones((self.num_envs, self.M), dtype=np.bool_)
        self.cell_last_seen = np.full((self.num_envs, self.G, self.G), -self.aoi_cooldown - 1, dtype=np.int32)
        self.visited = np.zeros((self.num_envs, self.G, self.G), dtype=np.bool_)
        self.steps = np.zeros(self.num_envs, dtype=np.int32)
        self.dropout_done = np.zeros(self.num_envs, dtype=np.bool_)

        # Padded obstacle grid for fast window slicing
        self.pad_obs = np.ones((self.G + 2 * self.R_s, self.G + 2 * self.R_s), dtype=np.float32)
        self.pad_obs[self.R_s : self.R_s + self.G, self.R_s : self.R_s + self.G] = self.obs_grid

        self.spawn_pool = np.array(SPAWN_SLOTS_8, dtype=np.int32)
        self.reset()

    def _reset_mask(self, mask: np.ndarray):
        idxs = np.nonzero(mask)[0]
        for e in idxs:
            perm = self.rng.permutation(len(self.spawn_pool))[: self.N]
            self.pos[e] = self.spawn_pool[perm]
            self.dropped[e] = False
            self.last_moved[e] = 0.0
            self.target_pos[e] = self.default_target_pos.copy()
            self.target_active[e] = True
            self.cell_last_seen[e] = -self.aoi_cooldown - 1
            self.visited[e] = False
            self.steps[e] = 0
            self.dropout_done[e] = False

    def reset(self):
        self._reset_mask(np.ones(self.num_envs, dtype=bool))
        return self.get_obs_dict()

    def _compute_covered_grid(self, e: int) -> np.ndarray:
        covered = np.zeros((self.G, self.G), dtype=bool)
        rs2 = self.R_s * self.R_s
        for i in range(self.N):
            if self.dropped[e, i]:
                continue
            ri, ci = self.pos[e, i, 0], self.pos[e, i, 1]
            r0, r1 = max(0, ri - self.R_s), min(self.G, ri + self.R_s + 1)
            c0, c1 = max(0, ci - self.R_s), min(self.G, ci + self.R_s + 1)
            rr = np.arange(r0, r1)[:, None] - ri
            cc = np.arange(c0, c1)[None, :] - ci
            covered[r0:r1, c0:c1] |= (rr * rr + cc * cc) <= rs2
        return covered

    def _respawn_target_outside(self, e: int, m: int, covered: np.ndarray):
        """Respawn PoI target (e, m) randomly on a free cell NOT covered by any alive sensor."""
        occ = np.zeros((self.G, self.G), dtype=bool)
        for j in range(self.M):
            if j != m and self.target_active[e, j]:
                occ[self.target_pos[e, j, 0], self.target_pos[e, j, 1]] = True
        cand_mask = self.free_mask & (~covered) & (~occ)
        cands = np.argwhere(cand_mask)
        if len(cands) == 0:
            cands = np.argwhere(self.free_mask & (~occ))
        if len(cands) == 0:
            cands = self.free_cells
        pick = cands[self.rng.integers(len(cands))]
        self.target_pos[e, m, 0] = pick[0]
        self.target_pos[e, m, 1] = pick[1]
        self.target_active[e, m] = True

    def get_obs_dict(self):
        """
        Returns:
            obs:       (E, N, obs_dim)
            nbr_feats: (E, N, N, nbr_dim)
            comm_mask: (E, N, N) bool
            state:     (E, state_dim)
        """
        E, N, G, Rs = self.num_envs, self.N, self.G, self.R_s
        obs = np.zeros((E, N, self.obs_dim), dtype=np.float32)

        # Normalized AoI staleness grid in [0, 1] (1 = expired / never visited)
        age = self.steps[:, None, None] - self.cell_last_seen  # (E, G, G)
        stale_grid = np.clip(age.astype(np.float32) / float(self.aoi_cooldown), 0.0, 1.0)
        stale_pad = np.zeros((E, G + 2 * Rs, G + 2 * Rs), dtype=np.float32)
        stale_pad[:, Rs : Rs + G, Rs : Rs + G] = stale_grid

        # Padded per-env active-target grid
        tgt_pad = np.zeros((E, G + 2 * Rs, G + 2 * Rs), dtype=np.float32)
        e_idx = np.arange(E)[:, None]
        tr = self.target_pos[:, :, 0]  # (E, M)
        tc = self.target_pos[:, :, 1]
        tgt_pad[e_idx, tr + Rs, tc + Rs] = np.maximum(
            tgt_pad[e_idx, tr + Rs, tc + Rs],
            self.target_active.astype(np.float32),
        )

        # Coarse 2x2 sector active-target density (4) + AoI staleness mean (4)
        half = G // 2
        sectors = np.zeros((E, 4), dtype=np.float32)
        sec_idx = (tr >= half).astype(np.int32) * 2 + (tc >= half).astype(np.int32)
        act_f = self.target_active.astype(np.float32)
        for s in range(4):
            sectors[:, s] = (act_f * (sec_idx == s)).sum(axis=1) / float(self.M)

        sector_aoi = np.zeros((E, 4), dtype=np.float32)
        for s in range(4):
            sm = self.sector_masks[s]
            sector_aoi[:, s] = (stale_grid[:, sm].sum(axis=1)) / self.sector_counts[s]

        sees_target = np.zeros((E, N), dtype=np.float32)
        t_frac = (self.steps.astype(np.float32) / float(self.max_steps))[:, None]

        # Local window extraction
        o1 = 2 + self.win_size
        o2 = o1 + self.win_size
        o3 = o2 + self.win_size
        for i in range(N):
            r = self.pos[:, i, 0]
            c = self.pos[:, i, 1]
            obs[:, i, 0] = r / float(G - 1)
            obs[:, i, 1] = c / float(G - 1)
            for e in range(E):
                re, ce = r[e], c[e]
                obs[e, i, 2:o1] = self.pad_obs[re : re + self.win, ce : ce + self.win].ravel()
                twin = tgt_pad[e, re : re + self.win, ce : ce + self.win].ravel()
                obs[e, i, o1:o2] = twin
                obs[e, i, o2:o3] = stale_pad[e, re : re + self.win, ce : ce + self.win].ravel()
                if twin.sum() > 0:
                    sees_target[e, i] = 1.0
            obs[:, i, o3 : o3 + 4] = sectors
            obs[:, i, o3 + 4 : o3 + 8] = sector_aoi
            obs[:, i, -2] = self.dropped[:, i].astype(np.float32)
            obs[:, i, -1] = t_frac[:, 0]

        # Neighbor communication features & mask
        dr = (self.pos[:, None, :, 0] - self.pos[:, :, None, 0]).astype(np.float32)
        dc = (self.pos[:, None, :, 1] - self.pos[:, :, None, 1]).astype(np.float32)
        dist = np.sqrt(dr * dr + dc * dc)
        eye = np.eye(N, dtype=bool)[None, :, :]
        alive_j = (~self.dropped)[:, None, :]
        comm_mask = ((dist <= self.R_c) & alive_j) | eye

        nbr_feats = np.zeros((E, N, N, self.nbr_dim), dtype=np.float32)
        nbr_feats[:, :, :, 0] = dr / float(G - 1)
        nbr_feats[:, :, :, 1] = dc / float(G - 1)
        nbr_feats[:, :, :, 2] = dist / (float(G) * 1.414)
        nbr_feats[:, :, :, 3] = self.last_moved[:, None, :]
        nbr_feats[:, :, :, 4] = sees_target[:, None, :]

        # Test-time sensor observation / ranging noise
        if self.obs_noise_std > 0.0:
            obs[:, :, :-2] += self.rng.normal(0.0, self.obs_noise_std, size=obs[:, :, :-2].shape).astype(np.float32)
            nbr_feats += self.rng.normal(0.0, self.obs_noise_std, size=nbr_feats.shape).astype(np.float32)

        # Centralized global state (noise-free for CTDE Critic / QMIX mixer)
        state = np.zeros((E, self.state_dim), dtype=np.float32)
        state[:, : 2 * N] = (self.pos.astype(np.float32) / float(G - 1)).reshape(E, 2 * N)
        state[:, 2 * N : 3 * N] = self.dropped.astype(np.float32)
        state[:, 3 * N : 3 * N + 2 * self.M] = (self.target_pos.astype(np.float32) / float(G - 1)).reshape(E, 2 * self.M)
        state[:, 3 * N + 2 * self.M : 3 * N + 3 * self.M] = self.target_active.astype(np.float32)
        state[:, 3 * N + 3 * self.M : 3 * N + 3 * self.M + 4] = sector_aoi
        state[:, -1] = t_frac[:, 0]

        return obs, nbr_feats, comm_mask, state

    def step(self, actions: np.ndarray):
        """
        actions: int array of shape (E, N) with values in [0, 4].
        Returns: (obs, nbr_feats, comm_mask, state), rewards (E, N), dones (E,), info
        """
        E, N = self.num_envs, self.N
        actions = np.asarray(actions, dtype=np.int32)

        # Mid-episode sensor dropout if enabled (test-time stress test)
        if self.dropout_k > 0:
            trig = (self.steps >= self.dropout_step) & (~self.dropout_done)
            for e in np.nonzero(trig)[0]:
                drop_ids = self.rng.choice(N, size=min(self.dropout_k, N - 1), replace=False)
                self.dropped[e, drop_ids] = True
                self.dropout_done[e] = True

        eff_actions = np.where(self.dropped, 4, actions)

        move_cost = np.zeros((E, N), dtype=np.float32)
        coll_cost = np.zeros((E, N), dtype=np.float32)
        collisions = np.zeros(E, dtype=np.float32)
        shared_r = np.zeros(E, dtype=np.float32)
        captures = np.zeros(E, dtype=np.float32)
        rs2 = self.R_s * self.R_s

        for e in range(E):
            cur_step = int(self.steps[e])
            order = self.rng.permutation(N)
            for i in order:
                a = eff_actions[e, i]
                if a == 4:
                    self.last_moved[e, i] = 0.0
                    continue
                self.last_moved[e, i] = 1.0
                move_cost[e, i] += self.move_cost
                nr = self.pos[e, i, 0] + ACTION_DELTAS[a, 0]
                nc = self.pos[e, i, 1] + ACTION_DELTAS[a, 1]
                if nr < 0 or nr >= self.G or nc < 0 or nc >= self.G or self.obs_grid[nr, nc] > 0.5:
                    coll_cost[e, i] += self.collision_cost
                    collisions[e] += 1.0
                    continue
                occupied = False
                for j in range(N):
                    if j != i and self.pos[e, j, 0] == nr and self.pos[e, j, 1] == nc:
                        occupied = True
                        break
                if occupied:
                    coll_cost[e, i] += self.collision_cost
                    collisions[e] += 1.0
                    continue
                self.pos[e, i, 0] = nr
                self.pos[e, i, 1] = nc

            # AoI periodic coverage update within Euclidean disk R_s (only active sensors)
            covered_e = np.zeros((self.G, self.G), dtype=bool)
            for i in range(N):
                if self.dropped[e, i]:
                    continue
                ri, ci = self.pos[e, i, 0], self.pos[e, i, 1]
                r0, r1 = max(0, ri - self.R_s), min(self.G, ri + self.R_s + 1)
                c0, c1 = max(0, ci - self.R_s), min(self.G, ci + self.R_s + 1)
                rr = np.arange(r0, r1)[:, None] - ri
                cc = np.arange(c0, c1)[None, :] - ci
                covered_e[r0:r1, c0:c1] |= (rr * rr + cc * cc) <= rs2

            expired_mask = (cur_step - self.cell_last_seen[e]) >= self.aoi_cooldown
            reward_mask = covered_e & self.free_mask & expired_mask
            newly_covered = int(reward_mask.sum())
            shared_r[e] += newly_covered * self.explore_reward

            # Refresh timestamp for all currently covered free cells (keeps cooldown accurate while camping)
            refresh_mask = covered_e & self.free_mask
            self.cell_last_seen[e, refresh_mask] = cur_step
            self.visited[e] |= refresh_mask

            # Check active PoI target captures (within sensing radius R_s of any alive sensor)
            for m in range(self.M):
                if not self.target_active[e, m]:
                    continue
                tr, tc = self.target_pos[e, m]
                if covered_e[tr, tc]:
                    self.target_active[e, m] = False
                    shared_r[e] += self.target_reward
                    captures[e] += 1.0

            # Dynamic target refresh strictly OUTSIDE currently covered cells (no standing-still camping!)
            inactive_ms = np.nonzero(~self.target_active[e])[0]
            if len(inactive_ms) > 0:
                draws = self.rng.random(len(inactive_ms)) < self.respawn_prob
                for m in inactive_ms[draws]:
                    self._respawn_target_outside(e, int(m), covered_e)

        # Individual utility: shared_r - private_cost (Theorem 4.1 / 4.5 structure)
        rewards = shared_r[:, None] - move_cost - coll_cost
        team_reward = shared_r - move_cost.sum(axis=1) - coll_cost.sum(axis=1)

        # Compute fresh AoI coverage rate BEFORE incrementing step (current step's scanned cells have age 0)
        fresh_mask = self.free_mask[None, :, :] & ((self.steps[:, None, None] - self.cell_last_seen) < self.aoi_cooldown)
        aoi_cov_rates = fresh_mask.sum(axis=(1, 2)).astype(np.float32) / float(self.num_free_cells)
        uniq_cov_rates = self.visited.sum(axis=(1, 2)).astype(np.float32) / float(self.num_free_cells)

        self.steps += 1
        dones = self.steps >= self.max_steps

        info = {
            "shared_reward": shared_r,
            "team_reward": team_reward,
            "move_cost": move_cost,
            "collision_cost": coll_cost,
            "collisions": collisions,
            "captures": captures,
            "coverage_rate": aoi_cov_rates,
            "unique_coverage_rate": uniq_cov_rates,
            "positions": self.pos.copy(),
            "target_pos": self.target_pos.copy(),
            "target_active": self.target_active.copy(),
            "dropped": self.dropped.copy(),
        }

        if np.any(dones):
            self._reset_mask(dones)

        return self.get_obs_dict(), rewards, dones, info
