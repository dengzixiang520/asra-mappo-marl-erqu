"""
Main Testbed: Vectorized 12x12 Multi-Mobile-Sensor Cooperative Coverage Environment
(for Applied Soft Computing / IEEE Sensors Journal ASRA-MAPPO paper).

Features:
- 12x12 2D grid with static obstacles and M=8 periodically refreshing PoI targets.
- Supports num_agents in {4, 6, 8} cleanly via a single constructor arg.
- Limited sensing radius R_s=2 (5x5 local window) and limited communication radius R_c=4.
- Unified 5 discrete actions: 0=up, 1=down, 2=left, 3=right, 4=stay (compatible with
  value-factorization QMIX/DrIGM and policy-gradient MAPPO/SRPO/ASRA-MAPPO).
- Built-in free-riding incentive:
    * Shared team reward for covering active PoI targets (+1.5) and fresh cells (+0.05).
    * Private movement energy cost (-0.18 per non-stay) and collision penalty (-1.0).
- Built-in test-time stress switches:
    * dropout_k: randomly freeze k sensors at t = int(0.3 * max_steps).
    * obs_noise_std: Gaussian sensing/ranging noise on local obs & neighbor features.
- Tracks business metrics: coverage_rate, target_captures, team_return, shared_return,
  energy_std (free-riding imbalance), collision_rate.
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
    """Fast vectorized multi-mobile-sensor cooperative coverage environment."""

    def __init__(
        self,
        num_envs: int = 64,
        num_agents: int = 4,
        max_steps: int = 100,
        sensing_radius: int = 2,
        comm_radius: float = 4.0,
        move_cost: float = 0.18,
        collision_cost: float = 1.0,
        target_reward: float = 1.5,
        explore_reward: float = 0.04,
        respawn_prob: float = 0.08,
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
        self.respawn_prob = float(respawn_prob)
        self.dropout_k = int(dropout_k)
        self.dropout_step = int(dropout_step_frac * max_steps)
        self.obs_noise_std = float(obs_noise_std)
        self.rng = np.random.default_rng(seed)

        self.obs_grid = np.zeros((self.G, self.G), dtype=np.float32)
        for r, c in STATIC_OBSTACLES:
            self.obs_grid[r, c] = 1.0
        self.num_free_cells = int((self.obs_grid == 0).sum())

        self.target_pos = np.array(DEFAULT_TARGETS, dtype=np.int32)  # (M, 2)
        self.win = 2 * self.R_s + 1
        self.win_size = self.win * self.win

        # Local obs: self pos (2) + local obstacle map (win^2) + local target map (win^2)
        #            + 2x2 coarse sector active-target density (4) + dropped_flag (1) + t/T (1)
        self.obs_dim = 2 + 2 * self.win_size + 4 + 2
        # Neighbor message feature: (dr, dc, dist, last_moved, sees_target)
        self.nbr_dim = 5
        # Centralized global state: agents (r,c,dropped) + targets (r,c,active) + t/T
        self.state_dim = 3 * self.N + 3 * self.M + 1
        self.n_actions = 5

        # State arrays
        self.pos = np.zeros((self.num_envs, self.N, 2), dtype=np.int32)
        self.dropped = np.zeros((self.num_envs, self.N), dtype=np.bool_)
        self.last_moved = np.zeros((self.num_envs, self.N), dtype=np.float32)
        self.target_active = np.ones((self.num_envs, self.M), dtype=np.bool_)
        self.visited = np.zeros((self.num_envs, self.G, self.G), dtype=np.bool_)
        self.steps = np.zeros(self.num_envs, dtype=np.int32)
        self.dropout_done = np.zeros(self.num_envs, dtype=np.bool_)

        # Padded obstacle & target grids for fast window slicing
        self.pad_obs = np.ones((self.G + 2 * self.R_s, self.G + 2 * self.R_s), dtype=np.float32)
        self.pad_obs[self.R_s : self.R_s + self.G, self.R_s : self.R_s + self.G] = self.obs_grid

        self.spawn_pool = np.array(SPAWN_SLOTS_8, dtype=np.int32)
        self.reset()

    def _reset_mask(self, mask: np.ndarray):
        idxs = np.nonzero(mask)[0]
        for e in idxs:
            # Random assignment of spawn slots so policies are slot-symmetric
            perm = self.rng.permutation(len(self.spawn_pool))[: self.N]
            self.pos[e] = self.spawn_pool[perm]
            self.dropped[e] = False
            self.last_moved[e] = 0.0
            self.target_active[e] = True
            self.visited[e] = False
            self.steps[e] = 0
            self.dropout_done[e] = False

    def reset(self):
        self._reset_mask(np.ones(self.num_envs, dtype=bool))
        return self.get_obs_dict()

    def get_obs_dict(self):
        """
        Returns:
            obs:       (E, N, obs_dim)
            nbr_feats: (E, N, N, nbr_dim)
            comm_mask: (E, N, N) bool (True if j in R_c of i and not dropped; self always True)
            state:     (E, state_dim)
        """
        E, N, G, Rs = self.num_envs, self.N, self.G, self.R_s
        obs = np.zeros((E, N, self.obs_dim), dtype=np.float32)

        # Build padded active-target grid (E, G+2Rs, G+2Rs)
        tgt_pad = np.zeros((E, G + 2 * Rs, G + 2 * Rs), dtype=np.float32)
        for m in range(self.M):
            tr, tc = self.target_pos[m]
            tgt_pad[:, tr + Rs, tc + Rs] = self.target_active[:, m].astype(np.float32)

        # Coarse 2x2 sector active-target density (4 dims)
        sectors = np.zeros((E, 4), dtype=np.float32)
        half = G // 2
        for m in range(self.M):
            tr, tc = self.target_pos[m]
            sec = (0 if tr < half else 2) + (0 if tc < half else 1)
            sectors[:, sec] += self.target_active[:, m].astype(np.float32)
        sectors /= float(self.M)

        sees_target = np.zeros((E, N), dtype=np.float32)
        t_frac = (self.steps.astype(np.float32) / float(self.max_steps))[:, None]

        # Local window extraction (vectorized over envs for each agent)
        for i in range(N):
            r = self.pos[:, i, 0]
            c = self.pos[:, i, 1]
            obs[:, i, 0] = r / float(G - 1)
            obs[:, i, 1] = c / float(G - 1)
            for e in range(E):
                re, ce = r[e], c[e]
                obs[e, i, 2 : 2 + self.win_size] = self.pad_obs[re : re + self.win, ce : ce + self.win].ravel()
                twin = tgt_pad[e, re : re + self.win, ce : ce + self.win].ravel()
                obs[e, i, 2 + self.win_size : 2 + 2 * self.win_size] = twin
                if twin.sum() > 0:
                    sees_target[e, i] = 1.0
            obs[:, i, 2 + 2 * self.win_size : 2 + 2 * self.win_size + 4] = sectors
            obs[:, i, -2] = self.dropped[:, i].astype(np.float32)
            obs[:, i, -1] = t_frac[:, 0]

        # Neighbor communication features & mask
        dr = (self.pos[:, None, :, 0] - self.pos[:, :, None, 0]).astype(np.float32)  # (E, N, N)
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

        # Inject test-time sensor observation / ranging noise
        if self.obs_noise_std > 0.0:
            obs[:, :, :-2] += self.rng.normal(0.0, self.obs_noise_std, size=obs[:, :, :-2].shape).astype(np.float32)
            nbr_feats += self.rng.normal(0.0, self.obs_noise_std, size=nbr_feats.shape).astype(np.float32)

        # Centralized global state (noise-free for CTDE Critic / QMIX mixer)
        state = np.zeros((E, self.state_dim), dtype=np.float32)
        p_norm = self.pos.astype(np.float32) / float(G - 1)
        state[:, : 2 * N] = p_norm.reshape(E, 2 * N)
        state[:, 2 * N : 3 * N] = self.dropped.astype(np.float32)
        t_norm = np.broadcast_to((self.target_pos.astype(np.float32) / float(G - 1))[None, :, :], (E, self.M, 2))
        state[:, 3 * N : 3 * N + 2 * self.M] = t_norm.reshape(E, 2 * self.M)
        state[:, 3 * N + 2 * self.M : 3 * N + 3 * self.M] = self.target_active.astype(np.float32)
        state[:, -1] = t_frac[:, 0]

        return obs, nbr_feats, comm_mask, state

    def step(self, actions: np.ndarray):
        """
        actions: int array of shape (E, N) with values in [0, 4].
        Returns: (obs, nbr_feats, comm_mask, state), rewards (E, N), dones (E,), info
        """
        E, N = self.num_envs, self.N
        actions = np.asarray(actions, dtype=np.int32)

        # Apply mid-episode sensor dropout if enabled (test-time stress test)
        if self.dropout_k > 0:
            trig = (self.steps >= self.dropout_step) & (~self.dropout_done)
            for e in np.nonzero(trig)[0]:
                drop_ids = self.rng.choice(N, size=min(self.dropout_k, N - 1), replace=False)
                self.dropped[e, drop_ids] = True
                self.dropout_done[e] = True

        # Dropped sensors are forced to stay
        eff_actions = np.where(self.dropped, 4, actions)

        move_cost = np.zeros((E, N), dtype=np.float32)
        coll_cost = np.zeros((E, N), dtype=np.float32)
        collisions = np.zeros(E, dtype=np.float32)
        shared_r = np.zeros(E, dtype=np.float32)
        captures = np.zeros(E, dtype=np.float32)

        # Random sequential agent order for fair collision resolution
        for e in range(E):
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
                # Out-of-bounds or obstacle collision
                if nr < 0 or nr >= self.G or nc < 0 or nc >= self.G or self.obs_grid[nr, nc] > 0.5:
                    coll_cost[e, i] += self.collision_cost
                    collisions[e] += 1.0
                    continue
                # Agent-agent collision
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

            # Update fresh grid cell coverage within Euclidean sensing disk R_s (only active sensors)
            newly_visited = 0
            for i in range(N):
                if self.dropped[e, i]:
                    continue
                ri, ci = self.pos[e, i, 0], self.pos[e, i, 1]
                r0, r1 = max(0, ri - self.R_s), min(self.G, ri + self.R_s + 1)
                c0, c1 = max(0, ci - self.R_s), min(self.G, ci + self.R_s + 1)
                rr = np.arange(r0, r1)[:, None] - ri
                cc = np.arange(c0, c1)[None, :] - ci
                in_disk = (rr * rr + cc * cc) <= (self.R_s * self.R_s)
                sub = self.visited[e, r0:r1, c0:c1]
                free_sub = self.obs_grid[r0:r1, c0:c1] == 0.0
                new_mask = (~sub) & free_sub & in_disk
                cnt = int(new_mask.sum())
                if cnt > 0:
                    sub[new_mask] = True
                    newly_visited += cnt
            shared_r[e] += newly_visited * self.explore_reward

            # Check active PoI target captures (within sensing radius R_s of any alive sensor)
            for m in range(self.M):
                if not self.target_active[e, m]:
                    continue
                tr, tc = self.target_pos[m]
                for i in range(N):
                    if self.dropped[e, i]:
                        continue
                    dr = self.pos[e, i, 0] - tr
                    dc = self.pos[e, i, 1] - tc
                    if dr * dr + dc * dc <= self.R_s * self.R_s:
                        self.target_active[e, m] = False
                        shared_r[e] += self.target_reward
                        captures[e] += 1.0
                        break

        # Independent target refresh
        draw = self.rng.random((E, self.M)) < self.respawn_prob
        self.target_active = np.where((~self.target_active) & draw, True, self.target_active)

        # Individual utility: shared_r - private_cost (Theorem 4.1 / 4.5 structure)
        rewards = shared_r[:, None] - move_cost - coll_cost
        team_reward = shared_r - move_cost.sum(axis=1) - coll_cost.sum(axis=1)

        self.steps += 1
        dones = self.steps >= self.max_steps
        cov_rates = self.visited.sum(axis=(1, 2)).astype(np.float32) / float(self.num_free_cells)

        info = {
            "shared_reward": shared_r,
            "team_reward": team_reward,
            "move_cost": move_cost,
            "collision_cost": coll_cost,
            "collisions": collisions,
            "captures": captures,
            "coverage_rate": cov_rates,
            "positions": self.pos.copy(),
            "dropped": self.dropped.copy(),
        }

        if np.any(dones):
            self._reset_mask(dones)

        return self.get_obs_dict(), rewards, dones, info
