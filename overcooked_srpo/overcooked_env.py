"""
Vectorized 5x5 Overcooked Gridworld environment faithfully matching
Appendix D.2 (and Figure 5) of:
'Training Generalizable Collaborative Agents via Strategic Risk Aversion'
(arXiv:2602.21515v2).

Rules:
- 5x5 grid with 2 agents acting simultaneously.
- Solid central pot at (2, 2).
- Two fixed onion sources at (3, 1) and (4, 3).
- Agents start from one of two symmetric top-left configurations:
  ((0, 1), (1, 0)) or ((1, 0), (0, 1)).
- Actions: 0=up, 1=down, 2=left, 3=right, 4=stay.
- Non-stay actions incur a private movement cost of 0.2.
- Sequential updates applied in random order each step.
- Collisions (moving into the other agent's cell) are blocked and penalized 2.0.
- Picking up an available onion (max carry 1) gives shared reward +1.0.
- Delivering an onion by moving into the solid pot (2, 2) gives shared reward +10.0.
- Each unavailable onion respawns independently with probability 0.2 per step.
- Full observation: both agents' positions, carry status, and onion availability.
"""

import numpy as np


GRID_SIZE = 5
POT_POS = (2, 2)
ONION_POS = ((3, 1), (4, 3))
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
MOVE_COST = 0.2
COLLISION_COST = 2.0
PICKUP_REWARD = 1.0
DELIVER_REWARD = 10.0
RESPAWN_PROB = 0.2


class VecOvercookedEnv:
    """Fast vectorized 2-agent 5x5 Overcooked Gridworld."""

    def __init__(self, num_envs: int = 64, max_steps: int = 128, seed: int = 0):
        self.num_envs = int(num_envs)
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(seed)

        self.pos = np.zeros((self.num_envs, 2, 2), dtype=np.int32)
        self.carry = np.zeros((self.num_envs, 2), dtype=np.int32)
        self.onion_avail = np.ones((self.num_envs, 2), dtype=np.int32)
        self.steps = np.zeros(self.num_envs, dtype=np.int32)

        self.obs_dim = 25 + 25 + 2 + 2  # ego pos OH, other pos OH, carries, onions = 54
        self.n_actions = 5

        self.onion_r = np.array([p[0] for p in ONION_POS], dtype=np.int32)
        self.onion_c = np.array([p[1] for p in ONION_POS], dtype=np.int32)
        self.env_idx = np.arange(self.num_envs, dtype=np.int32)

        self.reset()

    def _reset_mask(self, mask: np.ndarray):
        n = int(mask.sum())
        if n == 0:
            return
        swap = self.rng.integers(0, 2, size=n)
        # config 0: agent0=(0,1), agent1=(1,0); config 1: swapped
        p0 = np.where(swap[:, None] == 0, np.array([0, 1]), np.array([1, 0]))
        p1 = np.where(swap[:, None] == 0, np.array([1, 0]), np.array([0, 1]))
        self.pos[mask, 0, :] = p0
        self.pos[mask, 1, :] = p1
        self.carry[mask] = 0
        self.onion_avail[mask] = 1
        self.steps[mask] = 0

    def reset(self):
        self._reset_mask(np.ones(self.num_envs, dtype=bool))
        return self._get_obs()

    def _encode_agent_obs(self, self_id: int) -> np.ndarray:
        other_id = 1 - self_id
        obs = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)

        self_flat = self.pos[:, self_id, 0] * GRID_SIZE + self.pos[:, self_id, 1]
        other_flat = self.pos[:, other_id, 0] * GRID_SIZE + self.pos[:, other_id, 1]

        obs[self.env_idx, self_flat] = 1.0
        obs[self.env_idx, 25 + other_flat] = 1.0
        obs[:, 50] = self.carry[:, self_id].astype(np.float32)
        obs[:, 51] = self.carry[:, other_id].astype(np.float32)
        obs[:, 52:54] = self.onion_avail.astype(np.float32)
        return obs

    def _get_obs(self):
        return self._encode_agent_obs(0), self._encode_agent_obs(1)

    def _apply_agent(
        self,
        env_mask: np.ndarray,
        agent_id: int,
        actions: np.ndarray,
        shared_reward: np.ndarray,
        move_cost: np.ndarray,
        collision_cost: np.ndarray,
        deliveries: np.ndarray,
        collisions: np.ndarray,
    ):
        idx = np.nonzero(env_mask)[0]
        if idx.size == 0:
            return

        other_id = 1 - agent_id
        act = actions[idx, agent_id]
        is_move = act != 4

        move_cost[idx, agent_id] += np.where(is_move, MOVE_COST, 0.0)

        delta = ACTION_DELTAS[act]
        tgt = np.clip(self.pos[idx, agent_id] + delta, 0, GRID_SIZE - 1)

        is_pot = (tgt[:, 0] == POT_POS[0]) & (tgt[:, 1] == POT_POS[1])
        is_other = (tgt[:, 0] == self.pos[idx, other_id, 0]) & (
            tgt[:, 1] == self.pos[idx, other_id, 1]
        )

        # Deliver if attempting to move into solid pot while carrying
        do_deliver = is_move & is_pot & (self.carry[idx, agent_id] == 1)
        if np.any(do_deliver):
            d_idx = idx[do_deliver]
            self.carry[d_idx, agent_id] = 0
            shared_reward[d_idx] += DELIVER_REWARD
            deliveries[d_idx] += 1

        # Collision if moving into other agent's cell
        do_collide = is_move & is_other
        if np.any(do_collide):
            c_idx = idx[do_collide]
            collision_cost[c_idx, agent_id] += COLLISION_COST
            collisions[c_idx, agent_id] += 1

        # Free move if not pot and not other agent
        do_step = is_move & (~is_pot) & (~is_other)
        if np.any(do_step):
            s_idx = idx[do_step]
            self.pos[s_idx, agent_id] = tgt[do_step]

            # Check onion pickup at each fixed source
            for k in range(2):
                can_pick = (
                    (self.carry[s_idx, agent_id] == 0)
                    & (self.onion_avail[s_idx, k] == 1)
                    & (self.pos[s_idx, agent_id, 0] == self.onion_r[k])
                    & (self.pos[s_idx, agent_id, 1] == self.onion_c[k])
                )
                if np.any(can_pick):
                    p_idx = s_idx[can_pick]
                    self.carry[p_idx, agent_id] = 1
                    self.onion_avail[p_idx, k] = 0
                    shared_reward[p_idx] += PICKUP_REWARD

    def step(self, act0: np.ndarray, act1: np.ndarray):
        """
        act0, act1: int arrays of shape (num_envs,) with values in [0, 4].
        Returns (obs0, obs1), (r0, r1), dones, info_dict.
        """
        actions = np.stack([act0, act1], axis=1).astype(np.int32)
        shared_reward = np.zeros(self.num_envs, dtype=np.float32)
        move_cost = np.zeros((self.num_envs, 2), dtype=np.float32)
        collision_cost = np.zeros((self.num_envs, 2), dtype=np.float32)
        deliveries = np.zeros(self.num_envs, dtype=np.int32)
        collisions = np.zeros((self.num_envs, 2), dtype=np.int32)

        # Random sequential order per env
        first_is_0 = self.rng.random(self.num_envs) < 0.5
        first_is_1 = ~first_is_0

        self._apply_agent(first_is_0, 0, actions, shared_reward, move_cost, collision_cost, deliveries, collisions)
        self._apply_agent(first_is_1, 1, actions, shared_reward, move_cost, collision_cost, deliveries, collisions)
        # Second mover
        self._apply_agent(first_is_1, 0, actions, shared_reward, move_cost, collision_cost, deliveries, collisions)
        self._apply_agent(first_is_0, 1, actions, shared_reward, move_cost, collision_cost, deliveries, collisions)

        # Independent onion respawn
        respawn_draw = self.rng.random((self.num_envs, 2)) < RESPAWN_PROB
        self.onion_avail = np.where((self.onion_avail == 0) & respawn_draw, 1, self.onion_avail)

        r0 = shared_reward - move_cost[:, 0] - collision_cost[:, 0]
        r1 = shared_reward - move_cost[:, 1] - collision_cost[:, 1]
        team_reward = shared_reward - move_cost[:, 0] - move_cost[:, 1] - collision_cost[:, 0] - collision_cost[:, 1]

        self.steps += 1
        dones = self.steps >= self.max_steps

        info = {
            "shared_reward": shared_reward,
            "team_reward": team_reward,
            "move_cost": move_cost,
            "collision_cost": collision_cost,
            "deliveries": deliveries,
            "collisions": collisions,
        }

        if np.any(dones):
            self._reset_mask(dones)

        obs0, obs1 = self._get_obs()
        return (obs0, obs1), (r0, r1), dones, info
