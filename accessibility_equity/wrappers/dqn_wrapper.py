"""
DQN-oriented wrapper for the accessibility-equity transport task.

Standard DQN expects a single ``Discrete`` action space and a flat vector
observation. This wrapper provides that first, minimal DQN-compatible view by
restricting control to one vehicle while reusing the project-local scenario,
human policy, simulator, and reward logic from ``TransportGymWrapper``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Dict, Optional

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces
import torch
from torch.nn.functional import one_hot

from accessibility_equity.wrappers.gym_wrapper import TransportGymWrapper



class DQNTransportWrapper(gym.Env):
    """
    Single-vehicle DQN-compatible wrapper.

    The underlying environment is still ``TransportGymWrapper``. This class
    adapts the task into a decision process where each DQN action is meaningful:

    - fixed destination action: ``0`` clears the destination, ``1..N`` choose a
      network node as the vehicle destination during routing
    - ``decision_mode='routing'`` returns only vehicle routing decisions and
      auto-departs along the current shortest path between routing decisions
    - ``decision_mode='routing_departing'`` returns both routing decisions and
      departing edge choices; unboarding, boarding, and edge-travel phases are
      still advanced internally
    - dict observation -> flat float vector with compact control-state features

    """

    metadata = TransportGymWrapper.metadata

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.use_action_masking = bool(kwargs.pop("use_action_masking", False))
        self.decision_mode = str(kwargs.pop("decision_mode", "routing"))
        valid_decision_modes = {"routing", "routing_departing"}
        if self.decision_mode not in valid_decision_modes:
            raise ValueError(
                "decision_mode must be one of "
                f"{sorted(valid_decision_modes)}, got {self.decision_mode!r}."
            )
        if "seed" in kwargs and "scenario_seed" not in kwargs:
            kwargs["scenario_seed"] = kwargs.pop("seed")
        kwargs["num_vehicles"] = 1
        self.base_env = TransportGymWrapper(*args, **kwargs)
        # Reuse the object owning the supplied bound reward method.
        reward_model = getattr(self.base_env.reward_function, "__self__", None)
        self.reward_model = (
            reward_model
            if callable(getattr(reward_model, "service_reward", None))
            and callable(getattr(reward_model, "potential_reward", None))
            and hasattr(reward_model, "gamma")
            else None
        )
        self.num_humans = self.base_env.num_humans
        self.num_vehicles = 1
        self.vehicle_agent = self.base_env.vehicle_agents[0]
        self.node_order = list(self.base_env.env.network.nodes())
        self.node_to_index = {node: index for index, node in enumerate(self.node_order)}
        self.auto_advance_callback: Optional[
            Callable[["DQNTransportWrapper", Dict[str, Any]], None]
        ] = None
        self.action_space = spaces.Discrete(len(self.node_order) + 1)
        flat_observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                4
                + 1
                + 2 * self.num_vehicles
                + self.num_vehicles * len(self.node_order)
                + 2 * self.num_humans
                + self.num_humans * len(self.node_order)
                + 2 * len(self.node_order)
                + 1
                + self.num_humans  # Aboard indicators.
                + self.num_humans,  # Active travel demand indicators.
            ),
            dtype=np.float32,
        )
        if self.use_action_masking:
            self.observation_space = spaces.Dict(
                {
                    "features": flat_observation_space,
                    "action_mask": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(self.action_space.n,),
                        dtype=np.float32,
                    ),
                }
            )
        else:
            self.observation_space = flat_observation_space

    def action_masks(self) -> np.ndarray:
        """
        Return the valid mask for the unified vehicle-node action space.

        Actions use one stable index space:
        - 0: pass/stay/no target
        - 1..N: node index in ``self.node_order``

        In routing, node actions set a vehicle destination. When
        ``decision_mode='routing_departing'``, departing node actions mean
        depart to that neighbor node, so only outgoing neighbors are valid.
        Boarding and unboarding are environment-controlled human phases, so the
        learning vehicle can only pass and the wrapper normally skips them.
        """
        mask = np.zeros(self.action_space.n, dtype=bool)
        mask[0] = True
        #mask =[True, False, False, False, False, False, False]

        env = self.base_env.env
        if not self._vehicle_is_at_node():
            return mask

        current_node = self._position_to_node(
            env.agent_positions.get(self.vehicle_agent)
        )
        if current_node is None:
            return mask

        if env.step_type == "routing":
            destination = env.vehicle_destinations.get(self.vehicle_agent)

            if destination is not None and current_node != destination:
                # before arrival, only allow keeping the current destination
                mask[:] = False
                mask[self.node_to_index[destination] + 1] = True
            else:
                # allow a new destination when no target is set or the target is reached.
                mask[:] = True

        elif env.step_type == "departing" and self.decision_mode == "routing_departing":
            for _source, target in env.network.out_edges(current_node):
                node_index = self.node_to_index.get(target)
                if node_index is not None:
                    mask[node_index + 1] = True

        return mask

    def _masked_node_action_to_underlying_action(self, action: int) -> int:
        """
        Translate a unified node action into the current underlying vehicle action.
        """
        env = self.base_env.env
        action = int(action)
        if action < 0 or action >= self.action_space.n:
            return 0

        if not self.action_masks()[action]:
            return 0

        if env.step_type == "routing":
            return action

        if env.step_type != "departing" or action == 0:
            return 0

        current_node = self._position_to_node(
            env.agent_positions.get(self.vehicle_agent)
        )
        target_node = self.node_order[action - 1]
        outgoing_edges = list(env.network.out_edges(current_node))
        for index, edge in enumerate(outgoing_edges, start=1):
            if edge[1] == target_node:
                return index
        return 0

    def _add_action_mask_info(self, info: Dict[str, Any]) -> Dict[str, Any]:
        info = dict(info)
        info["action_mask"] = self.action_masks()
        return info

    def _format_observation(
        self, obs: Dict[str, Any]
    ) -> np.ndarray | Dict[str, np.ndarray]:
        flat_obs = self._flatten_observation(obs)
        if not self.use_action_masking:
            return flat_obs
        return {
            "features": flat_obs,
            "action_mask": self.action_masks().astype(np.float32),
        }

    def _position_to_node(self, pos: Any, edge_to_target=False) -> Optional[Any]:
        """
           Convert an agent position into a representative network node.

           Positions are stored either as a node id, when the agent is exactly at a
           node, or as ``((source, target), coord)``, when the agent is traveling along
           an edge. For edge positions, return the source node by default, or the
           target node when ``edge_to_target=True``.
           """
        if pos is None:
            return None
        if isinstance(pos, tuple):
            edge, _coord = pos
            if edge and len(edge) >= 2:
                return edge[1] if edge_to_target else edge[0]
            return None
        return pos

    def _node_feature(self, node: Any) -> float:
        if node is None:
            return -1.0
        return float(self.node_to_index.get(node, -1))

    def _vehicle_is_at_node(self) -> bool:
        pos = self.base_env.env.agent_positions.get(self.vehicle_agent)
        return pos is not None and not isinstance(pos, tuple)

    def _make_vehicle_action_for_current_phase(
        self,
        routing_action: Optional[int],
        hold_destination_action: Optional[int] = None,
        auto_depart: bool = True,
    ) -> int:
        """
        Return the vehicle action for the current underlying phase.

        DQN only controls routing destinations. In intermediate routing phases,
        ``hold_destination_action`` repeats the active target so action 0 does
        not accidentally clear the destination. In departing phases, the wrapper
        chooses the outgoing edge on the shortest path to the current
        destination. Other phases pass for the vehicle.
        """
        env = self.base_env.env
        step_type = env.step_type

        if step_type == "routing":
            if not self._vehicle_is_at_node():
                return 0
            if routing_action is not None:
                return int(routing_action)
            if hold_destination_action is not None:
                return int(hold_destination_action)
            return 0

        if (
            step_type != "departing"
            or not self._vehicle_is_at_node()
            or not auto_depart
        ):
            return 0

        current_node = self._position_to_node(
            env.agent_positions.get(self.vehicle_agent)
        )
        destination = env.vehicle_destinations.get(self.vehicle_agent)
        if current_node is None or destination is None or current_node == destination:
            return 0

        try:
            path = nx.shortest_path(
                env.network,
                source=current_node,
                target=destination,
                weight="length",
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return 0

        if len(path) < 2:
            return 0

        next_edge = (path[0], path[1])
        outgoing_edges = list(env.network.out_edges(current_node))
        for index, edge in enumerate(outgoing_edges, start=1):
            if edge == next_edge:
                return index
        return 0

    def _at_dqn_decision_point(self) -> bool:
        if not self._vehicle_is_at_node():
            return False

        env = self.base_env.env
        current_node = env.agent_positions[self.vehicle_agent]
        destination = env.vehicle_destinations.get(self.vehicle_agent)

        if env.step_type == "routing":
            return destination is None or current_node == destination

        return (
                env.step_type == "departing"
                and self.decision_mode == "routing_departing"
        )

    def _auto_vehicle_action_between_decisions(self) -> int:
        env = self.base_env.env
        destination = env.vehicle_destinations.get(self.vehicle_agent)

        hold_destination_action = None
        if destination is not None:
            hold_destination_action = self.node_to_index[destination] + 1

        return self._make_vehicle_action_for_current_phase(
            routing_action=None,
            hold_destination_action=hold_destination_action,
            auto_depart=self.decision_mode == "routing",
        )

    def _action_to_destination(self, action: int) -> Optional[Any]:
        if int(action) <= 0:
            return None
        index = int(action) - 1
        if 0 <= index < len(self.node_order):
            return self.node_order[index]
        return None

    def _destination_reached(self, target_destination: Optional[Any]) -> bool:
        if target_destination is None:
            return True
        current_node = self._position_to_node(
            self.base_env.env.agent_positions.get(self.vehicle_agent)
        )
        return current_node == target_destination

    def _render_auto_advance_frame(self) -> None:
        """
        Capture frames during wrapper-internal auto-advance when recording.

        Training environments use ``render_mode=None``, so this only affects
        explicit evaluation/video runs.
        """
        if self.auto_advance_callback is not None:
            self.auto_advance_callback(self, {})
        if self.base_env.render_mode != "human":
            return
        if not getattr(self.base_env.env, "_recording", False):
            return
        self.base_env.env.render()

    def _flatten_observation(self, obs: Dict[str, Any]) -> np.ndarray:
        """
        Flatten the project dict observation into a fixed DQN vector.
        """
        env = self.base_env.env
        n_nodes = len(self.node_order)
        step_type = obs.get("step_type", 0)
        step_type = one_hot(torch.tensor(step_type), 4)
        real_time = np.asarray(obs.get("real_time", [0.0]), dtype=np.float32).reshape(
            -1
        )
        vehicle_positions = np.asarray(
            obs.get("vehicle_positions", np.zeros((self.num_vehicles, 2))),
            dtype=np.float32,
        ).reshape(-1)
        vehicle_node_positions = torch.tensor(
            [
                int(self._position_to_node(
                    env.agent_positions.get(agent), edge_to_target=True
                ))
                for agent in env.vehicle_agents
            ]
        )
        human_node_positions = torch.tensor(
            [
                int(self._position_to_node(
                    env.agent_positions.get(agent), edge_to_target=True
                ))
                for agent in env.human_agents
            ]
        )
        vehicle_node_positions = one_hot(vehicle_node_positions, n_nodes).flatten()
        human_node_positions = one_hot(human_node_positions, n_nodes).flatten()
        human_positions = np.asarray(
            obs.get("human_positions", np.zeros((self.num_humans, 2))),
            dtype=np.float32,
        ).reshape(-1)
        current_node = self._position_to_node(
            env.agent_positions.get(self.vehicle_agent)
        )
        destination = env.vehicle_destinations.get(self.vehicle_agent)
        control_state = np.asarray(
            [
                (
                    one_hot(
                        torch.tensor(int(self._node_feature(current_node))), n_nodes
                    )
                    if current_node
                    else [0] * n_nodes
                ),
                (
                    one_hot(torch.tensor(int(self._node_feature(destination))), n_nodes)
                    if destination
                    else [0] * n_nodes
                ),
            ],
            dtype=np.float32,
        ).flatten()
        action_space = [self.action_space.n]
        human_aboard = np.asarray(
            [
                1.0 if env.human_aboard.get(human) == self.vehicle_agent else 0.0
                for human in self.base_env.human_agents[: self.num_humans]
            ],
            dtype=np.float32,
        )

        human_traveling = np.asarray(
            [
                1.0 if env.human_trip_states.get(human) == "traveling" else 0.0
                for human in self.base_env.human_agents[: self.num_humans]
            ],
            dtype=np.float32,
        )

        flat_obs = np.concatenate(
            [
                step_type,
                real_time[:1],
                vehicle_positions,
                vehicle_node_positions,
                human_positions,
                human_node_positions,
                control_state,
                action_space,
                human_aboard,
                human_traveling,
            ],
            dtype=np.float32,
        )
        return flat_obs.astype(np.float32, copy=False)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ):
        obs, info = self.base_env.reset(seed=seed, options=options)
        # Present DQN with an actual routing decision point after reset.
        guard = 0
        while not self._at_dqn_decision_point() and guard < 100:
            obs, _reward, terminated, truncated, info = self.base_env.step(
                np.asarray(
                    [self._auto_vehicle_action_between_decisions()], dtype=np.int64
                ),
                compute_reward=False,
            )
            guard += 1
            if terminated or truncated:
                break
        return self._format_observation(obs), self._add_action_mask_info(info)

    def _advance_with_service_reward(self, vehicle_action, decision_time):
        """Advance one internal phase and discount service to the decision start."""
        segment_start = float(self.base_env.env.real_time)
        segment_obs = (
            deepcopy(self.base_env.env._generate_observations())
            if self.reward_model is not None else None
        )
        result = self.base_env.step(vehicle_action, compute_reward=False)
        segment_end = float(self.base_env.env.real_time)
        segment_reward = 0.0
        if self.reward_model is not None and segment_end > segment_start:
            segment_reward = self.reward_model.service_reward(
                segment_obs, segment_start, segment_end
            )
            segment_reward *= self.reward_model.gamma ** (segment_start - decision_time)
        return result, float(segment_reward)

    def _decision_step_reward(
        self, obs: Dict[str, Any], decision_time: float, service_total: float
    ) -> float:
        """
        Compute reward between decision steps.
        """
        next_time = float(self.base_env.env.real_time)
        next_obs = self.base_env.env._generate_observations()
        if self.reward_model is not None:
            return float(service_total + self.reward_model.potential_reward(
                obs, next_obs, decision_time, next_time
            ))
        # Preserve the existing interface for custom unsplit reward functions.
        vehicle_rewards = self.base_env.reward_function(
            obs, next_obs, {}, decision_time, next_time
        )
        if not isinstance(vehicle_rewards, dict):
            return float(vehicle_rewards)
        return sum(
            float(vehicle_rewards.get(agent, 0.0))
            for agent in self.base_env.vehicle_agents
        )

    def step(self, action: int):
        decision_obs = deepcopy(self.base_env.env._generate_observations())
        decision_time = float(self.base_env.env.real_time)
        service_total = 0.0

        if self.use_action_masking:
            action = int(action)
            pre_step_mask = self.action_masks()
            action_was_valid = 0 <= action < self.action_space.n and bool(
                pre_step_mask[action]
            )
            underlying_action = self._masked_node_action_to_underlying_action(
                int(action)
            )
            boarding_debug_records = []
            result, segment_reward = self._advance_with_service_reward(
                np.asarray([underlying_action], dtype=np.int64),
                decision_time,
            )
            obs, _reward, terminated, truncated, info = result
            service_total += segment_reward
            if self.base_env.last_boarding_debug_records:
                boarding_debug_records.extend(self.base_env.last_boarding_debug_records)
            self._render_auto_advance_frame()

            guard = 1
            while (
                not (terminated or truncated)
                and not self._at_dqn_decision_point()
                and guard < 1000
            ):
                result, segment_reward = self._advance_with_service_reward(
                    np.asarray(
                        [self._auto_vehicle_action_between_decisions()], dtype=np.int64
                    ),
                    decision_time,
                )
                obs, _reward, terminated, truncated, info = result
                service_total += segment_reward
                if self.base_env.last_boarding_debug_records:
                    for record in self.base_env.last_boarding_debug_records:
                        enriched_record = dict(record)
                        enriched_record["dqn_underlying_step"] = guard + 1
                        boarding_debug_records.append(enriched_record)
                self._render_auto_advance_frame()
                guard += 1

            if guard >= 1000:
                truncated = True

            reward = self._decision_step_reward(decision_obs, decision_time, service_total)
            info = self._add_action_mask_info(info)
            info["reward"] = float(reward)
            info["dqn_decision_mode"] = self.decision_mode
            info["dqn_node_action"] = int(action)
            info["dqn_underlying_vehicle_action"] = int(underlying_action)
            info["dqn_underlying_steps"] = guard
            info["dqn_auto_advance_guard_hit"] = guard >= 1000
            info["dqn_action_was_valid"] = action_was_valid
            info["dqn_boarding_debug_records"] = boarding_debug_records
            return (
                self._format_observation(obs),
                reward,
                bool(terminated),
                bool(truncated),
                info,
            )

        routing_action: Optional[int] = int(action)
        target_destination = self._action_to_destination(routing_action)
        reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, Any] = {}
        obs: Dict[str, Any] = {}
        boarding_debug_records = []

        # Apply the DQN destination decision once, then automatically advance
        # until the chosen destination is reached at a routing decision point.
        # For action 0 (clear destination / pass), advance one full control
        # cycle and return at the next routing decision point.
        applied_dqn_routing_action = False
        guard = 0
        while guard < 1000:
            hold_destination_action = None
            if (
                applied_dqn_routing_action
                and target_destination is not None
                and not self._destination_reached(target_destination)
            ):
                hold_destination_action = int(action)

            vehicle_action = np.asarray(
                [
                    self._make_vehicle_action_for_current_phase(
                        routing_action,
                        hold_destination_action=hold_destination_action,
                    )
                ],
                dtype=np.int64,
            )
            result, segment_reward = self._advance_with_service_reward(
                vehicle_action, decision_time
            )
            obs, _reward, terminated, truncated, info = result
            service_total += segment_reward
            if self.base_env.last_boarding_debug_records:
                for record in self.base_env.last_boarding_debug_records:
                    enriched_record = dict(record)
                    enriched_record["dqn_underlying_step"] = guard + 1
                    enriched_record["dqn_target_destination"] = target_destination
                    boarding_debug_records.append(enriched_record)
            self._render_auto_advance_frame()
            guard += 1
            if routing_action is not None:
                applied_dqn_routing_action = True
            routing_action = None

            if terminated or truncated:
                break

            if self._at_dqn_decision_point() and applied_dqn_routing_action:
                if target_destination is None or self._destination_reached(
                    target_destination
                ):
                    break

        if guard >= 1000:
            truncated = True

        reward = self._decision_step_reward(decision_obs, decision_time, service_total)
        info = dict(info)
        info["reward"] = reward
        info["dqn_target_destination"] = target_destination
        info["dqn_underlying_steps"] = guard
        info["dqn_auto_advance_guard_hit"] = guard >= 1000
        info["dqn_boarding_debug_records"] = boarding_debug_records
        return (
            self._format_observation(obs),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def render(self):
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()

    @property
    def unwrapped(self):
        return self.base_env.unwrapped


def create_dqn_env(*args: Any, **kwargs: Any) -> DQNTransportWrapper:
    """
    Create a single-vehicle DQN-compatible environment.
    """
    return DQNTransportWrapper(*args, **kwargs)
