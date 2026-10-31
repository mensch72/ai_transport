"""
Human agent policies for AI Transport environment.

Provides abstract base class and concrete implementations for human decision-making.
"""

from abc import ABC, abstractmethod
import numpy as np
import networkx as nx
from typing import Dict, Any, Optional, Set, Tuple, List


def apply_wrong_vehicle_boarding(
    available_vehicles: Dict[int, str],
    best_vehicle_action: int,
    best_vehicle_id: str,
    wrong_vehicle_prob: float,
    rng: np.random.RandomState
) -> Tuple[int, Optional[str]]:
    """
    Apply probability of boarding wrong vehicle by mistake.
    With probability wrong_vehicle_prob, human boards a random vehicle instead of the best one.

    Args:
        available_vehicles: Dict mapping action_idx to vehicle_id
        best_vehicle_action: Action index of best vehicle
        best_vehicle_id: ID of best vehicle to board
        wrong_vehicle_prob: Probability of boarding wrong vehicle (0.0 to 1.0)
        rng: Random number generator instance

    Returns:
        Tuple of (action_idx, message)
        - action_idx: Action to take (best or wrong vehicle)
        - message: Explanation, or None if using best vehicle
    """
    # Board correct vehicle
    if wrong_vehicle_prob <= 0 or rng.random() >= wrong_vehicle_prob:
        return best_vehicle_action, None

    # Choose a different vehicle from available options.
    vehicle_actions = [action for action in available_vehicles.keys() if action != best_vehicle_action]
    if not vehicle_actions:
        return best_vehicle_action, None

    wrong_action = rng.choice(vehicle_actions)
    wrong_vehicle_id = available_vehicles[wrong_action]

    message = f"Mistakenly boarding {wrong_vehicle_id} instead of {best_vehicle_id}"
    return wrong_action, message


def apply_wrong_station_unboarding(
    current_node: int,
    planned_exit_node: Optional[int],
    target_nodes: Set[int],
    action_mapping: Dict[str, Any],
    action_space_size: int,
    wrong_station_prob: float,
    rng: np.random.RandomState
) -> Tuple[Optional[int], Optional[str]]:
    """
    Apply probability of unboarding at wrong station by mistake.
    With probability wrong_station_prob, human unboards at a random node instead of the planned exit node or target.

    Args:
        current_node: Current node ID
        planned_exit_node: Node human planned to exit at (or None)
        target_nodes: Set of target node IDs
        action_mapping: Action mapping dict
        action_space_size: Size of action space
        wrong_station_prob: Probability of unboarding at wrong station (0.0 to 1.0)
        rng: Random number generator instance

    Returns:
        Tuple of (action_idx or None, message or None)
        - action_idx: 0 (pass) if making a missed-exit mistake, 1 (unboard)
          if making a wrong-station mistake, None otherwise
        - message: Explanation if making mistake, None otherwise
    """
    if wrong_station_prob <= 0 or rng.random() >= wrong_station_prob:
        # Don't make mistake
        return None, None

    # Check if should unboard at planned exit
    should_unboard =planned_exit_node is not None and current_node == planned_exit_node
    if should_unboard:
        # Mistake type 1: miss the correct exit (stay onboard)
        message = f"Missed planned exit at node {current_node}, staying onboard"
        return 0, message  # continue

    # Make mistake: unboard at wrong station
    message = f"Mistakenly unboarding at node {current_node} (not planned exit)"
    return 1, message


def apply_suboptimal_walking(
    current_node: int,
    target_nodes: Set[int],
    action_mapping: Dict[str, Any],
    action_space_size: int,
    walking_edges: Dict[int, Tuple[int, int]],
    suboptimal_walk_prob: float,
    rng: np.random.RandomState,
    best_action: Optional[int] = None
) -> Tuple[Optional[int], Optional[str]]:
    """
    Apply probability of walking in suboptimal direction by mistake.
    With probability suboptimal_walk_prob, human chooses a random outgoing edge instead of the best edge toward target.

    Args:
        current_node: Current node ID
        target_nodes: Set of target node IDs
        action_mapping: Action mapping dict
        action_space_size: Size of action space
        walking_edges: Dict mapping action_idx to (source, target) edge tuple
        suboptimal_walk_prob: Probability of suboptimal walking (0.0 to 1.0)
        rng: Random number generator instance
        best_action: Best walking action to exclude from suboptimal candidates

    Returns:
        Tuple of (action_idx or None, message or None)
        - action_idx: Random action if making mistake, None otherwise
        - message: Explanation if making mistake, None otherwise
    """
    if suboptimal_walk_prob <= 0 or rng.random() >= suboptimal_walk_prob:
        # Don't make mistake
        return None, None

    # Get all outgoing edges from current node
    outgoing_actions = []
    outgoing_edges = []

    for action_idx in range(1, action_space_size):
        edge = walking_edges.get(action_idx)
        if edge and isinstance(edge, tuple) and edge[0] == current_node:
            if best_action is not None and action_idx == best_action:
                continue
            outgoing_actions.append(action_idx)
            outgoing_edges.append(edge)

    if not outgoing_actions:
        return None, None

    # Choose random edge instead of best one
    random_idx = rng.randint(0, len(outgoing_actions))
    random_action = outgoing_actions[random_idx]
    random_edge = outgoing_edges[random_idx]

    message = f"Walking in suboptimal direction via edge {random_edge}"
    return random_action, message



class HumanPolicy(ABC):
    """Abstract base class for human agent policies."""
    
    def __init__(self, agent_id: str, seed: Optional[int] = None):
        """
        Initialize human policy.
        
        Args:
            agent_id: The ID of the agent this policy controls
            seed: Random seed for reproducibility
        """
        self.agent_id = agent_id
        self.rng = np.random.RandomState(seed)
    
    @abstractmethod
    def get_action(self, observation: Dict[str, Any], action_space_size: int):
        """
        Get action for the current observation.
        
        Args:
            observation: Current observation for the agent
            action_space_size: Size of the action space
            
        Returns:
            Tuple of (action_index, justification_string)
        """
        pass
    
    @abstractmethod
    def reset(self):
        """Reset policy state (e.g., target destination)."""
        pass


class HeuristicRoutingHumanPolicy(HumanPolicy):
    """
    Heuristic policy where human uses vehicles to get closer to target nodes.
    
    The human:
    - Has a set of target nodes they want to reach (can be a single node or multiple)
    - At current node x, considers all vehicles v at x with announced destinations d_v
    - Computes shortest duration path (considering road length and speed) from x to d_v
    - Considers all nodes z on any of these paths
    - Finds z closest to target (in terms of walking time from z to target)
    - If z is closer to target than x, boards vehicle that reaches z fastest
    - If z is not closer, either waits (with probability p_wait) or walks toward target
    """
    
    def __init__(
        self,
        agent_id: str,
        network,
        target_nodes: Set[int],
        p_wait: float = 0.5,
        wrong_vehicle_prob: float = 0.0,
        wrong_station_prob: float = 0.0,
        suboptimal_walk_prob: float = 0.0,
        seed: Optional[int] = None
    ):
        """
        Initialize heuristic routing human policy.
        
        Args:
            agent_id: The ID of the agent this policy controls
            network: NetworkX graph with edge 'length' and 'speed' attributes
            target_nodes: Set of target node IDs the human wants to reach
            p_wait: Probability of waiting at node when no good vehicle available (0.0 to 1.0)
            seed: Random seed for reproducibility
        """
        super().__init__(agent_id, seed)
        self.network = network
        self.target_nodes = target_nodes
        self.p_wait = p_wait
        self.wrong_vehicle_prob = wrong_vehicle_prob
        self.wrong_station_prob = wrong_station_prob
        self.suboptimal_walk_prob = suboptimal_walk_prob
        
        # Track previous node for intelligent unboarding
        self.previous_node = None
        # Track the planned exit node (the best_z chosen when boarding)
        self.planned_exit_node = None
        
        # Create duration graph for computing shortest duration paths (for vehicles)
        # Duration = length / speed
        self.duration_graph = nx.DiGraph()
        for u, v, data in network.edges(data=True):
            length = data.get('length', 1.0)
            speed = data.get('speed', 1.0)
            duration = length / speed if speed > 0 else float('inf')
            self.duration_graph.add_edge(u, v, weight=duration)
        self.unboarded_vehicle = None
    
    def _normalize_node_id(self, node):
        """
        Normalize a node ID to ensure it's hashable and compatible with NetworkX.
        Converts numpy types to Python types.
        
        Args:
            node: Node ID (maybe numpy type or Python type)
            
        Returns:
            Normalized node ID
        """
        if hasattr(node, 'item'):  # numpy scalar
            return node.item()
        return node
    
    def _compute_shortest_duration_path(self, source: int, target: int) -> Optional[List[int]]:
        """
        Compute shortest duration path from source to target.
        
        Args:
            source: Source node ID
            target: Target node ID
            
        Returns:
            List of nodes in path, or None if no path exists
        """
        if source == target:
            return [source]
        
        try:
            path = nx.shortest_path(self.duration_graph, source, target, weight='weight')
            return path
        except nx.NetworkXNoPath:
            return None
    
    def _compute_path_duration(self, path: List[int]) -> float:
        """
        Compute total duration of a path.
        
        Args:
            path: List of nodes in path
            
        Returns:
            Total duration in time units
        """
        if not path or len(path) < 2:
            return 0.0
        
        total_duration = 0.0
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if self.duration_graph.has_edge(u, v):
                total_duration += self.duration_graph[u][v]['weight']
            else:
                return float('inf')
        
        return total_duration
    
    def _compute_walking_time_to_target(self, node, walking_speed: float) -> float:
        """
        Compute the shortest walking time from node to any target node.
        
        Uses actual road network with walking speed (not vehicle speeds).
        
        Args:
            node: Node ID
            walking_speed: Human's walking speed
            
        Returns:
            Minimum walking time to reach any target node
        """
        # Normalize node ID
        node = self._normalize_node_id(node)
        
        if node in self.target_nodes:
            return 0.0
        
        if walking_speed <= 0:
            return float('inf')
        
        min_time = float('inf')
        
        for target in self.target_nodes:
            # Normalize target ID
            target = self._normalize_node_id(target)
            
            # Compute the shortest path based on edge lengths (not vehicle travel times)
            try:
                path = nx.shortest_path(self.network, node, target, weight='length')
                
                # Validate path is a list
                if not isinstance(path, list):
                    continue
                if len(path) < 2:
                    continue
                
                # Compute walking time: sum of (edge_length / walking_speed)
                walking_time = 0.0
                for i in range(len(path) - 1):
                    try:
                        u = path[i]
                        v = path[i + 1]
                    except (IndexError, KeyError, TypeError):
                        # Skip if we can't access path elements
                        break
                    
                    # Normalize node IDs - handle various types
                    if isinstance(u, (list, tuple, dict)):
                        # Skip if u is a complex type (shouldn't happen but be defensive)
                        continue
                    if isinstance(v, (list, tuple, dict)):
                        # Skip if v is a complex type (shouldn't happen but be defensive)
                        continue
                    
                    u = self._normalize_node_id(u)
                    v = self._normalize_node_id(v)
                    
                    if self.network.has_edge(u, v):
                        edge_length = self.network[u][v].get('length', 1.0)
                        walking_time += edge_length / walking_speed
                
                min_time = min(min_time, walking_time)
            except nx.NetworkXNoPath:
                continue
            except (TypeError, ValueError, KeyError, IndexError) :
                # Handle any type conversion or access errors
                continue
        
        return min_time
    
    def _get_nodes_on_path(self, path: Optional[List[int]]) -> Set[int]:
        """
        Get all nodes on a path.
        
        Args:
            path: List of nodes in path, or None
            
        Returns:
            Set of node IDs on the path
        """
        if path is None:
            return set()
        return set(path)
    
    def get_action(self, observation: Dict[str, Any], action_space_size: int):
        """
        Get action based on heuristic routing strategy.
        
        For boarding: board vehicle that gets human closest to target fastest
        For departing: walk toward target if no good vehicle, or wait
        Otherwise: pass
        
        Args:
            observation: Current observation containing step_type, agent_positions, etc.
            action_space_size: Size of the action space
            
        Returns:
            Tuple of (action_index, justification_string)
        """
        step_type = observation.get('step_type', 'departing')
        
        if step_type == 'boarding':
            return self._get_boarding_action(observation, action_space_size)
        elif step_type == 'departing':
            return self._get_departing_action(observation, action_space_size)
        elif step_type == 'unboarding':
            return self._get_unboarding_action(observation, action_space_size)
        else:
            # Routing or on edge - pass
            if step_type == 'routing':
                return 0, "Passing (no action in routing step)"
            else:
                return 0, "Passing"
    
    def _get_boarding_action(self, observation: Dict, action_space_size: int) -> Tuple[int, str]:
        """
        Decide which vehicle to board (if any) based on heuristic.
        
        The human:
        1. Finds all vehicles at current node with announced destinations
        2. Computes shortest duration paths from current node to vehicle destinations
        3. Collects all nodes Z on any of these paths
        4. Finds Z closest to target (in walking time)
        5. If Z is closer than current position, boards vehicle that reaches Z fastest
        6. Otherwise passes
        """
        if action_space_size <= 1:
            return 0, "Passing (no vehicles available)"
        
        # Get current position (must be a node for boarding step)
        # Handle both 'full' and 'local' observation scenarios
        my_position = observation.get('my_position')
        if my_position is None:
            # Full observation scenario - extract from agent_positions
            agent_positions = observation.get('agent_positions', {})
            my_position = agent_positions.get(self.agent_id)
        
        if isinstance(my_position, tuple):
            return 0, "Passing (not at node)"
        
        if my_position is None:
            return 0, "Passing (position unknown)"
        
        current_node = my_position
        
        # Get agent attributes to find walking speed
        agent_attributes = observation.get('agent_attributes', {})
        my_attributes = agent_attributes.get(self.agent_id, {})
        walking_speed = my_attributes.get('speed', 1.0)
        
        # Get vehicle destinations
        vehicle_destinations = observation.get('vehicle_destinations', {})
        action_mapping = observation.get('action_mapping', {})
        details = action_mapping.get('details', {})
        
        # Compute walking distance from current node to target
        current_to_target_time = self._compute_walking_time_to_target(current_node, walking_speed)
        
        # Find all vehicles at current node and collect nodes on their paths
        vehicle_info = []  # List of (vehicle_id, destination, path, nodes_on_path, action_idx)
        all_candidate_nodes = set() # Set of all nodes on paths to vehicle destinations
        available_vehicles = {}  # record available vehicles
        
        for action_idx in range(1, action_space_size):
            vehicle_id = details.get(action_idx) #action_space_size=number of available vehicles (including pass)
            if vehicle_id:
                destination = vehicle_destinations.get(vehicle_id) #where the vehicle is going (if announced)
                if destination is not None:
                    # Compute shortest duration path for this vehicle
                    available_vehicles[action_idx] = vehicle_id
                    path = self._compute_shortest_duration_path(current_node, destination)
                    if path and isinstance(path, list):  # Validate path is a list
                        nodes_on_path = self._get_nodes_on_path(path)
                        vehicle_info.append((vehicle_id, destination, path, nodes_on_path, action_idx))
                        all_candidate_nodes.update(nodes_on_path)
        
        if not all_candidate_nodes:
            return 0, "Passing (no vehicles with destinations)"
        
        # Find node Z in all_candidate_nodes that is closest to target (in walking time)
        best_z = None
        best_z_to_target_time = float('inf')
        
        for z in all_candidate_nodes:
            z_to_target_time = self._compute_walking_time_to_target(z, walking_speed)
            if z_to_target_time < best_z_to_target_time:
                best_z_to_target_time = z_to_target_time
                best_z = z
        
        # Check if best_z is closer to target than current node
        if best_z is None or best_z_to_target_time >= current_to_target_time:
            return 0, f"Passing (no node on vehicle paths closer to target than current position)"
        
        # Find vehicle that reaches best_z fastest
        best_vehicle_id = None
        best_vehicle_action = None
        best_time_to_z = float('inf')
        vehicle_exit_plans = {}
        
        for vehicle_id, destination, path, nodes_on_path, action_idx in vehicle_info:
            if self.unboarded_vehicle == vehicle_id:
                self.unboarded_vehicle = None
                continue
            if best_z in nodes_on_path:
                # Find time for vehicle to reach best_z
                # Get partial path from current_node to best_z
                try:
                    # Validate path is a list before using .index()
                    if not isinstance(path, list):
                        continue
                        
                    z_index = path.index(best_z)
                    partial_path = path[:z_index + 1]
                    time_to_z = self._compute_path_duration(partial_path)
                    
                    if time_to_z < best_time_to_z:
                        best_time_to_z = time_to_z
                        best_vehicle_id = vehicle_id
                        best_vehicle_action = action_idx
                    vehicle_exit_plans[action_idx] = {
                        'vehicle_id': vehicle_id,
                        'best_z': best_z,
                        'time_to_z': time_to_z,
                    }
                except (ValueError, IndexError, AttributeError):
                    continue

        if best_vehicle_action is None:
            return 0, "Passing (no suitable vehicle found)"

        # apply wrong vehicle boarding
        final_action, wrong_msg = apply_wrong_vehicle_boarding(
                available_vehicles=available_vehicles,
                best_vehicle_action=best_vehicle_action,
                best_vehicle_id=best_vehicle_id,
                wrong_vehicle_prob=self.wrong_vehicle_prob,
                rng=self.rng
            )

        final_plan = vehicle_exit_plans.get(final_action)
        if final_plan is None:
            return 0, "Passing (selected vehicle has no reachable exit plan)"

        self.planned_exit_node = final_plan['best_z']
        if wrong_msg:
            return final_action, wrong_msg

        return final_action, (
            f"Boarding {final_plan['vehicle_id']} to reach node {final_plan['best_z']} "
            f"(closer to target, ETA {final_plan['time_to_z']:.1f})"
        )

    def _get_departing_action(self, observation: Dict, action_space_size: int) -> Tuple[int, str]:
        """
        Decide whether to walk toward target or wait for vehicles.
        
        If no good vehicles were available at boarding step, the human either:
        - Waits at current node (with probability p_wait)
        - Walks toward target on shortest walking path (with probability 1 - p_wait)
        """
        # Get current position - handle both observation scenarios
        my_position = observation.get('my_position')
        if my_position is None:
            # Full observation scenario - extract from agent_positions
            agent_positions = observation.get('agent_positions', {})
            my_position = agent_positions.get(self.agent_id)
        
        if isinstance(my_position, tuple):
            return 0, "Passing (already on edge)"
        
        if my_position is None:
            return 0, "Passing (position unknown)"
        
        current_node = my_position
        
        # Check if already at target
        if current_node in self.target_nodes:
            return 0, f"Passing (already at target node {current_node})"
        
        if action_space_size <= 1:
            return 0, "Passing (no edges available)"
        
        # Decide whether to wait or walk
        if self.rng.random() < self.p_wait:
            return 0, f"Waiting at node {current_node} for vehicles (p_wait={self.p_wait})"
        
        # Walk toward target - find next node on shortest path to any target
        action_mapping = observation.get('action_mapping', {})
        details = action_mapping.get('details', {})
        
        # Get agent attributes to find walking speed
        agent_attributes = observation.get('agent_attributes', {})
        my_attributes = agent_attributes.get(self.agent_id, {})
        walking_speed = my_attributes.get('speed', 1.0)
        
        # Find best next node (closest to any target in walking time)
        best_action = 0
        best_edge = None
        best_walking_time = float('inf')
        
        for action_idx in range(1, action_space_size):
            edge = details.get(action_idx)
            if edge and isinstance(edge, tuple):
                next_node = edge[1]
                walking_time = self._compute_walking_time_to_target(next_node, walking_speed)
                if walking_time < best_walking_time:
                    best_walking_time = walking_time
                    best_action = action_idx
                    best_edge = edge
        

        if best_action == 0:
            return 0, "Passing (no edge toward target)"

        # apply suboptimal walking
        subopt_action, subopt_msg = apply_suboptimal_walking(
            current_node=current_node,
            target_nodes=self.target_nodes,
            action_mapping=action_mapping,
            action_space_size=action_space_size,
            walking_edges=details,
            suboptimal_walk_prob=self.suboptimal_walk_prob,
            rng=self.rng,
            best_action=best_action
        )
        if subopt_msg:
            return subopt_action, subopt_msg

        return best_action, f"Walking toward target via edge {best_edge}"
    
    def _get_unboarding_action(self, observation: Dict, action_space_size: int) -> Tuple[int, str]:
        """
        Decide whether to unboard from vehicle.
        
        Intelligent unboarding happens when:
        1. Arrived at target node
        2. Arrived at the planned exit node (the one chosen when boarding)
        3. Vehicle goes wrong direction (distance to target increases)
        4. A better vehicle is available at current node
        
        Args:
            observation: Current observation
            action_space_size: Size of action space
            
        Returns:
            Tuple of (action_index, justification_string)
        """
        if action_space_size <= 1:
            return 0, "Passing (not aboard vehicle)"
        
        # Get current position - handle both observation scenarios
        my_position = observation.get('my_position')
        if my_position is None:
            # Full observation scenario - extract from agent_positions
            agent_positions = observation.get('agent_positions', {})
            my_position = agent_positions.get(self.agent_id)
        
        # Only unboard at nodes, not on edges
        if isinstance(my_position, tuple):
            return 0, "Passing (on edge)"
        
        if my_position is None:
            return 0, "Passing (position unknown)"
        
        current_node = my_position
        
        # Check if aboard a vehicle
        human_aboard = observation.get('human_aboard', {})
        aboard_vehicle = human_aboard.get(self.agent_id)
        
        if not aboard_vehicle:
            return 0, "Passing (not aboard vehicle)"
        
        # Get agent attributes to find walking speed
        agent_attributes = observation.get('agent_attributes', {})
        my_attributes = agent_attributes.get(self.agent_id, {})
        walking_speed = my_attributes.get('speed', 1.0)
        
        # Compute walking distance from current node to target
        current_to_target = self._compute_walking_time_to_target(current_node, walking_speed)
        
        # CASE 1: If we're at the target, definitely unboard
        if current_node in self.target_nodes:
            self.previous_node = current_node
            self.planned_exit_node = None
            return 1, f"Unboarding (arrived at target node {current_node})"
        
        # CASE 2: If we're at the planned exit node, unboard
        if self.planned_exit_node is not None and current_node == self.planned_exit_node:
            #  apply wrong station unboarding
            wrong_station_action, wrong_station_msg = apply_wrong_station_unboarding(
                current_node=current_node,
                planned_exit_node=self.planned_exit_node,
                target_nodes=self.target_nodes,
                action_mapping=observation.get('action_mapping', {}),
                action_space_size=action_space_size,
                wrong_station_prob=self.wrong_station_prob,
                rng=self.rng
            )
            if wrong_station_action is not None:
                self.previous_node = current_node
                return wrong_station_action, wrong_station_msg

            self.previous_node = current_node
            self.planned_exit_node = None
            return 1, f"Unboarding (arrived at planned exit node {current_node})"
        
        # CASE 3: Check if there's a better vehicle available at current node
        # This should be checked BEFORE wrong direction, so humans can switch vehicles
        vehicle_destinations = observation.get('vehicle_destinations', {})
        action_mapping = observation.get('action_mapping', {})
        details = action_mapping.get('details', {})
        
        # Get current vehicle's destination
        current_vehicle_dest = vehicle_destinations.get(aboard_vehicle)
        
        # Find all vehicles at current node (excluding the one we're on)
        for action_idx in range(1, action_space_size):
            vehicle_id = details.get(action_idx)
            if vehicle_id and vehicle_id != aboard_vehicle:
                destination = vehicle_destinations.get(vehicle_id)
                if destination is not None:
                    # Compute path for this alternative vehicle
                    path = self._compute_shortest_duration_path(current_node, destination)
                    if path and isinstance(path, list):
                        nodes_on_path = self._get_nodes_on_path(path)
                        
                        # Find the best node on this vehicle's path
                        best_z_on_alt = None
                        best_z_distance = float('inf')
                        
                        for z in nodes_on_path:
                            z_to_target = self._compute_walking_time_to_target(z, walking_speed)
                            if z_to_target < best_z_distance:
                                best_z_distance = z_to_target
                                best_z_on_alt = z
                        
                        # Compare with our current situation
                        # If the alternative vehicle gets us closer to target
                        if best_z_on_alt is not None and best_z_distance < current_to_target:
                            # This vehicle is better! Unboard to switch
                            self.previous_node = current_node
                            self.planned_exit_node = None
                            return 1, f"Unboarding (better vehicle {vehicle_id} available, can reach node {best_z_on_alt} closer to target)"
        
        # CASE 4: Check if vehicle is going wrong direction
        if self.previous_node is not None:
            vehicle_path = self._compute_shortest_duration_path(current_node, current_vehicle_dest)
            if vehicle_path and isinstance(vehicle_path, list) and len(vehicle_path) >= 2:
                if vehicle_path[1] == self.previous_node:
                    self.previous_node = current_node
                    self.unboarded_vehicle = aboard_vehicle
                    return 1, f"Going back to previous_node"

            # Compute walking distance from previous node to target
            previous_to_target = self._compute_walking_time_to_target(self.previous_node, walking_speed)
            
            # If current distance is larger than previous, vehicle is going wrong direction
            if current_to_target > previous_to_target:
                self.previous_node = current_node
                self.planned_exit_node = None
                return 1, f"Unboarding (vehicle going wrong direction: distance increased from {previous_to_target:.1f} to {current_to_target:.1f})"
        
        # Update previous node and stay on vehicle
        self.previous_node = current_node
        return 0, f"Staying aboard (moving toward target, distance: {current_to_target:.1f})"
    
    def reset(self):
        """Reset policy state."""
        self.previous_node = None
        self.planned_exit_node = None
        self.unboarded_vehicle = None

    def set_target(self, target_node: int):
        """Set the destination for a new trip."""
        self.reset()
        self.target_nodes = {target_node}