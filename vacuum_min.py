# Ethan Davison
# CSCI 446 Fall 2026
# Programming Assignment #1
# I declare that I am the author of this work, take full responsibility for it, and have disclosed any material external assistance.
# AI was consulted for the syntax for specific set related grammars (frozenset, discard, etc), deque grammars (deque, popleft, etc.), and a brainstorming list of possible test case ideas.
"""
================================================================================
BFS FOR VACUUM CLEANER — QUICK START GUIDE
================================================================================

Description of Implementation

1. Define Classes:
   - Percept: Represents the agent's perception of the environment.
   - Action: Represents the action taken by the agent.
   - Sensor: Abstract base class for sensors.
   - FullSensor: A sensor that can see the entire environment.
   - Agent: Abstract base class for agents.
   - RandomAgent: An agent that chooses actions randomly.
   - SearchNode: Represents a node in the search tree.
   - VacuumSearchProblem: Defines the search problem.
   - BFSAgent: An agent that uses Breadth-First Search to plan actions.

2. Implement Methods:
   - Percept Class:
     - __init__: Initializes the percept with position, status, bump, and visible cells.
     - __repr__: Returns a string representation of the percept.
   - Action Class:
     - VALID_MOVES: A set of valid moves.
     - __init__: Initializes the action with a clean flag and move.
     - __repr__: Returns a string representation of the action.
   - Sensor Class:
     - Abstract method read that must be implemented by subclasses.
   - FullSensor Class:
     - Implements the read method to return a percept with the full state of the environment.
   - Agent Class:
     - Abstract method decide that must be implemented by subclasses.
   - RandomAgent Class:
     - Implements the decide method to choose a random action.
   - SearchNode Class:
     - __init__: Initializes the search node with state, parent, action, and path cost.
     - get_path: Returns the path from the root to the current node.
   - VacuumSearchProblem Class:
     - __init__: Initializes the search problem with initial position, dirty cells, and grid size.
     - is_goal: Checks if the current state is the goal state.
     - get_actions: Returns a list of possible actions from the current state.
     - transition_model: Returns the next state after taking an action.
   - BFSAgent Class:
     - Implements the _compute_plan method to compute the plan using BFS.
     - Implements the decide method to use the computed plan to decide the next action.

3. Test the Implementation:
   - Create an instance of VacuumSearchProblem with the initial state.
   - Use an instance of BFSAgent to compute the plan and verify that it correctly solves the problem.
   - Compare the results with RandomAgent to see the difference in performance.

Example Usage

# Create an instance of VacuumSearchProblem
initial_position = (0, 0)
dirty_cells = {(1, 1), (2, 2)}
problem = VacuumSearchProblem(initial_position, dirty_cells)

# Create an instance of BFSAgent
bfs_agent = BFSAgent()

# Compute the plan
plan = bfs_agent._compute_plan(problem)
print("Plan:", plan)

# Decide the next action
percept = FullSensor().read(problem)  # Assuming problem has a method to simulate the environment
action = bfs_agent.decide(percept)
print("Action:", action)

"""

from abc import ABC, abstractmethod
from collections import deque
from typing import List, Tuple, Set, Dict, Any, FrozenSet, Optional
import random

# Type aliases
Position = Tuple[int, int]
SearchState = Tuple[Position, FrozenSet[Position]]

# ==============================================================================
# 1. INTERFACE DEFINITIONS (DO NOT MODIFY)
# ==============================================================================

class Percept:
    def __init__(self, position: Position, status: str, bump: Optional[bool] = None, visible_cells: Optional[Dict[Position, str]] = None):
        self.position = position
        self.status = status
        self.bump = bump
        self.visible_cells = visible_cells

    def __repr__(self) -> str:
        return f"Percept(pos={self.position}, status={self.status}, dirty_count={sum(1 for s in self.visible_cells.values() if s == 'Dirty') if self.visible_cells else 0})"


class Action:
    VALID_MOVES = {"Up", "Down", "Left", "Right", "NoOp", "Suck"}

    def __init__(self, clean: bool, move: str):
        if move not in self.VALID_MOVES:
            raise ValueError(f"Invalid move: '{move}'")
        self.clean = clean
        self.move = move

    def __repr__(self) -> str:
        return f"Action(clean={self.clean}, move={self.move})"


class Sensor(ABC):
    @abstractmethod
    def read(self, env: 'Any') -> Percept:
        pass


class FullSensor(Sensor):
    def read(self, env: 'Any') -> Percept:
        return Percept(
            position=env.agent_position(),
            status=env.cell_status(env.agent_position()),
            visible_cells=env.all_cells()
        )


class Agent(ABC):
    def __init__(self, sensor: Sensor):
        self.sensor = sensor

    @abstractmethod
    def decide(self, percept: Percept) -> Action:
        pass


class RandomAgent(Agent):
    def __init__(self):
        super().__init__(sensor=FullSensor())

    def decide(self, percept: Percept) -> Action:
        clean = (percept.status == "Dirty")
        available_moves = Action.VALID_MOVES if clean else Action.VALID_MOVES - {"Suck"}
        move = random.choice(list(available_moves))
        return Action(clean=clean, move=move)


# ==============================================================================
# 2. STUDENT IMPLEMENTATION SECTION
# ==============================================================================

class SearchNode:
    """Represents a node in the search tree."""
    def __init__(self, state: SearchState, parent: Optional['SearchNode'] = None, action: Optional[str] = None, path_cost: int = 0):
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost

    def get_path(self) -> List[str]:
        """Reconstructs the action path from the root to this node."""
        path: List[str] = []
        node = self
        while node.parent is not None:
            # Each non-root node records the action that led to it.
            if node.action is not None:
                path.append(node.action)
            node = node.parent
        path.reverse()
        return path


class VacuumSearchProblem:
    """Defines the state space and rules for the Vacuum Cleaner environment."""
    def __init__(self, initial_position: Position, dirty_cells: Set[Position], grid_size: int = 5):
        self.grid_size = grid_size
        self.initial: SearchState = (initial_position, frozenset(dirty_cells))

    def is_goal(self, state: SearchState) -> bool:
        """Returns True if the given state satisfies the goal condition."""
        if len(state[1]) == 0:
            return True

    def get_actions(self, state: SearchState) -> List[str]:
        """Returns valid actions from the given state without stepping out of grid bounds."""
        (x, y), dirty_cells = state
        actions = []
        if (x, y) in dirty_cells:
            actions.append("Suck")
        if y > 0:
            actions.append("Up")
        if y < self.grid_size - 1:
            actions.append("Down")
        if x > 0:
            actions.append("Left")
        if x < self.grid_size - 1:
            actions.append("Right")
        return actions

    def transition_model(self, state: SearchState, action: str) -> SearchState:
        """Applies an action to a state and returns the resulting next state."""
        (x, y), dirty_cells = state
        dirty = set(dirty_cells)
        if action == "Suck":
            dirty.discard((x, y))
        elif action == "Up":
            y -= 1
        elif action == "Down":
            y += 1
        elif action == "Left":
            x -= 1
        elif action == "Right":
            x += 1
        else:
            raise ValueError(f"Invalid action: {action!r}")

        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            raise ValueError(f"Action {action!r} moves outside the grid")
        return ((x, y), frozenset(dirty))


class BFSAgent(Agent):
    """An agent that uses Breadth-First Search to find the optimal plan."""
    def __init__(self):
        super().__init__(sensor=FullSensor())

    def _compute_plan(self, problem: VacuumSearchProblem) -> List[str]:
        """Performs Breadth-First Search on the problem and returns a list of action strings."""
        root = SearchNode(problem.initial)
        if problem.is_goal(root.state):
            return []

        frontier = deque([root])
        reached = {root.state}
        while frontier:
            node = frontier.popleft()
            for action in problem.get_actions(node.state):
                next_state = problem.transition_model(node.state, action)
                if next_state in reached:
                    continue
                child = SearchNode(next_state, node, action, node.path_cost + 1)
                if problem.is_goal(next_state):
                    return child.get_path()
                reached.add(next_state)
                frontier.append(child)
        return []

    def decide(self, percept: Percept) -> Action:
        """Parses the percept, computes a search plan, and returns the next immediate Action."""
        if percept.visible_cells is None:
            raise ValueError("BFSAgent requires a percept with visible_cells")
        dirty_cells = {i for i, j in percept.visible_cells.items() if j == "Dirty"}
        if percept.visible_cells:
            grid_size = max(max(x, y) for x, y in percept.visible_cells) + 1
        else:
            grid_size = 1
        problem = VacuumSearchProblem(percept.position, dirty_cells, grid_size)
        plan = self._compute_plan(problem)
        if not plan:
            return Action(clean=False, move="NoOp")
        next_action = plan[0]
        return Action(clean=(next_action == "Suck"), move=next_action)


# ==============================================================================
# 3. VERIFICATION & TESTING ENVIRONMENT
# ==============================================================================

class MockEnvironment:
    """Simple grid environment for testing."""
    def __init__(self, agent_pos: Position, dirty_cells: Set[Position], grid_size: int = 5):
        self.pos = agent_pos
        self.dirty = set(dirty_cells)
        self.size = grid_size

    def agent_position(self) -> Position:
        return self.pos

    def cell_status(self, pos: Position) -> str:
        return "Dirty" if pos in self.dirty else "Clean"

    def all_cells(self) -> Dict[Position, str]:
        return {(c, r): "Dirty" if (c, r) in self.dirty else "Clean" 
                for c in range(self.size) for r in range(self.size)}


if __name__ == "__main__":
    initial_pos = (0, 0)
    dirty_set = {(1, 1), (2, 2)}

    # TESTING STUFF FROM HERE ON:
    
    print("Testing Vacuum Search Problem Formulation...")
    
    # A clean environment is already at the goal and needs no action
    clean_problem = VacuumSearchProblem((0, 0), set(), grid_size=3)
        # Check if the grid is properly clean
    assert clean_problem.is_goal(clean_problem.initial)
        # Check if the BFS agent has no plan (due to clean state)
    assert BFSAgent()._compute_plan(clean_problem) == []
        # Check if the BFS agent doesn't want to move
    clean_percept = FullSensor().read(MockEnvironment((0, 0), set(), grid_size=3))
    assert BFSAgent().decide(clean_percept).move == "NoOp"

    # A dirty starting cell should be cleaned immediately
    start_dirty = VacuumSearchProblem((1, 1), {(1, 1)}, grid_size=3)
        # Check if the desired action is to clean the dirty cell
    assert start_dirty.get_actions(start_dirty.initial)[0] == "Suck"
        # Check if the state of the vacuum is the cell with no movement options
    cleaned_state = start_dirty.transition_model(start_dirty.initial, "Suck")
    assert cleaned_state == ((1, 1), frozenset())
        # Check if the BFS agent plans to clean the dirty tile
    assert BFSAgent()._compute_plan(start_dirty) == ["Suck"]

    # Movement and cleaning should produce a valid plan for a nearby dirty cell
    nearby_problem = VacuumSearchProblem((0, 0), {(1, 0)}, grid_size=3)
        # Check if the BFS plans to move first and then clean
    nearby_plan = BFSAgent()._compute_plan(nearby_problem)
    assert nearby_plan == ["Right", "Suck"]
        # Check if the plan follows successfully to the final cell
    state = nearby_problem.initial
    for action in nearby_plan:
        state = nearby_problem.transition_model(state, action)
    assert nearby_problem.is_goal(state)

    # The search should clean all dirty cells in the multi-cell example
    multi_problem = VacuumSearchProblem((0, 0), dirty_set, grid_size=5)
        # Check if the plan follows sccessfully to the final cell
    multi_plan = BFSAgent()._compute_plan(multi_problem)
    state = multi_problem.initial
    for action in multi_plan:
        state = multi_problem.transition_model(state, action)
    assert multi_problem.is_goal(state)
        # Check if the plan matches the count of dirty tiles (all Suck actions) and all movements
    assert len(multi_plan) == len(set(dirty_set)) + sum(
        1 for action in multi_plan if action in {"Up", "Down", "Left", "Right"}
    )

    # Check path reconstruction and movement availability at grid edges
    root = SearchNode(((0, 0), frozenset()))
    child = SearchNode(((1, 0), frozenset()), root, "Right", 1)
    grandchild = SearchNode(((1, 1), frozenset()), child, "Down", 2)
        # Check if the above specified path is correctly gotten
    assert grandchild.get_path() == ["Right", "Down"]
        # Check if the actions at the top left corner (0, 0) are correct
    corner_actions = VacuumSearchProblem((0, 0), set(), 3).get_actions(((0, 0), frozenset()))
    assert set(corner_actions) == {"Down", "Right"}
        # Check if the actions at the top edge (1, 0) are correct
    edge_actions = VacuumSearchProblem((1, 0), set(), 3).get_actions(((1, 0), frozenset()))
    assert set(edge_actions) == {"Down", "Left", "Right"}

    # Invalid actions and moves beyond a boundary should be rejected
        # Try to move with an invalid action
    try:
        clean_problem.transition_model(clean_problem.initial, "Fly")
        raise AssertionError("An invalid action should raise ValueError")
    except ValueError:
        pass
        # Try to move off the edge (from (0, 0) upwards to (0, -1))
    try:
        clean_problem.transition_model(clean_problem.initial, "Up")
        raise AssertionError("A move outside the grid should raise ValueError")
    except ValueError:
        pass

    # Repeated decisions should clean each cell while keeping the agent in bounds
    env = MockEnvironment((0, 0), {(1, 0), (1, 1)}, grid_size=3)
    sensor = FullSensor()
    agent = BFSAgent()
    for _ in range(20):
        action = agent.decide(sensor.read(env))
        if action.move == "NoOp":
            break
        if action.move == "Suck":
            env.dirty.discard(env.pos)
        elif action.move == "Up":
            env.pos = (env.pos[0], env.pos[1] - 1)
        elif action.move == "Down":
            env.pos = (env.pos[0], env.pos[1] + 1)
        elif action.move == "Left":
            env.pos = (env.pos[0] - 1, env.pos[1])
        elif action.move == "Right":
            env.pos = (env.pos[0] + 1, env.pos[1])
        # Check if the dirty tiles got cleaned
    assert not env.dirty
        # Check if the agent stayed in bounds
    assert 0 <= env.pos[0] < env.size and 0 <= env.pos[1] < env.size

    # Missing visible-cell data should throw an error, and an empty map represents a clean 1x1 grid
        # Try to make an agent decide with bad visible cells data given
    try:
        agent.decide(Percept((0, 0), "Clean", visible_cells=None))
        raise AssertionError("A percept without visible_cells should raise ValueError")
    except ValueError:
        pass
        # Check if the agent stays put when there are no visible cells
    assert agent.decide(Percept((0, 0), "Clean", visible_cells={})).move == "NoOp"

    print("All vacuum cleaner checks passed.")