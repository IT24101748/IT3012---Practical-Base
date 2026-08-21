import random
from collections import deque
import heapq
import itertools


class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        # If standing directly on food, or just wander / move towards coordinates
        pos = percept['agent_pos']
        # Simple heuristic or fallback random sweep
        return random.choice(self.actions_pool)


class SearchAgent:
    """
    Step 1.2 / 1.3 - Goal-Based Planning Agent.

    Instead of reacting one cell at a time, this agent forms a *complete* plan
    (a sequence of actions) using an uninformed search algorithm, then executes
    that plan one step per call until it's exhausted, at which point it re-plans
    towards the next nearest food pellet.

    Position tracking: get_percept() doesn't expose the agent's live (x, y), so we
    track it ourselves via dead reckoning. This is safe here (unlike a naive
    reflex agent) because the percept already hands us the FULL 'walls' set, so
    we only ever plan through cells we know are open - our predicted position
    can never desync from the environment's real position.
    """

    # action name -> (dx, dy)
    OFFSETS = {'Up': (0, 1), 'Down': (0, -1), 'Left': (-1, 0), 'Right': (1, 0)}

    def __init__(self):
        self.plan = []
        self.active_algo = 'BFS'  # 'BFS', 'DFS', or 'UCS'

        # Internal state (transition model)
        self.x, self.y = 0, 0
        self.last_action = None

        # World knowledge, refreshed each percept (grid/walls are static, so
        # this is cheap - it just keeps the agent self-contained)
        self.grid_w, self.grid_h = None, None
        self.walls = set()

    # ------------------------------------------------------------------
    # Internal state update
    # ------------------------------------------------------------------
    def _update_position(self):
        """Predict where the last action actually left us, mirroring the
        environment's own clamping + wall-collision rules exactly."""
        if self.last_action not in self.OFFSETS:
            return
        dx, dy = self.OFFSETS[self.last_action]
        nx = max(0, min(self.grid_w - 1, self.x + dx))
        ny = max(0, min(self.grid_h - 1, self.y + dy))
        if (nx, ny) not in self.walls:
            self.x, self.y = nx, ny
        # else: we would have bounced off a wall and stayed put - self.x/y unchanged

    def _neighbors(self, pos):
        """Yield (action, next_pos) for every legal move out of pos - i.e.
        moves that stay in bounds, don't hit a wall, and actually go somewhere."""
        x, y = pos
        for action, (dx, dy) in self.OFFSETS.items():
            nx = max(0, min(self.grid_w - 1, x + dx))
            ny = max(0, min(self.grid_h - 1, y + dy))
            if (nx, ny) == (x, y):
                continue  # blocked by boundary - not a real move
            if (nx, ny) in self.walls:
                continue  # blocked by wall
            yield action, (nx, ny)

    @staticmethod
    def _reconstruct_path(reached, goal):
        """Walk the parent-pointers stored in `reached` back from goal to start
        and return the ordered list of actions to take."""
        actions = []
        node = goal
        while reached[node][0] is not None:
            parent, action = reached[node][0], reached[node][1]
            actions.append(action)
            node = parent
        actions.reverse()
        return actions

    # ------------------------------------------------------------------
    # Step 1.2: Three uninformed search strategies
    # Same node-expansion skeleton throughout - only the frontier's data
    # structure (and therefore expansion order) changes.
    # ------------------------------------------------------------------
    def bfs_search(self, start, goal):
        """Breadth-First Search - FIFO frontier. Explores shallowest nodes
        first, guaranteeing the shortest (fewest-steps) path on this
        uniform-cost grid."""
        if start == goal:
            return []
        frontier = deque([start])
        reached = {start: (None, None)}  # node -> (parent, action)

        while frontier:
            current = frontier.popleft()
            for action, nxt in self._neighbors(current):
                if nxt not in reached:
                    reached[nxt] = (current, action)
                    if nxt == goal:
                        return self._reconstruct_path(reached, nxt)
                    frontier.append(nxt)
        return []  # no path found

    def dfs_search(self, start, goal):
        """Depth-First Search - LIFO frontier. Explores deepest nodes first,
        so it tends to commit to a direction and wander before backtracking -
        finds *a* path, not necessarily the shortest one."""
        if start == goal:
            return []
        frontier = [start]
        reached = {start: (None, None)}

        while frontier:
            current = frontier.pop()
            for action, nxt in self._neighbors(current):
                if nxt not in reached:
                    reached[nxt] = (current, action)
                    if nxt == goal:
                        return self._reconstruct_path(reached, nxt)
                    frontier.append(nxt)
        return []

    def ucs_search(self, start, goal):
        """Uniform-Cost Search - priority queue ordered by path cost g(n).
        Every step here costs 1, so UCS behaves like BFS on this grid, but the
        implementation generalises to weighted costs (e.g. traps costing more)."""
        if start == goal:
            return []
        counter = itertools.count()  # tie-breaker so heapq never compares tuples of coordinates
        frontier = [(0, next(counter), start)]
        best_cost = {start: 0}
        reached = {start: (None, None)}

        while frontier:
            cost, _, current = heapq.heappop(frontier)
            if current == goal:
                return self._reconstruct_path(reached, current)
            if cost > best_cost.get(current, float('inf')):
                continue  # stale queue entry, skip
            for action, nxt in self._neighbors(current):
                new_cost = cost + 1
                if new_cost < best_cost.get(nxt, float('inf')):
                    best_cost[nxt] = new_cost
                    reached[nxt] = (current, action)
                    heapq.heappush(frontier, (new_cost, next(counter), nxt))
        return []

    # ------------------------------------------------------------------
    # Step 1.3: Plan once, then execute the plan step by step
    # ------------------------------------------------------------------
    def sense_and_act(self, percept: dict) -> str:
        # Refresh world knowledge from the percept (Step 1.1's new keys)
        self.grid_w, self.grid_h = percept['grid_size']
        self.walls = set(percept['walls'])

        # Update our believed position based on the outcome of our last action
        self._update_position()

        # Priority: eat food if we're standing on it
        if percept.get('food_here'):
            self.last_action = 'Stay'
            return 'Stay'

        # If we have no queued plan, form a new one towards the nearest food
        if not self.plan:
            all_food = percept.get('all_food', [])
            if not all_food:
                # Nothing left to plan towards - idle fallback
                self.last_action = None
                return random.choice(['Up', 'Down', 'Left', 'Right'])

            start = (self.x, self.y)
            goal = min(
                all_food,
                key=lambda f: abs(f[0] - start[0]) + abs(f[1] - start[1])  # Manhattan distance
            )

            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start, goal)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start, goal)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start, goal)
            else:
                self.plan = self.bfs_search(start, goal)

            if not self.plan:
                # Goal unreachable (walled off) - fallback so we don't freeze
                self.last_action = None
                return random.choice(['Up', 'Down', 'Left', 'Right'])

        action = self.plan.pop(0)
        self.last_action = action
        return action
