import random
from collections import deque
import heapq
import itertools
import math  
    def manhattan_distance(self, pos, goal):
        """h(n) = |x1-x2| + |y1-y2|. Admissible for 4-way movement because
        it never overestimates the true minimum number of steps needed."""
        dx = abs(pos[0] - goal[0])
        dy = abs(pos[1] - goal[1])
        return dx + dy

    def euclidean_distance(self, pos, goal):
        """h(n) = sqrt((x1-x2)^2 + (y1-y2)^2). Straight-line distance,
        ignoring that the agent can't actually move diagonally here."""
        dx = pos[0] - goal[0]
        dy = pos[1] - goal[1]
        return math.sqrt(dx**2 + dy**2)

class GreedyGridAgent:

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        pos = percept['agent_pos']
        return random.choice(self.actions_pool)


class SearchAgent:
   
    # action name -> (dx, dy)
    OFFSETS = {'Up': (0, 1), 'Down': (0, -1), 'Left': (-1, 0), 'Right': (1, 0)}

    def __init__(self):
        self.plan = []
        self.active_algo = 'BFS'  # 'BFS', 'DFS', or 'UCS'

=        self.x, self.y = 0, 0
        self.last_action = None

        self.grid_w, self.grid_h = None, None
        self.walls = set()

    def _update_position(self):
       if self.last_action not in self.OFFSETS:
            return
        dx, dy = self.OFFSETS[self.last_action]
        nx = max(0, min(self.grid_w - 1, self.x + dx))
        ny = max(0, min(self.grid_h - 1, self.y + dy))
        if (nx, ny) not in self.walls:
            self.x, self.y = nx, ny

    def _neighbors(self, pos):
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
        actions = []
        node = goal
        while reached[node][0] is not None:
            parent, action = reached[node][0], reached[node][1]
            actions.append(action)
            node = parent
        actions.reverse()
        return actions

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

    def sense_and_act(self, percept: dict) -> str:
        self.grid_w, self.grid_h = percept['grid_size']
        self.walls = set(percept['walls'])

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
