"""A* Shortest-Path Search for Campus Navigation.

Implements A* Search with an admissible & consistent Euclidean distance
heuristic, along with multi-stop waypoint routing and nearest-category search.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from campus_graph import CampusMap, CampusNode


@dataclass
class SearchResult:
    """Structured output returned by the A* campus pathfinder."""

    algorithm: str
    start_id: str
    goal_id: str
    path: List[str]
    total_distance: float
    hops: int
    nodes_explored: int
    exploration_order: List[str]
    execution_time_ms: float
    heuristic_used: str = "Euclidean Distance"
    directions: List[str] = field(default_factory=list)
    estimated_walk_minutes: float = 0.0

    def to_dict(self, campus: CampusMap) -> Dict:
        """Serialize to JSON-friendly dictionary with node metadata."""
        return {
            "algorithm": self.algorithm,
            "start": {
                "id": self.start_id,
                "name": campus.nodes[self.start_id].name,
            },
            "goal": {
                "id": self.goal_id,
                "name": campus.nodes[self.goal_id].name,
            },
            "path": self.path,
            "path_names": [campus.nodes[nid].name for nid in self.path],
            "total_distance_m": round(self.total_distance, 1),
            "hops": self.hops,
            "nodes_explored": self.nodes_explored,
            "exploration_order": self.exploration_order,
            "execution_time_ms": round(self.execution_time_ms, 4),
            "heuristic_used": self.heuristic_used,
            "estimated_walk_minutes": round(self.estimated_walk_minutes, 1),
            "directions": self.directions,
        }


def euclidean_heuristic(campus: CampusMap, node_id: str, goal_id: str) -> float:
    """Admissible & consistent straight-line distance heuristic h(n) in meters."""
    a = campus.nodes[node_id]
    b = campus.nodes[goal_id]
    # Matches the 0.6 m/unit edge scale in campus_graph._dist
    return math.hypot(a.x - b.x, a.y - b.y) * 0.6


def _reconstruct_path(parent: Dict[str, Optional[str]], goal_id: str) -> List[str]:
    path: List[str] = []
    cur: Optional[str] = goal_id
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path


def _compute_path_distance(campus: CampusMap, path: List[str]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        for nbr, dist, _ in campus.adjacency[u]:
            if nbr == v:
                total += dist
                break
    return round(total, 1)


def _finalize(
    campus: CampusMap,
    algorithm: str,
    start_id: str,
    goal_id: str,
    path: List[str],
    exploration_order: List[str],
    t0: float,
) -> SearchResult:
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_dist = _compute_path_distance(campus, path)
    # Average walking speed ~ 80 meters/minute (~4.8 km/h)
    walk_min = round(total_dist / 80.0, 1) if total_dist > 0 else 0.0
    return SearchResult(
        algorithm=algorithm,
        start_id=start_id,
        goal_id=goal_id,
        path=path,
        total_distance=total_dist,
        hops=max(0, len(path) - 1),
        nodes_explored=len(exploration_order),
        exploration_order=exploration_order,
        execution_time_ms=elapsed_ms,
        heuristic_used="Euclidean Distance",
        directions=campus.generate_directions(path),
        estimated_walk_minutes=walk_min,
    )


def astar_search(campus: CampusMap, start_id: str, goal_id: str) -> SearchResult:
    """A* informed shortest-path search minimizing f(n) = g(n) + h(n)."""
    t0 = time.perf_counter()
    open_heap: List[Tuple[float, float, str]] = []
    heapq.heappush(open_heap, (euclidean_heuristic(campus, start_id, goal_id), 0.0, start_id))

    g_score: Dict[str, float] = {start_id: 0.0}
    parent: Dict[str, Optional[str]] = {start_id: None}
    closed: Set[str] = set()
    exploration_order: List[str] = []

    while open_heap:
        _, curr_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        exploration_order.append(current)

        if current == goal_id:
            path = _reconstruct_path(parent, goal_id)
            return _finalize(campus, "A*", start_id, goal_id, path, exploration_order, t0)

        for neighbor, weight, _ in campus.adjacency[current]:
            if neighbor in closed:
                continue
            tentative_g = curr_g + weight
            if tentative_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = tentative_g
                parent[neighbor] = current
                f_score = tentative_g + euclidean_heuristic(campus, neighbor, goal_id)
                heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

    return _finalize(campus, "A*", start_id, goal_id, [], exploration_order, t0)


def run_search(campus: CampusMap, start_id: str, goal_id: str) -> SearchResult:
    """Find the shortest campus path between start_id and goal_id using A*."""
    return astar_search(campus, start_id, goal_id)


def multi_stop_route(campus: CampusMap, stops: List[str]) -> SearchResult:
    """Find the shortest A* route visiting multiple stops in order."""
    if len(stops) < 2:
        raise ValueError("At least 2 stops are required for a multi-stop route.")

    t0 = time.perf_counter()
    combined_path: List[str] = []
    combined_explored: List[str] = []
    total_dist = 0.0

    for i in range(len(stops) - 1):
        seg = astar_search(campus, stops[i], stops[i + 1])
        if not seg.path:
            return seg
        if i == 0:
            combined_path.extend(seg.path)
        else:
            combined_path.extend(seg.path[1:])
        combined_explored.extend(seg.exploration_order)
        total_dist += seg.total_distance

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult(
        algorithm="A* (Multi-Stop)",
        start_id=stops[0],
        goal_id=stops[-1],
        path=combined_path,
        total_distance=round(total_dist, 1),
        hops=max(0, len(combined_path) - 1),
        nodes_explored=len(combined_explored),
        exploration_order=combined_explored,
        execution_time_ms=elapsed_ms,
        heuristic_used="Euclidean Distance",
        directions=campus.generate_directions(combined_path),
        estimated_walk_minutes=round(total_dist / 80.0, 1),
    )


def find_nearest_in_category(
    campus: CampusMap, start_id: str, category: str
) -> List[Tuple[CampusNode, SearchResult]]:
    """Find and rank all locations of a given category by shortest A* path."""
    candidates = campus.find_by_category(category)
    ranked: List[Tuple[CampusNode, SearchResult]] = []
    for node in candidates:
        res = astar_search(campus, start_id, node.id)
        if res.path:
            ranked.append((node, res))
    ranked.sort(key=lambda item: item[1].total_distance)
    return ranked
