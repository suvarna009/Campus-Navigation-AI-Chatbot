"""Campus Graph Model derived directly from the college's hand-drawn campus map.

Nodes represent named campus buildings/areas as well as road junctions.
Edges represent navigable roads and footpaths with Euclidean distance weights.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CampusNode:
    """A node (named location or road junction) on the campus map."""

    id: str
    name: str
    x: float
    y: float
    category: str
    description: str
    is_junction: bool = False
    aliases: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CampusEdge:
    """An undirected navigable connection between two campus nodes."""

    source: str
    target: str
    distance: float
    road_type: str = "road"  # "road" | "curved_road" | "footpath"


def _dist(a: CampusNode, b: CampusNode) -> float:
    """Compute Euclidean distance in map units (scaled roughly to meters: 1 unit ~ 0.6m)."""
    raw = math.hypot(a.x - b.x, a.y - b.y)
    return round(raw * 0.6, 1)


def build_campus_graph() -> Tuple[Dict[str, CampusNode], Dict[str, List[Tuple[str, float, str]]], List[CampusEdge]]:
    """Construct the exact campus graph matching the uploaded map."""
    node_list: List[CampusNode] = [
        # --- Named Campus Locations (18 total including both Girls Hostels & Bus Parking) ---
        CampusNode(
            id="main_gate",
            name="Main Gate",
            x=105,
            y=250,
            category="entrance",
            description="Primary campus entrance on the west side.",
            aliases=("gate", "entrance", "entry", "main entrance", "start"),
        ),
        CampusNode(
            id="two_wheeler_parking",
            name="2-Wheeler Parking",
            x=185,
            y=155,
            category="parking",
            description="Dedicated parking area for bikes and scooters near the Main Gate.",
            aliases=("2 wheeler parking", "2-wheeler", "bike parking", "scooter parking", "two wheeler"),
        ),
        CampusNode(
            id="four_wheeler_parking",
            name="4-Wheeler Parking",
            x=315,
            y=155,
            category="parking",
            description="Car parking area along the main campus avenue.",
            aliases=("4 wheeler parking", "4-wheeler", "car parking", "four wheeler"),
        ),
        CampusNode(
            id="mechanical_workshop",
            name="Mechanical Workshop",
            x=310,
            y=350,
            category="academics",
            description="Engineering workshop and mechanical labs.",
            aliases=("mech workshop", "workshop", "mechanical", "mech"),
        ),
        CampusNode(
            id="badminton_court",
            name="Badminton Court",
            x=445,
            y=350,
            category="sports",
            description="Indoor/outdoor badminton court for student recreation.",
            aliases=("badminton", "court", "shuttle court"),
        ),
        CampusNode(
            id="academic_block",
            name="Academic Block",
            x=495,
            y=145,
            category="academics",
            description="Main classrooms, lecture halls, and academic departments.",
            aliases=("academics", "classes", "classrooms", "lecture hall", "dept", "department"),
        ),
        CampusNode(
            id="principal_office",
            name="Principal Office",
            x=615,
            y=180,
            category="administration",
            description="Office of the College Principal (labeled 'Principle office' on map).",
            aliases=("principle office", "principal", "principle", "dean"),
        ),
        CampusNode(
            id="administrative_office",
            name="Administrative Office",
            x=710,
            y=142,
            category="administration",
            description="Student admissions, fees, certificates, and administration.",
            aliases=("admin office", "admin", "administration", "office", "fees", "admission"),
        ),
        CampusNode(
            id="can_express",
            name="Can Express",
            x=695,
            y=198,
            category="food",
            description="Quick refreshment and snack counter near Principal Office & Library.",
            aliases=("can express", "express", "snacks", "tea"),
        ),
        CampusNode(
            id="library",
            name="Library",
            x=715,
            y=248,
            category="academics",
            description="Central college library and reading hall.",
            aliases=("lib", "reading room", "books", "study hall"),
        ),
        CampusNode(
            id="mba_mca",
            name="MBA and MCA",
            x=730,
            y=305,
            category="academics",
            description="Postgraduate MBA and MCA department block.",
            aliases=("mba", "mca", "mba block", "mca block", "pg block", "mba & mca"),
        ),
        CampusNode(
            id="faculty_parking",
            name="Faculty Parking",
            x=635,
            y=260,
            category="parking",
            description="Reserved parking area for college faculty and staff.",
            aliases=("staff parking", "teachers parking", "faculty"),
        ),
        CampusNode(
            id="prathighnya_canteen",
            name="Prathighnya Canteen",
            x=515,
            y=465,
            category="food",
            description="Main student canteen serving meals and snacks.",
            aliases=("canteen", "prathighnya", "pratighnya", "mess", "lunch", "food"),
        ),
        CampusNode(
            id="bus_parking",
            name="Bus Parking",
            x=578,
            y=530,
            category="parking",
            description="College bus bay along the south avenue between Canteen and Auditorium.",
            aliases=("bus", "bus stop", "bus bay", "college bus", "buses"),
        ),
        CampusNode(
            id="ground",
            name="Ground",
            x=760,
            y=445,
            category="sports",
            description="Open college sports ground and athletics field.",
            aliases=("sports ground", "playground", "field", "cricket ground", "football ground"),
        ),
        CampusNode(
            id="auditorium",
            name="Auditorium",
            x=685,
            y=580,
            category="events",
            description="Main college auditorium for seminars, fests, and events.",
            aliases=("audi", "seminar hall", "hall", "stage"),
        ),
        CampusNode(
            id="can_cafe",
            name="Can Cafe",
            x=578,
            y=630,
            category="food",
            description="Campus cafe at the southern hostel junction.",
            aliases=("cafe", "coffee", "can cafe"),
        ),
        CampusNode(
            id="boys_hostel",
            name="Boys Hostel",
            x=326,
            y=658,
            category="hostel",
            description="Boys residential hostel on the southwest corner of campus, south of the hostel road.",
            aliases=("boys", "boy hostel", "mens hostel", "hostel boys"),
        ),
        CampusNode(
            id="girls_hostel_west",
            name="Girls Hostel (West)",
            x=462,
            y=658,
            category="hostel",
            description="Girls Hostel block located south of the hostel road between Boys Hostel and Can Cafe.",
            aliases=("girls hostel 1", "girls hostel west", "ladies hostel west", "girls hostel"),
        ),
        CampusNode(
            id="girls_hostel_east",
            name="Girls Hostel (East)",
            x=718,
            y=658,
            category="hostel",
            description="Girls Hostel block located south of the hostel road east of Can Cafe.",
            aliases=("girls hostel 2", "girls hostel east", "ladies hostel east"),
        ),
        CampusNode(
            id="founders_statue",
            name="Founders Statue",
            x=572,
            y=250,
            category="landmark",
            description="Central campus landmark at the intersection of Main Avenue, South Avenue, and the Principal Office road.",
            aliases=("founder statue", "statue", "central junction", "center", "central"),
        ),
        # --- Road Junctions (from intersections on the map) ---
        CampusNode(
            id="j_2w",
            name="2-Wheeler Junction",
            x=185,
            y=250,
            category="junction",
            description="Main avenue turnoff to 2-Wheeler Parking.",
            is_junction=True,
        ),
        CampusNode(
            id="j_mech",
            name="Workshop Junction",
            x=295,
            y=250,
            category="junction",
            description="Main avenue turnoff south to Mechanical Workshop.",
            is_junction=True,
        ),
        CampusNode(
            id="j_4w",
            name="4-Wheeler Junction",
            x=315,
            y=250,
            category="junction",
            description="Main avenue turnoff north to 4-Wheeler Parking.",
            is_junction=True,
        ),
        CampusNode(
            id="j_acad",
            name="Academic Junction",
            x=495,
            y=250,
            category="junction",
            description="Main avenue turnoff north to Academic Block.",
            is_junction=True,
        ),
        CampusNode(
            id="j_faculty_parking",
            name="Faculty Parking Junction",
            x=574,
            y=330,
            category="junction",
            description="South Avenue intersection leading into Faculty Parking.",
            is_junction=True,
            aliases=("faculty parking junction", "south arc junction"),
        ),
        CampusNode(
            id="j_badminton",
            name="Badminton Junction",
            x=575,
            y=395,
            category="junction",
            description="South Avenue turnoff west to Badminton Court.",
            is_junction=True,
        ),
        CampusNode(
            id="j_canteen",
            name="Canteen Junction",
            x=576,
            y=465,
            category="junction",
            description="South Avenue turnoff west to Prathighnya Canteen.",
            is_junction=True,
        ),
        CampusNode(
            id="j_auditorium",
            name="Auditorium Junction",
            x=578,
            y=580,
            category="junction",
            description="South Avenue turnoff east to Auditorium.",
            is_junction=True,
        ),
        CampusNode(
            id="j_admin_split",
            name="Office Split Junction",
            x=664,
            y=161,
            category="junction",
            description="Junction between Principal Office and Administrative Office leading down to Can Express.",
            is_junction=True,
        ),
        CampusNode(
            id="j_boys_corner",
            name="Boys Hostel Junction",
            x=326,
            y=630,
            category="junction",
            description="Southwest hostel road turnoff south to Boys Hostel.",
            is_junction=True,
        ),
        CampusNode(
            id="j_girls_west",
            name="Girls Hostel (W) Junction",
            x=462,
            y=630,
            category="junction",
            description="Hostel road turnoff south to Girls Hostel (West).",
            is_junction=True,
        ),
        CampusNode(
            id="j_girls_east",
            name="Girls Hostel (E) Junction",
            x=718,
            y=630,
            category="junction",
            description="East end of Hostel road turnoff south to Girls Hostel (East).",
            is_junction=True,
        ),
    ]

    nodes: Dict[str, CampusNode] = {n.id: n for n in node_list}

    raw_edges: List[Tuple[str, str, str]] = [
        # Main West-to-East Avenue
        ("main_gate", "j_2w", "road"),
        ("j_2w", "j_mech", "road"),
        ("j_mech", "j_4w", "road"),
        ("j_4w", "j_acad", "road"),
        ("j_acad", "founders_statue", "road"),

        # Branches off Main Avenue
        ("j_2w", "two_wheeler_parking", "road"),
        ("j_mech", "mechanical_workshop", "road"),
        ("j_4w", "four_wheeler_parking", "road"),
        ("j_acad", "academic_block", "road"),

        # Workshop <-> Badminton <-> South Avenue
        ("mechanical_workshop", "badminton_court", "road"),
        ("badminton_court", "j_badminton", "road"),

        # Upper Northern Connecting Roads
        ("four_wheeler_parking", "academic_block", "curved_road"),
        ("academic_block", "principal_office", "road"),

        # Founders Statue & Faculty Parking Arc
        ("founders_statue", "principal_office", "road"),
        ("founders_statue", "j_faculty_parking", "road"),
        ("j_faculty_parking", "faculty_parking", "curved_road"),
        ("faculty_parking", "principal_office", "curved_road"),
        ("faculty_parking", "library", "road"),

        # Admin / Can Express / Library / MBA-MCA Cluster
        ("principal_office", "j_admin_split", "road"),
        ("j_admin_split", "administrative_office", "road"),
        ("j_admin_split", "can_express", "road"),
        ("can_express", "library", "road"),
        ("library", "mba_mca", "road"),

        # South Avenue (Founders Statue -> Faculty Parking Jct -> Canteen -> Bus Parking -> Auditorium -> Can Cafe)
        ("j_faculty_parking", "j_badminton", "road"),
        ("j_badminton", "j_canteen", "road"),
        ("j_canteen", "prathighnya_canteen", "road"),
        ("j_canteen", "bus_parking", "road"),
        ("bus_parking", "j_auditorium", "road"),
        ("j_auditorium", "auditorium", "road"),
        ("j_auditorium", "can_cafe", "road"),

        # Hostel Avenue (Boys Hostel <-> Girls Hostel West <-> Can Cafe <-> Girls Hostel East)
        ("can_cafe", "j_girls_west", "road"),
        ("j_girls_west", "girls_hostel_west", "road"),
        ("j_girls_west", "j_boys_corner", "road"),
        ("j_boys_corner", "boys_hostel", "road"),
        ("can_cafe", "j_girls_east", "road"),
        ("j_girls_east", "girls_hostel_east", "road"),

        # Open Ground walkable access footpaths (not solid roads on sketch, dashed on UI)
        ("ground", "auditorium", "footpath"),
        ("ground", "mba_mca", "footpath"),
        ("ground", "j_canteen", "footpath"),
    ]

    adjacency: Dict[str, List[Tuple[str, float, str]]] = {nid: [] for nid in nodes}
    edges: List[CampusEdge] = []

    for u, v, rtype in raw_edges:
        d = _dist(nodes[u], nodes[v])
        if rtype == "curved_road":
            d = round(d * 1.12, 1)  # slight arc length multiplier
        edges.append(CampusEdge(source=u, target=v, distance=d, road_type=rtype))
        adjacency[u].append((v, d, rtype))
        adjacency[v].append((u, d, rtype))

    return nodes, adjacency, edges


class CampusMap:
    """High-level wrapper around the campus graph with search & direction helpers."""

    def __init__(self) -> None:
        self.nodes, self.adjacency, self.edges = build_campus_graph()

    def named_locations(self) -> List[CampusNode]:
        """Return all user-facing named locations (excluding internal road junctions)."""
        return [n for n in self.nodes.values() if not n.is_junction]

    def resolve_location(self, query: str) -> List[CampusNode]:
        """Resolve a user string to matching CampusNode(s), ordered by confidence."""
        q = query.strip().lower()
        if not q:
            return []

        # Exact ID or exact name match
        for node in self.nodes.values():
            if q == node.id or q == node.name.lower():
                return [node]

        # Exact alias match (may match multiple if e.g. 'girls hostel')
        alias_hits: List[CampusNode] = []
        for node in self.named_locations():
            if q in [a.lower() for a in node.aliases]:
                alias_hits.append(node)
        if alias_hits:
            return alias_hits

        # Substring match in name or aliases
        substr_hits: List[CampusNode] = []
        for node in self.named_locations():
            haystack = [node.name.lower()] + [a.lower() for a in node.aliases]
            if any(q in h or h in q for h in haystack):
                substr_hits.append(node)
        if substr_hits:
            return substr_hits

        # Fuzzy match fallback
        candidates: Dict[str, CampusNode] = {}
        for node in self.named_locations():
            candidates[node.name.lower()] = node
            for a in node.aliases:
                candidates[a.lower()] = node

        matches = difflib.get_close_matches(q, list(candidates.keys()), n=3, cutoff=0.55)
        seen = set()
        result: List[CampusNode] = []
        for m in matches:
            n = candidates[m]
            if n.id not in seen:
                seen.add(n.id)
                result.append(n)
        return result

    def find_by_category(self, category: str) -> List[CampusNode]:
        """Return all named nodes matching a category."""
        c = category.strip().lower()
        return [n for n in self.named_locations() if n.category.lower() == c]

    @staticmethod
    def _compass_direction(dx: float, dy: float) -> str:
        angle = math.degrees(math.atan2(-dy, dx))  # screen y is downward
        dirs = [
            "east",
            "northeast",
            "north",
            "northwest",
            "west",
            "southwest",
            "south",
            "southeast",
        ]
        idx = round(angle / 45.0) % 8
        return dirs[idx]

    @staticmethod
    def _relative_turn(prev_vec: Tuple[float, float], curr_vec: Tuple[float, float]) -> str:
        px, py = prev_vec
        cx, cy = curr_vec
        mag_p = math.hypot(px, py)
        mag_c = math.hypot(cx, cy)
        if mag_p < 1e-6 or mag_c < 1e-6:
            return "Continue"
        dot = (px * cx + py * cy) / (mag_p * mag_c)
        dot = max(-1.0, min(1.0, dot))
        angle = math.degrees(math.acos(dot))
        # In screen coords (y down), cross = px*cy - py*cx > 0 means clockwise (right turn)
        cross = px * cy - py * cx
        if angle < 25:
            return "Continue straight"
        if angle > 145:
            return "Make a U-turn"
        side = "right" if cross > 0 else "left"
        if angle < 65:
            return f"Bear {side}"
        return f"Turn {side}"

    def generate_directions(self, path: List[str]) -> List[str]:
        """Convert a node-ID path into readable turn-by-turn walking directions."""
        if not path:
            return []
        if len(path) == 1:
            return [f"You are already at {self.nodes[path[0]].name}."]

        edge_lookup: Dict[Tuple[str, str], Tuple[float, str]] = {}
        for e in self.edges:
            edge_lookup[(e.source, e.target)] = (e.distance, e.road_type)
            edge_lookup[(e.target, e.source)] = (e.distance, e.road_type)

        steps: List[str] = []
        start_node = self.nodes[path[0]]
        second_node = self.nodes[path[1]]
        first_dist, first_type = edge_lookup[(path[0], path[1])]
        compass = self._compass_direction(second_node.x - start_node.x, second_node.y - start_node.y)
        via_note = " via open footpath" if first_type == "footpath" else ""

        steps.append(
            f"Start at **{start_node.name}** and head {compass}{via_note} toward **{second_node.name}** ({first_dist:.0f}m)."
        )

        # Collapse consecutive straight segments through junctions where helpful, or describe turns clearly
        for i in range(1, len(path) - 1):
            prev_n = self.nodes[path[i - 1]]
            curr_n = self.nodes[path[i]]
            next_n = self.nodes[path[i + 1]]
            dist, rtype = edge_lookup[(path[i], path[i + 1])]
            turn = self._relative_turn(
                (curr_n.x - prev_n.x, curr_n.y - prev_n.y),
                (next_n.x - curr_n.x, next_n.y - curr_n.y),
            )
            at_label = curr_n.name if not curr_n.is_junction else f"the {curr_n.name.lower()}"
            foot_note = " (via footpath)" if rtype == "footpath" else ""
            steps.append(
                f"{turn} at {at_label} toward **{next_n.name}** ({dist:.0f}m){foot_note}."
            )

        dest = self.nodes[path[-1]]
        steps.append(f"Arrive at **{dest.name}**.")
        return steps
