"""Hybrid AI Campus Navigation Agent.

Combines:
1. Built-in NLP Intent & Entity Parser (works 100% offline with zero API keys)
2. Grounded A* Shortest-Path Search (Euclidean heuristic)
3. Optional Live LLM Integration (Google Gemini API or OpenAI-compatible API)
   via standard-library urllib (no extra pip dependencies required).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from campus_graph import CampusMap
from search_algorithms import (
    find_nearest_in_category,
    multi_stop_route,
    run_search,
)


CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "food": ("eat", "food", "hungry", "canteen", "lunch", "breakfast", "dinner", "snack", "snacks", "tea", "coffee", "cafe", "drink"),
    "parking": ("park", "parking", "vehicle", "bike", "scooter", "car", "bus", "two wheeler", "four wheeler"),
    "academics": ("study", "class", "classes", "lecture", "books", "library", "lab", "workshop", "mba", "mca", "academic", "read"),
    "administration": ("principal", "principle", "admin", "administrative", "office", "fees", "certificate", "admission", "dean"),
    "sports": ("play", "sport", "sports", "badminton", "cricket", "football", "ground", "game", "games"),
    "hostel": ("hostel", "stay", "room", "dorm", "boys hostel", "girls hostel"),
    "events": ("auditorium", "event", "seminar", "fest", "stage", "program"),
}


@dataclass
class AgentResponse:
    """Structured response returned by the Campus Navigation AI Bot."""

    reply: str
    intent: str
    ai_mode: str  # "local-nlp" | "gemini" | "openai"
    route: Optional[Dict[str, Any]] = None
    highlight_nodes: List[str] = field(default_factory=list)
    detected_start: Optional[str] = None
    detected_goal: Optional[str] = None


class CampusNavigationAgent:
    """Conversational AI agent grounded in the college's campus graph."""

    def __init__(self, campus: Optional[CampusMap] = None) -> None:
        self.campus = campus or CampusMap()
        self.last_location_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Entity & Intent Extraction (Local NLP)
    # ------------------------------------------------------------------
    def _build_phrase_index(self) -> List[Tuple[str, str]]:
        """Return (phrase, node_id) sorted longest-first for greedy matching."""
        pairs: List[Tuple[str, str]] = []
        for node in self.campus.nodes.values():
            if node.is_junction:
                continue
            pairs.append((node.name.lower(), node.id))
            for alias in node.aliases:
                pairs.append((alias.lower(), node.id))
        # Longest phrases first so '2-wheeler parking' matches before 'parking'
        pairs.sort(key=lambda item: len(item[0]), reverse=True)
        return pairs

    def _extract_ordered_mentions(self, text: str) -> List[Tuple[int, str, str]]:
        """Find all location mentions in text ordered by character position.

        Returns list of (char_index, matched_phrase, node_id).
        """
        low = text.lower()
        phrases = self._build_phrase_index()
        occupied: List[Tuple[int, int]] = []
        hits: List[Tuple[int, str, str]] = []

        for phrase, nid in phrases:
            pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
            for m in re.finditer(pattern, low):
                s, e = m.span()
                if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                    continue
                occupied.append((s, e))
                hits.append((s, phrase, nid))

        hits.sort(key=lambda item: item[0])
        return hits

    def _resolve_girls_hostel_ambiguity(
        self, phrase: str, default_id: str, anchor_id: Optional[str]
    ) -> Tuple[str, Optional[str]]:
        """If user said generic 'girls hostel', pick closest to anchor and note the other."""
        if phrase.strip().lower() == "girls hostel":
            west = "girls_hostel_west"
            east = "girls_hostel_east"
            if anchor_id and anchor_id in self.campus.nodes:
                d_w = run_search(self.campus, anchor_id, west).total_distance
                d_e = run_search(self.campus, anchor_id, east).total_distance
                if d_e < d_w:
                    return east, (
                        "Note: There are two Girls Hostels on the map — I routed to the closer **Girls Hostel (East)** "
                        "(or ask for **Girls Hostel (West)** near Boys Hostel)."
                    )
                return west, (
                    "Note: There are two Girls Hostels on the map — I routed to the closer **Girls Hostel (West)** "
                    "(or ask for **Girls Hostel (East)** east of Can Cafe)."
                )
            return west, (
                "Note: Your map has two **Girls Hostel** blocks: **Girls Hostel (West)** (between Boys Hostel & Can Cafe) "
                "and **Girls Hostel (East)** (east of Can Cafe)."
            )
        return default_id, None

    def _detect_category(self, text: str) -> Optional[str]:
        low = text.lower()
        for cat, words in CATEGORY_KEYWORDS.items():
            for w in words:
                if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", low):
                    return cat
        return None

    def _parse_from_to(self, text: str) -> Tuple[Optional[str], Optional[str], List[str], Optional[str]]:
        """Extract (start_id, goal_id, waypoints, extra_note) from natural phrasing."""
        mentions = self._extract_ordered_mentions(text)
        low = text.lower()

        if not mentions:
            return None, None, [], None

        # Check explicit "to X from Y" reversed phrasing
        to_from_match = re.search(r"\bto\b.*?\bfrom\b", low)
        if to_from_match and len(mentions) >= 2 and "via" not in low:
            to_pos = low.find("to")
            from_pos = low.find("from")
            if to_pos < from_pos:
                goal_hit = mentions[0]
                start_hit = mentions[1]
                goal_id, note = self._resolve_girls_hostel_ambiguity(goal_hit[1], goal_hit[2], start_hit[2])
                return start_hit[2], goal_id, [], note

        # Deduplicate consecutive identical IDs while preserving order
        ordered_hits: List[Tuple[str, str]] = []
        for _, phrase, nid in mentions:
            if not ordered_hits or ordered_hits[-1][1] != nid:
                ordered_hits.append((phrase, nid))

        if len(ordered_hits) >= 3 or ("via" in low and len(ordered_hits) >= 3):
            # Multi-stop: e.g. "from A to B via C" -> reorder if "to B via C" appears
            via_pos = low.find("via")
            to_pos = low.find("to")
            if via_pos != -1 and to_pos != -1 and to_pos < via_pos and len(ordered_hits) == 3:
                # "from A to Goal via Waypoint" -> [A, Waypoint, Goal]
                stops = [ordered_hits[0][1], ordered_hits[2][1], ordered_hits[1][1]]
            else:
                stops = [nid for _, nid in ordered_hits]
            return stops[0], stops[-1], stops, None

        if len(ordered_hits) == 2:
            start_phrase, start_id = ordered_hits[0]
            goal_phrase, goal_id = ordered_hits[1]
            goal_id, note1 = self._resolve_girls_hostel_ambiguity(goal_phrase, goal_id, start_id)
            start_id, note2 = self._resolve_girls_hostel_ambiguity(start_phrase, start_id, goal_id)
            return start_id, goal_id, [], note1 or note2

        # Only 1 location mentioned
        phrase, only_id = ordered_hits[0]
        # Did user say "I am at X" (set current location) or "how to get to X"?
        if re.search(r"\b(i am at|i'm at|im at|currently at|near|from)\b", low) and not re.search(
            r"\b(to|reach|go to|navigate to|find|where is)\b", low
        ):
            return only_id, None, [], None

        # Default start: remembered location or Main Gate
        default_start = self.last_location_id or "main_gate"
        if only_id == default_start and default_start != "main_gate":
            default_start = "main_gate"
        only_id, note = self._resolve_girls_hostel_ambiguity(phrase, only_id, default_start)
        return default_start, only_id, [], note

    # ------------------------------------------------------------------
    # Optional External LLM Integration (Gemini / OpenAI)
    # ------------------------------------------------------------------
    def _call_gemini(
        self, prompt: str, api_key: str, model: str = "gemini-2.5-flash"
    ) -> Optional[str]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.25, "maxOutputTokens": 600},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError):
            return None

    def _call_openai(
        self, prompt: str, api_key: str, model: str = "gpt-4o-mini"
    ) -> Optional[str]:
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful college Campus Navigation AI Assistant. Never invent locations or paths not provided in the verified route data.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.25,
            "max_tokens": 500,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError):
            return None

    def _llm_extract_intent(
        self, user_message: str, provider: str, api_key: str
    ) -> Optional[Dict[str, Any]]:
        locations_list = ", ".join(f"{n.id} ({n.name})" for n in self.campus.named_locations())
        prompt = f"""Extract campus navigation parameters from the user message as strict JSON only (no markdown fences).
Available node IDs: {locations_list}
Available categories: food, parking, academics, administration, sports, hostel, events

User message: "{user_message}"

Return JSON with keys:
- "intent": one of ["navigate", "multi_stop", "nearest_category", "list_locations", "location_info", "general"]
- "start_id": node id or null
- "goal_id": node id or null
- "stops": array of node ids (for multi_stop, else [])
- "category": category string or null
"""
        raw = (
            self._call_gemini(prompt, api_key)
            if provider == "gemini"
            else self._call_openai(prompt, api_key)
        )
        if not raw:
            return None
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
        return None

    def _llm_polish_reply(
        self, user_message: str, verified_facts: str, provider: str, api_key: str
    ) -> Optional[str]:
        prompt = f"""You are an intelligent Campus Navigation AI Bot for the user's college.
Answer the student's question clearly, concisely, and warmly using ONLY the verified graph facts below.
Do NOT invent any building names, distances, or turns that are not in the verified facts.

Student asked: "{user_message}"

Verified Campus Graph & AI Search Output:
{verified_facts}
"""
        return (
            self._call_gemini(prompt, api_key)
            if provider == "gemini"
            else self._call_openai(prompt, api_key)
        )

    # ------------------------------------------------------------------
    # Main Chat Entry Point
    # ------------------------------------------------------------------
    def handle_message(
        self,
        message: str,
        current_start_id: Optional[str] = None,
        api_key: Optional[str] = None,
        provider: str = "auto",
    ) -> AgentResponse:
        """Process a natural-language user message and return route + AI reply."""
        text = message.strip()
        if not text:
            return AgentResponse(
                reply="Ask me for directions anywhere on campus! For example: *\"How do I go from Main Gate to Library?\"*",
                intent="empty",
                ai_mode="local-nlp",
            )

        if current_start_id and current_start_id in self.campus.nodes:
            self.last_location_id = current_start_id

        # Determine active LLM key (if any)
        gemini_key = api_key if (api_key and provider in ("gemini", "auto") and not api_key.startswith("sk-")) else os.getenv("GEMINI_API_KEY", "")
        openai_key = api_key if (api_key and (provider == "openai" or api_key.startswith("sk-"))) else os.getenv("OPENAI_API_KEY", "")

        active_provider = ""
        active_key = ""
        if gemini_key:
            active_provider, active_key = "gemini", gemini_key
        elif openai_key:
            active_provider, active_key = "openai", openai_key

        low = text.lower()

        # Answer capability questions locally; do not ask the LLM to invent a reply.
        limitation_patterns = (
            "what are your limitations",
            "what are the limitations",
            "your limitations",
            "limitations of this bot",
            "limitations of the bot",
            "what can't you do",
            "what can you not do",
        )
        if any(pattern in low for pattern in limitation_patterns):
            return AgentResponse(
                reply=(
                    "My limitations are:\n"
                    "- I can give directions only between locations in the campus map.\n"
                    "- I cannot verify or invent locations that are not on the map.\n"
                    "- I cannot give a route when no connected path exists in the campus graph.\n"
                    "- I do not answer general-knowledge questions or definitions.\n"
                    "- My directions do not account for temporary closures or real-time conditions.\n\n"
                    "If I cannot verify an answer, I will reply: I don't know."
                ),
                intent="limitations",
                ai_mode="local-nlp",
            )

        # Definitions and unsupported explanatory questions are outside this bot's scope.
        if re.search(r"\b(define|definition|meaning of|explain)\b", low):
            return AgentResponse(
                reply="I don't know.",
                intent="unknown",
                ai_mode="local-nlp",
            )

                # Reject navigation requests containing unknown locations.
        mentions = self._extract_ordered_mentions(text)

        explicit_from_to = re.search(
            r"\bfrom\b.*?\bto\b", low
        )

        # Also catch requests like "Main Gate to Sky"
        # where the user omits the word "from".
        start_to_unknown = (
            len(mentions) == 1
            and re.search(r"\bto\b", low)
            and mentions[0][0] < low.find("to")
        )

        if explicit_from_to and len(mentions) < 2:
            return AgentResponse(
                reply="I don't know.",
                intent="unknown",
                ai_mode="local-nlp",
            )

        if start_to_unknown:
            return AgentResponse(
                reply="I don't know.",
                intent="unknown",
                ai_mode="local-nlp",
            )

        # Optional LLM NLU step (gracefully falls back to local NLP)
        llm_parsed: Optional[Dict[str, Any]] = None
        if active_key:
            llm_parsed = self._llm_extract_intent(text, active_provider, active_key)

        # 1. List all campus locations
        if any(p in low for p in ("list all", "all locations", "all places", "what places", "show map places", "what is on campus")):
            by_cat: Dict[str, List[str]] = {}
            for n in self.campus.named_locations():
                by_cat.setdefault(n.category.title(), []).append(n.name)
            lines = [f"Here are all **{len(self.campus.named_locations())} mapped campus locations** by category:\n"]
            for cat, names in sorted(by_cat.items()):
                lines.append(f"- **{cat}**: {', '.join(names)}")
            return AgentResponse(
                reply="\n".join(lines),
                intent="list_locations",
                ai_mode="local-nlp",
                highlight_nodes=[n.id for n in self.campus.named_locations()],
            )

        # 3. Check nearest category / semantic need (e.g. "I'm hungry", "where to park bike")
        mentions = self._extract_ordered_mentions(text)
        detected_cat = (llm_parsed.get("category") if llm_parsed else None) or self._detect_category(text)

        # Specific bike / car parking nuance
        if "bike" in low or "scooter" in low or "2 wheeler" in low or "two wheeler" in low:
            mentions = [(0, "2-wheeler parking", "two_wheeler_parking")] + mentions
        elif "car" in low or "4 wheeler" in low or "four wheeler" in low:
            mentions = [(0, "4-wheeler parking", "four_wheeler_parking")] + mentions

        if detected_cat and (
            not mentions
            or len(mentions) == 1
            and any(k in low for k in ("nearest", "closest", "where", "hungry", "eat", "park", "food", "sport"))
        ):
            # If user didn't name a specific destination, find nearest in category!
            anchor_id = None
            if mentions:
                anchor_id = mentions[0][2]
            elif llm_parsed and llm_parsed.get("start_id") in self.campus.nodes:
                anchor_id = llm_parsed["start_id"]
            else:
                anchor_id = self.last_location_id or "main_gate"

            # Make sure anchor isn't already the destination if they literally asked "where is canteen"
            ranked = find_nearest_in_category(self.campus, anchor_id, detected_cat)
            if ranked:
                best_node, best_res = ranked[0]
                if best_node.id == anchor_id and len(ranked) > 1:
                    # User named a place in that category without an origin -> route from Main Gate
                    anchor_id = "main_gate"
                    best_res = run_search(self.campus, anchor_id, best_node.id)
                    ranked = [(best_node, best_res)] + ranked[1:]

                others = ", ".join(
                    f"{n.name} ({r.total_distance:.0f}m)" for n, r in ranked[1:3]
                )
                steps_txt = "\n".join(f"{i+1}. {s}" for i, s in enumerate(best_res.directions))
                verified = (
                    f"From **{self.campus.nodes[anchor_id].name}**, the nearest **{detected_cat}** spot is "
                    f"**{best_node.name}** (**{best_res.total_distance:.0f}m**, ~{best_res.estimated_walk_minutes:.1f} min walk via {best_res.algorithm}).\n\n"
                    f"**Directions:**\n{steps_txt}"
                )
                if others:
                    verified += f"\n\nOther nearby {detected_cat} options: {others}."

                ai_mode = "local-nlp"
                reply = verified
                if active_key:
                    polished = self._llm_polish_reply(text, verified, active_provider, active_key)
                    if polished:
                        reply = polished
                        ai_mode = active_provider

                return AgentResponse(
                    reply=reply,
                    intent="nearest_category",
                    ai_mode=ai_mode,
                    route=best_res.to_dict(self.campus),
                    detected_start=anchor_id,
                    detected_goal=best_node.id,
                )

        # 4. Navigation / Multi-Stop / Location Info
        s_id, g_id, stops, note = self._parse_from_to(text)
        if llm_parsed:
            if llm_parsed.get("stops") and len(llm_parsed["stops"]) >= 3:
                valid_stops = [x for x in llm_parsed["stops"] if x in self.campus.nodes]
                if len(valid_stops) >= 3:
                    stops = valid_stops
                    s_id, g_id = stops[0], stops[-1]
            elif llm_parsed.get("start_id") in self.campus.nodes and llm_parsed.get("goal_id") in self.campus.nodes:
                s_id = llm_parsed["start_id"]
                g_id = llm_parsed["goal_id"]

        # Info-only query ("what is near Library?", "tell me about Academic Block")
        if s_id and not g_id and any(w in low for w in ("what is near", "neighbors", "around", "about")):
            node = self.campus.nodes[s_id]
            self.last_location_id = s_id
            nbrs = [
                f"{self.campus.nodes[nid].name} ({dist:.0f}m)"
                for nid, dist, _ in self.campus.adjacency[s_id]
            ]
            reply = (
                f"**{node.name}** ({node.category.title()}): {node.description}\n\n"
                f"Directly connected to: {', '.join(nbrs)}."
            )
            return AgentResponse(
                reply=reply,
                intent="location_info",
                ai_mode="local-nlp",
                highlight_nodes=[s_id] + [nid for nid, _, _ in self.campus.adjacency[s_id]],
            )

        # User just set their current location ("I'm at Boys Hostel")
        if s_id and not g_id:
            self.last_location_id = s_id
            node = self.campus.nodes[s_id]
            return AgentResponse(
                reply=f"Got it — your current location is set to **{node.name}**. Where would you like to go next?",
                intent="set_location",
                ai_mode="local-nlp",
                highlight_nodes=[s_id],
                detected_start=s_id,
            )

        # Multi-stop navigation
        if stops and len(stops) >= 3:
            res = multi_stop_route(self.campus, stops)
            if not res.path:
                return AgentResponse(
                    reply="I don't know.",
                    intent="unknown",
                    ai_mode="local-nlp",
                )
            stop_names = " -> ".join(self.campus.nodes[x].name for x in stops)
            steps_txt = "\n".join(f"{i+1}. {s}" for i, s in enumerate(res.directions))
            verified = (
                f"**Multi-Stop Route** ({stop_names}) using **{res.algorithm}**:\n"
                f"- **Total Distance**: {res.total_distance:.0f}m (~{res.estimated_walk_minutes:.1f} min walk)\n"
                f"- **Nodes Explored**: {res.nodes_explored}\n\n"
                f"**Step-by-step directions:**\n{steps_txt}"
            )
            ai_mode = "local-nlp"
            reply = verified
            if active_key:
                polished = self._llm_polish_reply(text, verified, active_provider, active_key)
                if polished:
                    reply = polished
                    ai_mode = active_provider

            self.last_location_id = stops[-1]
            return AgentResponse(
                reply=reply,
                intent="multi_stop",
                ai_mode=ai_mode,
                route=res.to_dict(self.campus),
                detected_start=stops[0],
                detected_goal=stops[-1],
            )

        # Standard A -> B navigation
        if s_id and g_id:
            res = run_search(self.campus, s_id, g_id)
            if not res.path:
                return AgentResponse(
                    reply="I don't know.",
                    intent="unknown",
                    ai_mode="local-nlp",
                )
            steps_txt = "\n".join(f"{i+1}. {s}" for i, s in enumerate(res.directions))
            verified = (
                f"**Route from {self.campus.nodes[s_id].name} to {self.campus.nodes[g_id].name}** "
                f"(Algorithm: **{res.algorithm}**, Heuristic: {res.heuristic_used}):\n"
                f"- **Distance**: {res.total_distance:.0f}m (~{res.estimated_walk_minutes:.1f} min walk)\n"
                f"- **Hops**: {res.hops} | **Nodes Explored**: {res.nodes_explored} | **Time**: {res.execution_time_ms:.3f} ms\n\n"
                f"**Directions:**\n{steps_txt}"
            )
            if note:
                verified += f"\n\n{note}"

            ai_mode = "local-nlp"
            reply = verified
            if active_key:
                polished = self._llm_polish_reply(text, verified, active_provider, active_key)
                if polished:
                    reply = polished
                    ai_mode = active_provider

            return AgentResponse(
                reply=reply,
                intent="navigate",
                ai_mode=ai_mode,
                route=res.to_dict(self.campus),
                detected_start=s_id,
                detected_goal=g_id,
            )

        # 5. Unsupported questions must not be answered by the LLM.
        return AgentResponse(
            reply="I don't know.",
            intent="unknown",
            ai_mode="local-nlp",
        )
