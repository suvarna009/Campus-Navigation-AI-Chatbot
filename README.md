# Campus Navigation AI Bot

An interactive AI-powered college campus navigation system built directly from your hand-drawn campus map. Designed for an **Artificial Intelligence course assignment**, it combines **A\* Shortest-Path Search** with a **conversational NLP + optional LLM (Gemini / OpenAI) chatbot** and an **interactive SVG map**.

---

## Key AI Concepts Demonstrated

1. **Knowledge Representation (Weighted Campus Graph)** — `campus_graph.py`
   - Models **21 named campus landmarks** (including *Main Gate*, *2-Wheeler & 4-Wheeler Parking*, *Mechanical Workshop*, *Badminton Court*, *Academic Block*, *Founders Statue*, *Principal Office*, *Administrative Office*, *Can Express*, *Library*, *MBA and MCA*, *Faculty Parking*, *Prathighnya Canteen*, *Bus Parking*, *Ground*, *Auditorium*, *Can Cafe*, *Boys Hostel*, *Girls Hostel (West)*, and *Girls Hostel (East)*) plus **12 road junctions**.
   - Undirected edges encode Euclidean distances along roads, curved faculty lanes, and open footpaths to the Ground.

2. **AI Shortest-Path Search** — `search_algorithms.py`
   - **A\* Search**: Minimizes $f(n) = g(n) + h(n)$ using an admissible & consistent **Euclidean distance heuristic** $h(n)$ to guarantee the shortest path.
   - Includes **Multi-Stop Routing** (`via` waypoints) and **Nearest Facility Search** (category-based semantic routing).

3. **Hybrid NLP + LLM Chatbot** — `ai_agent.py`
   - **Zero-API-Key Offline Mode**: Built-in NLP parser handles natural queries, aliases (`principle office`, `bike parking`, `hungry`), multi-stop waypoints, and turn-by-turn direction generation.
   - **Optional Live LLM Mode (Google Gemini / OpenAI)**: Add a `GEMINI_API_KEY` (via `.env` or the UI's **AI / LLM Key** modal) to enable LLM-powered intent extraction & natural phrasing **grounded strictly in verified graph search results** (zero hallucinated paths).

---

## Project Structure

```text
campus-nav-bot/
├── campus_graph.py          # Campus nodes, edges, aliases & turn-by-turn directions
├── search_algorithms.py     # A* shortest-path search, multi-stop & nearest-category
├── ai_agent.py              # Hybrid NLP + optional Gemini/OpenAI conversational agent
├── server.py                # Python stdlib HTTP + JSON API server (zero pip deps)
├── cli.py                   # Interactive terminal chatbot mode
├── static/
│   ├── index.html           # Interactive map + chatbot UI
│   ├── styles.css           # Responsive dark UI styling
│   └── app.js               # SVG map renderer, search exploration animation & chat
└── tests/
    └── test_navigation.py   # Unit tests for graph connectivity, A* optimality & NLP
```

---

## How to Run

### 1. Start the Web App (Recommended)
No external packages are required — uses pure Python 3 standard library:

```bash
python server.py
```

Then open **http://127.0.0.1:8000** in your browser.

### 2. Optional: Enable Google Gemini API
Create a `.env` file in `campus-nav-bot/` (or click **AI / LLM Key** inside the web UI):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Terminal (CLI) Mode
```bash
python cli.py
```

### 4. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## Example Prompts for Your Assignment Demo

- *"How do I go from Main Gate to Library?"*
- *"I'm at Boys Hostel and hungry, where should I eat?"*
- *"Route from Main Gate to Auditorium via Prathighnya Canteen"*
- *"Where can I park my bike?"*
- *"What is near Principal Office?"*
- *"List all locations"*
