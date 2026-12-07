"""Interactive Terminal Mode for the Campus Navigation AI Bot.

Useful for quick testing, terminal demos, and assignment screenshots.
"""

from __future__ import annotations

from ai_agent import CampusNavigationAgent
from campus_graph import CampusMap


def main() -> None:
    campus = CampusMap()
    agent = CampusNavigationAgent(campus)

    print("=" * 64)
    print("   CAMPUS NAVIGATION AI BOT (CLI Mode)")
    print(f"   Loaded {len(campus.named_locations())} locations & {len(campus.edges)} road segments")
    print("=" * 64)
    print("Type a question (e.g. 'How do I get from Main Gate to Library?')")
    print("Commands: 'list', 'quit'\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        if user_input.lower() == "list":
            user_input = "list all locations"

        response = agent.handle_message(user_input)
        print(f"\nBot [{response.ai_mode}] >\n{response.reply}\n")


if __name__ == "__main__":
    main()
