"""
Xindu Tool Use
==============

Cookbook example for `xindu/tool_use.py`.
"""

import asyncio

from agno.agent import Agent
from agno.models.xindu import Xindu
from agno.tools.websearch import WebSearchTools

# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------

agent = Agent(
    model=Xindu(id="gpt-5.4-mini"),
    tools=[WebSearchTools()],
    markdown=True,
)

# You can also select the provider by string, which resolves to the same class:
# agent = Agent(model="xindu:gpt-5.4-mini", tools=[WebSearchTools()], markdown=True)

# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # --- Sync ---
    agent.print_response("What's the latest news about AI?")

    # --- Sync + Streaming ---
    agent.print_response("What's the current weather in Tokyo?", stream=True)

    # --- Async ---
    asyncio.run(agent.aprint_response("What are the top stories on Hacker News today?"))

    # --- Async + Streaming ---
    asyncio.run(
        agent.aprint_response(
            "Search for the latest developments in quantum computing and summarize them",
            stream=True,
        )
    )
