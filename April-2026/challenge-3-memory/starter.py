"""
Challenge 3: Agent with Persistent Memory
Give your agent memory that survives restarts using FAISS.
Model: Amazon Nova Pro via Bedrock

Instructions:
  1. Run: python starter.py
  2. Store some facts, then quit and restart to verify persistence
"""

import os
os.environ["BYPASS_TOOL_CONSENT"] = "true"

from strands import Agent, tool
from mem0 import Memory

MODEL = "us.amazon.nova-pro-v1:0"

# ============================================================
# Set up mem0 with local FAISS vector store
# No external services needed — stores everything on disk
# ============================================================

config = {
    "vector_store": {
        "provider": "faiss",
        "config": {
            "embedding_model_dims": 1536,
            "path": "./memory_store",   # folder where memories are saved on disk
        }
    },
    "embedder": {
        "provider": "aws_bedrock",
        "config": {
            "model": "amazon.titan-embed-text-v1",
            "aws_region": os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        }
    },
    "llm": {
        "provider": "aws_bedrock",
        "config": {
            "model": "us.amazon.nova-pro-v1:0",
            "aws_region": os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        }
    }
}

memory = Memory.from_config(config)
USER_ID = "madhu"

# ============================================================
# Build memory tools manually using @tool decorator
# ============================================================

@tool
def remember(fact: str) -> str:
    """Store a fact or preference about the user into long-term memory.

    Args:
        fact: The information to remember (e.g. 'User's name is Madhu').

    Returns:
        Confirmation that the fact was stored.
    """
    memory.add(fact, user_id=USER_ID)
    return f"✅ Stored: '{fact}'"


@tool
def recall(query: str) -> str:
    """Search long-term memory for information related to the query.

    Args:
        query: What to search for (e.g. 'What is the user's name?').

    Returns:
        Relevant facts found in memory, or a message if nothing was found.
    """
    results = memory.search(query, user_id=USER_ID)
    if not results or not results.get("results"):
        return "No relevant memories found."
    facts = [r["memory"] for r in results["results"]]
    return "From memory:\n" + "\n".join(f"- {f}" for f in facts)


# ============================================================
# Create the agent with our custom memory tools
# ============================================================

agent = Agent(
    model=MODEL,
    tools=[remember, recall],
    system_prompt=(
        "You are a helpful personal assistant with long-term memory.\n"
        "You have two memory tools:\n"
        "  - remember(fact): call this when the user asks you to remember something\n"
        "  - recall(query): call this when the user asks about something from the past\n\n"
        "Always use these tools — never guess from your own knowledge. "
        "Confirm every time you store something."
    ),
)

# ============================================================
# Interactive chat loop
# ============================================================

print("🧠 Memory Agent Ready!")
print("Try: 'Remember that my name is Madhu and I love biryani'")
print("Then: 'What's my name and what food do I like?'")
print("Type 'quit' to exit.\n")

while True:
    try:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye! 👋")
            break

        response = agent(user_input)
        print(f"Agent: {response}\n")

    except KeyboardInterrupt:
        print("\nBye! 👋")
        break

print("\n✅ Challenge 3 complete!")
