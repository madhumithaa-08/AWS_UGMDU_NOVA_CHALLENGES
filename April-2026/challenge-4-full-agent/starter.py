"""
Challenge 4: The Full Agent — Tools + Memory + Streaming
Combine everything into one powerful agent.
Model: Amazon Nova Pro via Bedrock

Instructions:
  1. Run: python starter.py
  2. Have a full conversation using all tools!
"""

import os
os.environ["BYPASS_TOOL_CONSENT"] = "true"

import requests
from datetime import date, datetime
from mem0 import Memory

MODEL = "us.amazon.nova-pro-v1:0"


# ============================================================
# TODO 1: Imports
# ============================================================

from strands import Agent, tool
from strands_tools import calculator


# ============================================================
# TODO 2: Set up persistent memory (same as Challenge 3)
# ============================================================

config = {
    "vector_store": {
        "provider": "faiss",
        "config": {
            "embedding_model_dims": 1536,
            "path": "./memory_store",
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
# TODO 3: Streaming callback handler — NEW in this challenge
# ============================================================

def stream_callback(**kwargs):
    """Called for every chunk the agent streams back.
    - 'data' key    → a piece of the response text, print it immediately
    - 'current_tool_use' key → agent is about to use a tool, announce it
    """
    if "data" in kwargs:
        print(kwargs["data"], end="", flush=True)
    elif "current_tool_use" in kwargs and kwargs["current_tool_use"].get("name"):
        print(f"\n🔧 Using tool: {kwargs['current_tool_use']['name']}")


# ============================================================
# TODO 4: All custom tools — weather, age_calculator, remember, recall
# ============================================================

@tool
def weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: The name of the city to check weather for.

    Returns:
        A string describing the current weather conditions.
    """
    try:
        url = f"https://wttr.in/{city}?format=j1"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        current = data["current_condition"][0]
        temp_c = current["temp_C"]
        feels_like = current["FeelsLikeC"]
        desc = current["weatherDesc"][0]["value"]
        humidity = current["humidity"]

        return (
            f"Weather in {city}: {desc}, {temp_c}°C "
            f"(feels like {feels_like}°C), humidity {humidity}%"
        )
    except Exception as e:
        return f"Could not fetch weather for {city}: {e}"


@tool
def age_calculator(birth_date: str) -> str:
    """Calculate a person's age from their birth date.

    Args:
        birth_date: Date of birth in YYYY-MM-DD format (e.g. 2000-05-15).

    Returns:
        A string stating the calculated age in years.
    """
    try:
        dob = datetime.strptime(birth_date, "%Y-%m-%d").date()
        today = date.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        return f"Age: {age} years old (born {birth_date})"
    except ValueError:
        return "Invalid date format. Please use YYYY-MM-DD (e.g. 1995-03-20)."


@tool
def remember(fact: str) -> str:
    """Store a fact or preference about the user into long-term memory.

    Args:
        fact: The information to remember (e.g. 'User loves biryani').

    Returns:
        Confirmation that the fact was stored.
    """
    memory.add(fact, user_id=USER_ID)
    return f"✅ Stored: '{fact}'"


@tool
def recall(query: str) -> str:
    """Search long-term memory for information related to a query.

    Args:
        query: What to look up (e.g. 'What is the user's favourite food?').

    Returns:
        Relevant facts retrieved from memory.
    """
    results = memory.search(query, user_id=USER_ID)
    if not results or not results.get("results"):
        return "No relevant memories found."
    facts = [r["memory"] for r in results["results"]]
    return "From memory:\n" + "\n".join(f"- {f}" for f in facts)


# ============================================================
# TODO 5: Create the full agent — everything combined
# ============================================================

agent = Agent(
    model=MODEL,
    tools=[calculator, weather, age_calculator, remember, recall],
    callback_handler=stream_callback,   # ← streaming plugged in here
    system_prompt=(
        "You are a fun and capable personal assistant 🤖 with superpowers:\n"
        "  🧮 calculator     — do any math calculation\n"
        "  🌤️  weather        — check live weather for any city\n"
        "  🎂 age_calculator  — calculate age from a birth date\n"
        "  🧠 remember        — store facts about the user to long-term memory\n"
        "  🔍 recall          — search long-term memory for stored facts\n\n"
        "Always use the right tool for the job. Be concise, friendly, "
        "and use emojis. Confirm every time you store a memory."
    ),
)


# ============================================================
# TODO 6: Interactive chat loop
# ============================================================

print("🤖 Full Agent Ready! Type 'quit' to exit.")
print("Try: 'What's the weather in Delhi and how old is someone born 2000-01-01?'")
print("Try: 'Remember my name is Madhu' then later 'What's my name?'\n")

while True:
    try:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye! 👋")
            break

        print("\nAgent: ", end="")
        agent(user_input)
        print("\n")   # newline after the stream finishes

    except KeyboardInterrupt:
        print("\nBye! 👋")
        break

print("\n✅ Challenge 4 complete! 🏆")
