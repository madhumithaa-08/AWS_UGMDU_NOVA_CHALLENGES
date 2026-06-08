"""
Challenge 2: Adding Tools to Your Agent
Give your agent a calculator, weather tool, and age calculator.
Model: Amazon Nova Pro via Bedrock

Instructions:
  1. Fill in the TODO sections below
  2. Run: python starter.py
  3. Needs AWS credentials configured (aws configure)
"""

import os
os.environ["BYPASS_TOOL_CONSENT"] = "true"

import requests
from datetime import date, datetime
from strands import Agent, tool
from strands_tools import calculator

MODEL = "us.amazon.nova-pro-v1:0"


# ============================================================
# TODO 1: Create a custom weather tool
# ============================================================

@tool
def weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: The name of the city to get weather for.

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


# ============================================================
# TODO 2: Create a custom age calculator tool
# ============================================================

@tool
def age_calculator(birth_date: str) -> str:
    """Calculate a person's age from their birth date.

    Args:
        birth_date: Date of birth in YYYY-MM-DD format (e.g. 2000-05-15).

    Returns:
        A string stating the person's age in years.
    """
    try:
        dob = datetime.strptime(birth_date, "%Y-%m-%d").date()
        today = date.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        return f"Age: {age} years old (born {birth_date})"
    except ValueError:
        return "Invalid date format. Please use YYYY-MM-DD (e.g. 1995-03-20)."


# ============================================================
# TODO 3: Create an agent with all tools
# ============================================================

agent = Agent(
    model=MODEL,
    tools=[calculator, weather, age_calculator],
    system_prompt=(
        "You are a helpful assistant with access to a calculator, "
        "a live weather tool, and an age calculator. "
        "Use the right tool for each question and give concise answers."
    ),
)


# ============================================================
# TODO 4: Test the agent with different questions
# ============================================================

# Test math
print("🧮 Math test:")
agent("What is 42 * 17?")

# Test weather
print("\n🌤️ Weather test:")
agent("What's the weather in Chennai?")

# Test age
print("\n🎂 Age test:")
agent("How old is someone born on 2000-05-15?")


print("\n✅ Challenge 2 complete!")
