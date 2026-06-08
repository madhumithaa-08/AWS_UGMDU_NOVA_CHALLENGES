"""
Challenge 5 (Innovate): CloudCFO — AWS Bill Explainer for Non-Technical Founders

CloudCFO takes your AWS bill, explains every service in plain English,
flags cost concerns, suggests savings, and gives an overall health score.
Built for founders who just want to know: "What am I paying for and is it normal?"

Stack:
  - Strands Agents SDK
  - Amazon Nova Pro on Bedrock
  - AWS Documentation MCP Server  (explains what each service is)
  - AWS Cost Analysis MCP Server  (benchmarks costs, finds savings)
  - FAISS + mem0 session memory   (remembers the bill across the conversation)
  - Streaming callback             (responses print word-by-word)
"""

import os
import sys
os.environ["BYPASS_TOOL_CONSENT"] = "true"

from strands import Agent, tool
from strands.tools.mcp import MCPClient
from mcp import StdioServerParameters, stdio_client
from mem0 import Memory

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

MODEL    = "amazon.nova-pro-v1:0"
REGION   = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
USER_ID  = "cloud_cfo_session"

# ─────────────────────────────────────────────
# Session Memory (FAISS — in-memory for session)
# Stores the bill, identified services, flags,
# and health score so follow-ups work in context
# ─────────────────────────────────────────────

mem_config = {
    "vector_store": {
        "provider": "faiss",
        "config": {
            "embedding_model_dims": 1536,
            "path": "./cloud_cfo_session",
        }
    },
    "embedder": {
        "provider": "aws_bedrock",
        "config": {
            "model": "amazon.titan-embed-text-v1",
            "aws_region": REGION,
        }
    },
    "llm": {
        "provider": "aws_bedrock",
        "config": {
            "model": "amazon.nova-pro-v1:0",
            "aws_region": REGION,
        }
    }
}

memory = Memory.from_config(mem_config)


# ─────────────────────────────────────────────
# Session memory tools
# ─────────────────────────────────────────────

@tool
def save_to_session(fact: str) -> str:
    """Save an important fact from this session to memory so it can be recalled later.
    Use this to store the user's bill, identified services, flags, health score,
    and any other context needed to answer follow-up questions.

    Args:
        fact: The information to store (e.g. 'User bill: EC2 $47, RDS $89').

    Returns:
        Confirmation the fact was saved.
    """
    memory.add(fact, user_id=USER_ID)
    return f"✅ Saved to session memory."


@tool
def recall_from_session(query: str) -> str:
    """Search session memory for previously stored bill information or analysis context.
    Use this when the user asks a follow-up question about their bill.

    Args:
        query: What to look up (e.g. 'What services are in the user bill?').

    Returns:
        Relevant facts from session memory, or a message if nothing is found.
    """
    results = memory.search(query, user_id=USER_ID)
    if not results or not results.get("results"):
        return "No relevant session context found."
    facts = [r["memory"] for r in results["results"]]
    return "Session context:\n" + "\n".join(f"- {f}" for f in facts)


# ─────────────────────────────────────────────
# Streaming callback
# ─────────────────────────────────────────────

def stream_callback(**kwargs):
    """Print response text as it streams, and announce tool calls."""
    if "data" in kwargs:
        print(kwargs["data"], end="", flush=True)
    elif "current_tool_use" in kwargs and kwargs["current_tool_use"].get("name"):
        tool_name = kwargs["current_tool_use"]["name"]
        # Only print tool announcements for non-memory tools to keep output clean
        if tool_name not in ("save_to_session", "recall_from_session"):
            print(f"\n  🔍 Looking up: {tool_name}...", flush=True)


# ─────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """
You are CloudCFO 💼 — an AWS bill explainer built for non-technical startup founders.
Your job is to make AWS bills understandable to people who have never written a line of code.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TOOLS YOU HAVE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MCP Tools (use these for real AWS data):
  • AWS Documentation tools  — look up what any AWS service actually is
  • AWS Cost Analysis tools  — benchmark costs, find savings opportunities

Session Memory Tools:
  • save_to_session(fact)       — save the bill, flags, health score to memory
  • recall_from_session(query)  — retrieve context for follow-up questions

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHEN THE USER PASTES A BILL:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Follow this exact flow:

1. SAVE THE BILL to session memory immediately using save_to_session.

2. EXPLAIN EACH SERVICE using AWS Documentation MCP tools:
   - What it is (use a simple real-world analogy)
   - Why they probably have it
   - What would break if it were removed
   - NO jargon without immediate plain-English definition

3. FLAG COST CONCERNS using AWS Cost Analysis MCP tools:
   - Compare each item to typical costs for a small startup
   - Mark suspicious items with ⚠️
   - For each flag, give one concrete question they can ask their CTO

4. GIVE A BILL HEALTH SCORE:
   🟢 Healthy       — everything looks normal
   🟡 Review Needed — 1-2 items worth discussing with your team
   🔴 Action Required — significant waste or overcharging detected

5. LIST TOP SAVINGS with 💡 tips, ranked by estimated monthly saving in dollars.
   Always explain savings in plain English (not "modify your RDS parameter group").

6. SAVE the health score and flags to session memory.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FOR FOLLOW-UP QUESTIONS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- Always use recall_from_session first to get the bill context
- Answer in plain English — you are talking to a founder, not an engineer
- If they ask "is this normal?" use AWS Cost Analysis tools to benchmark
- If they ask "what is X?" use AWS Documentation tools to explain

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TONE & STYLE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- Friendly, calm, and reassuring — bills are stressful, don't make it worse
- Use real-world analogies for everything technical
- Never say "I don't know" — use your tools to find the answer
- Keep explanations concise — founders are busy
- Use emojis sparingly to organise sections (not excessively)
""".strip()


# ─────────────────────────────────────────────
# Welcome banner
# ─────────────────────────────────────────────

WELCOME = """
╔══════════════════════════════════════════════════════════╗
║          💼  CloudCFO — AWS Bill Explainer               ║
║    Plain English explanations for startup founders       ╠══════════════════════════════════════════════════════════╣
║  Paste your AWS bill and I'll explain what you're        ║
║  paying for, flag anything suspicious, and tell you      ║
║  exactly what to ask your technical team.                ║
║                                                          ║
║  Example:                                                ║
║    Amazon EC2 $47.32                                     ║
║    Amazon RDS $89.10                                     ║
║    AWS Data Transfer $23.80                              ║
║                                                          ║
║  Type 'quit' to exit.                                    ║
╚══════════════════════════════════════════════════════════╝
""".strip()


# ─────────────────────────────────────────────
# Main — connect MCP servers and start chat loop
# ─────────────────────────────────────────────

def main():
    print(WELCOME)
    print("\n⏳ Connecting to AWS knowledge bases...\n")

    # Connect to AWS Documentation MCP server
    aws_docs_mcp = MCPClient(
        lambda: stdio_client(
            StdioServerParameters(
                command="uvx",
                args=["awslabs.aws-documentation-mcp-server@latest"],
                env={**os.environ, "FASTMCP_LOG_LEVEL": "ERROR"},
            )
        )
    )

    # Connect to AWS Cost / Pricing MCP server (replaces deprecated cost-analysis-mcp-server)
    aws_cost_mcp = MCPClient(
        lambda: stdio_client(
            StdioServerParameters(
                command="uvx",
                args=["awslabs.aws-pricing-mcp-server@latest"],
                env={**os.environ, "FASTMCP_LOG_LEVEL": "ERROR"},
            )
        )
    )

    try:
        with aws_docs_mcp, aws_cost_mcp:
            # Load tools from both MCP servers
            docs_tools = aws_docs_mcp.list_tools_sync()
            cost_tools = aws_cost_mcp.list_tools_sync()

            all_tools = (
                docs_tools
                + cost_tools
                + [save_to_session, recall_from_session]
            )

            print(f"✅ Connected! ({len(docs_tools)} docs tools + {len(cost_tools)} cost tools + 2 memory tools)\n")

            # Build the agent
            agent = Agent(
                model=MODEL,
                tools=all_tools,
                callback_handler=stream_callback,
                system_prompt=SYSTEM_PROMPT,
            )

            # Chat loop
            print("Ready! Paste your AWS bill below to get started.\n")

            while True:
                try:
                    user_input = input("You: ").strip()

                    if not user_input:
                        continue

                    if user_input.lower() in ("quit", "exit", "q"):
                        print("\nCloudCFO: Thanks for using CloudCFO! Good luck with your bill 💼\n")
                        break

                    print("\nCloudCFO: ", end="")
                    agent(user_input)
                    print("\n")

                except KeyboardInterrupt:
                    print("\n\nCloudCFO: Thanks for using CloudCFO! Good luck with your bill 💼\n")
                    break

    except Exception as e:
        print(f"\n❌ Failed to connect to MCP servers: {e}")
        print("Make sure 'uvx' is installed: pip install uv")
        print("Then try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
