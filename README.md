# AWS UGMDU Nova Challenges 🚀

A series of 5 progressive AI agent challenges built with the **Strands Agents SDK** and **Amazon Nova Pro on AWS Bedrock**. Each challenge builds on the previous one, taking you from a simple local agent all the way to a production-ready MCP-powered chatbot.

---

## Challenges Overview

| # | Challenge | Key Concepts |
|---|-----------|-------------|
| 1 | First AI Agent | Strands SDK, Ollama (local LLM) |
| 2 | Adding Tools | Custom tools, AWS Bedrock, Nova Pro |
| 3 | Persistent Memory | FAISS vector store, mem0, embeddings |
| 4 | Full Agent | Tools + Memory + Streaming combined |
| 5 | CloudCFO (Innovate) | MCP servers, AWS Documentation & Pricing tools |

---

## Challenge 1 — Your First AI Agent

**Folder:** `April-2026/challenge-1-first-agent/`

Build a minimal agent that runs entirely locally using **Ollama** (no cloud needed).

**What it does:**
- Creates a `LLaMA 3.2` model instance via Ollama
- Wraps it in a Strands `Agent`
- Asks the agent a fun fact about Python and prints the response

**How to run:**
```bash
# Terminal 1 — start Ollama
ollama serve

# Terminal 2 — run the agent
cd April-2026/challenge-1-first-agent
python starter.py
```

---

## Challenge 2 — Adding Tools

**Folder:** `April-2026/challenge-2-tools/`

Give your agent real-world superpowers with three custom tools, powered by **Amazon Nova Pro on Bedrock**.

**Tools added:**
- 🧮 `calculator` — perform math calculations
- 🌤️ `weather` — fetch live weather for any city via `wttr.in`
- 🎂 `age_calculator` — calculate age from a birth date

**How to run:**
```bash
# Requires AWS credentials configured
aws configure

cd April-2026/challenge-2-tools
python starter.py
```

---

## Challenge 3 — Persistent Memory

**Folder:** `April-2026/challenge-3-memory/`

Give your agent a memory that **survives restarts** using a local FAISS vector store and **mem0**.

**What it does:**
- Stores facts about the user to disk (`./memory_store/`)
- Retrieves relevant memories using semantic search
- Uses Amazon Titan embeddings via Bedrock

**Tools added:**
- 🧠 `remember(fact)` — store a fact to long-term memory
- 🔍 `recall(query)` — search long-term memory semantically

**How to run:**
```bash
cd April-2026/challenge-3-memory
python starter.py
# Try: "Remember my name is Madhu and I love biryani"
# Quit and restart, then: "What's my name and what food do I like?"
```

---

## Challenge 4 — The Full Agent

**Folder:** `April-2026/challenge-4-full-agent/`

Combines **all tools, persistent memory, and streaming** into one powerful interactive agent.

**What it does:**
- All tools from Challenge 2 (calculator, weather, age_calculator)
- All memory tools from Challenge 3 (remember, recall)
- **Streaming callback** — responses print word-by-word as they generate
- Interactive chat loop

**How to run:**
```bash
cd April-2026/challenge-4-full-agent
python starter.py
# Try: "What's the weather in Delhi and how old is someone born 2000-01-01?"
# Try: "Remember my name is Madhu" then later "What's my name?"
```

---

## Challenge 5 — CloudCFO (Innovate) 💼

**Folder:** `April-2026/challenge-5-innovate-mcp-chatbot/`

The capstone challenge — a production-ready **AWS Bill Explainer** built for non-technical startup founders.

**What it does:**
- Accepts a pasted AWS bill and explains every service in plain English
- Flags cost concerns with ⚠️ and gives a bill health score (🟢/🟡/🔴)
- Suggests concrete savings opportunities ranked by estimated monthly saving
- Remembers the bill across the conversation for follow-up questions

**Stack:**
- **AWS Documentation MCP Server** — explains what each service actually is
- **AWS Pricing MCP Server** — benchmarks costs and finds savings opportunities
- **FAISS + mem0** — session memory for multi-turn conversations
- **Streaming** — responses print word-by-word

**How to run:**
```bash
# Requires uvx (install via: pip install uv)
cd April-2026/challenge-5-innovate-mcp-chatbot
python starter.py
# Paste your AWS bill when prompted, e.g.:
#   Amazon EC2 $47.32
#   Amazon RDS $89.10
#   AWS Data Transfer $23.80
```

---

## Setup

### Prerequisites

- Python 3.10+
- AWS account with Bedrock access (Nova Pro + Titan Embed enabled)
- AWS CLI configured (`aws configure`)
- Ollama installed (Challenge 1 only)
- `uvx` installed (Challenge 5 only — `pip install uv`)

### Install dependencies

```bash
cd April-2026
pip install -r requirements.txt
```

### AWS Bedrock model access

Make sure the following models are enabled in your AWS Bedrock console (us-east-1):

| Model | Used in |
|-------|---------|
| `us.amazon.nova-pro-v1:0` | Challenges 2, 3, 4 |
| `amazon.nova-pro-v1:0` | Challenge 5 |
| `amazon.titan-embed-text-v1` | Challenges 3, 4, 5 |

---

## Project Structure

```
nova_tasks/
├── April-2026/
│   ├── challenge-1-first-agent/
│   │   └── starter.py          # Local agent with Ollama
│   ├── challenge-2-tools/
│   │   └── starter.py          # Agent with calculator, weather, age tools
│   ├── challenge-3-memory/
│   │   └── starter.py          # Agent with persistent FAISS memory
│   ├── challenge-4-full-agent/
│   │   └── starter.py          # Full agent: tools + memory + streaming
│   ├── challenge-5-innovate-mcp-chatbot/
│   │   └── starter.py          # CloudCFO — AWS bill explainer via MCP
│   └── requirements.txt
└── README.md
```

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| [Strands Agents SDK](https://github.com/strands-agents/sdk-python) | Agent framework |
| Amazon Nova Pro (Bedrock) | LLM backbone |
| Amazon Titan Embed (Bedrock) | Semantic embeddings for memory |
| Ollama + LLaMA 3.2 | Local LLM (Challenge 1) |
| mem0 + FAISS | Persistent vector memory |
| MCP (Model Context Protocol) | External tool servers (Challenge 5) |
| wttr.in API | Live weather data |
