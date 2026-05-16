# 🎙️ AI Voice Memory Agent

A voice-driven agentic AI assistant that **listens**, **thinks**, **acts**, and **remembers** — powered by OpenAI GPT-4.1, Mem0, Qdrant, and Neo4j.

---

## 🧠 What It Does

Most AI assistants forget you the moment a conversation ends. This one doesn't.

This project combines four advanced AI concepts into a single, continuously running voice agent:

- **🎤 Voice I/O** — Speak to it, it speaks back (STT + TTS)
- **🧠 Chain of Thought Reasoning** — Thinks step by step before responding
- **🛠️ Tool Calling** — Can fetch real weather data or run system commands
- **💾 Persistent Memory** — Remembers you across sessions using Vector + Graph storage

---

## 🏗️ Architecture

```
🎤 Microphone Input
       ↓
  Speech-to-Text (Google STT)
       ↓
  Fetch Relevant Memories (Qdrant + Neo4j via Mem0)
       ↓
  Inject Memory into System Prompt
       ↓
  ┌─────────────────────────────────┐
  │   Chain of Thought Loop         │
  │   PLAN → PLAN → PLAN → OUTPUT   │
  │         ↕ (if needed)           │
  │       TOOL CALL                 │
  │   (weather API / run_command)   │
  └─────────────────────────────────┘
       ↓
  Text-to-Speech Response (OpenAI TTS)
       ↓
  Save Conversation to Memory (Qdrant + Neo4j)
       ↓
  🔁 Loop
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| LLM | OpenAI GPT-4.1 |
| Embeddings | OpenAI text-embedding-3-small |
| Memory Layer | Mem0 |
| Vector Store | Qdrant (semantic memory) |
| Graph Store | Neo4j (relationship memory) |
| STT | SpeechRecognition + Google |
| TTS | OpenAI gpt-4o-mini-tts |
| Output Schema | Pydantic |

---

## 🔑 Core Concepts

### 1. Chain of Thought Prompting
The agent doesn't jump straight to an answer. It reasons through a structured PLAN → OUTPUT loop, making its thinking transparent and reliable.

```json
{ "step": "PLAN", "content": "User is asking about weather in Delhi" }
{ "step": "PLAN", "content": "I have a get_weather tool available" }
{ "step": "TOOL", "tool": "get_weather", "input": "delhi" }
{ "step": "OUTPUT", "content": "It's currently 28°C and cloudy in Delhi." }
```

### 2. Tool Calling
The agent can call real tools mid-reasoning and wait for results before continuing.

```python
available_tools = {
    "get_weather": get_weather,   # Fetches live weather via wttr.in
    "run_command": run_command,   # Executes Linux system commands
}
```

### 3. Dual-Layer Persistent Memory
Uses two types of memory stores, each serving a different purpose:

- **Qdrant (Vector Store)** — Stores embeddings of past conversations. Used for semantic similarity search — finds memories *related* to what the user is saying now.
- **Neo4j (Graph Store)** — Stores relationships between entities. Remembers facts like *"Shiv works at Axis Bank"* or *"Shiv likes Python"* as connected nodes.

Together via **Mem0**, they give the agent both fuzzy recall and structured knowledge about the user.

### 4. Voice I/O
- **STT**: Captures microphone input and converts to text using Google Speech Recognition
- **TTS**: Converts the agent's final response to cheerful speech using OpenAI's streaming TTS API

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Qdrant running locally (`localhost:6333`)
- Neo4j AuraDB instance (or local)
- OpenAI API key

### Installation

```bash
git clone https://github.com/yourusername/voice-memory-agent.git
cd voice-memory-agent
pip install -r requirements.txt
```

### Environment Setup

Create a `.env` file in the root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Update Neo4j credentials in `voice_memory_agent.py`:

```python
"graph_store": {
    "provider": "neo4j",
    "config": {
        "url": "your_neo4j_url",
        "username": "neo4j",
        "password": "your_password"
    }
}
```

### Run Qdrant (Docker)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### Run the Agent

```bash
python voice_memory_agent.py
```

---

## 📦 Requirements

```
openai
mem0ai
qdrant-client
neo4j
speechrecognition
pyaudio
pydantic
requests
python-dotenv
```

---

## 💬 Example Interaction

```
🎤 You:  "What's the weather like in Mumbai?"

🧠 PLAN: User wants weather info for Mumbai
🧠 PLAN: I have get_weather tool available
🛠️ TOOL: get_weather(mumbai)
🛠️ Result: The weather in Mumbai is Partly cloudy +31°C
🧠 PLAN: Got the result, ready to respond

🤖 AI:  "Mumbai is looking warm today — partly cloudy at 31°C!
         Great weather if you're heading out."

💾 Memory saved.
```

---

## 🗺️ Roadmap

- [ ] Add more tools (Google Search, Calendar, News)
- [ ] Multi-user memory support
- [ ] Web UI with conversation history
- [ ] RAG pipeline for document-aware responses
- [ ] WhatsApp / Telegram integration

---

## 👤 Author

**Shiv Narayan**  
Software Developer | Axis Bank  
[LinkedIn](https://linkedin.com/in/shivnarayan26) · [GitHub](https://github.com/yourusername)

---

## 📄 License

MIT License — feel free to use, modify, and build on this.
