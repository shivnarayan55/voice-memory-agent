from dotenv import load_dotenv
from openai import OpenAI
from openai.helpers import LocalAudioPlayer
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from typing import Optional
from mem0 import Memory
import speech_recognition as sr
import requests
import asyncio
import json
import os

load_dotenv()

# ── Clients ────────────────────────────────────────────────────────────────────
client       = OpenAI()
async_client = AsyncOpenAI()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ── Mem0 Config (Vector + Graph Memory) ───────────────────────────────────────
mem0_config = {
    "version": "v1.1",
    "enable_graph": True,

    "embedder": {
        "provider": "openai",
        "config": {
            "api_key": OPENAI_API_KEY,
            "model": "text-embedding-3-small"
        }
    },

    "llm": {
        "provider": "openai",
        "config": {
            "api_key": OPENAI_API_KEY,
            "model": "gpt-4o-mini"
        }
    },

    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": os.getenv("NEO4J_URI"),
            "username": os.getenv("NEO4J_USERNAME"),
            "password": os.getenv("NEO4J_PASSWORD")
        }
    },

    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333
        }
    }
}

mem_client = Memory.from_config(mem0_config)
USER_ID = "shiv"

# ── TTS ────────────────────────────────────────────────────────────────────────
async def tts(speech: str):
    async with async_client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="coral",
        instructions="Always speak in a cheerful manner with full of delight and happiness",
        input=speech,
        response_format="pcm",
    ) as response:
        await LocalAudioPlayer().play(response)


# ── Tools ──────────────────────────────────────────────────────────────────────
def get_weather(city: str):
    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    response = requests.get(url)
    if response.status_code == 200:
        return f"The weather in {city} is {response.text}"
    return "Something went wrong"


def run_command(cmd: str):
    result = os.system(cmd)
    return result


available_tools = {
    "get_weather": get_weather,
    "run_command": run_command,
}


# ── Pydantic Output Schema ─────────────────────────────────────────────────────
class MyOutputFormat(BaseModel):
    step:    str            = Field(..., description="PLAN | TOOL | OUTPUT")
    content: Optional[str] = Field(None, description="Content for PLAN or OUTPUT step")
    tool:    Optional[str] = Field(None, description="Tool name to call")
    input:   Optional[str] = Field(None, description="Input for the tool")


# ── System Prompt builder (injected with memories each turn) ──────────────────
def build_system_prompt(memories: list[str]) -> str:
    memory_context = "\n".join(memories) if memories else "No prior memory found."
    return f"""
    You are a helpful and cheerful AI Voice Assistant with persistent memory of past conversations.

    Here is what you remember about the user from past interactions:
    {memory_context}

    Use this context to give personalized, context-aware responses.

    You work on START, PLAN and OUTPUT steps using chain of thought reasoning.
    You need to first PLAN what needs to be done. The PLAN can be multiple steps.
    Once you think enough PLAN has been done, finally you can give an OUTPUT.
    You can also call a tool if required from the list of available tools.
    For every tool call, wait for the OBSERVE step which is the output from the called tool.

    Rules:
    - Strictly follow the given JSON output format
    - Only run one step at a time
    - Sequence: START → PLAN (multiple times) → OUTPUT

    Output JSON Format:
    {{ "step": "START" | "PLAN" | "OUTPUT" | "TOOL", "content": "string", "tool": "string", "input": "string" }}

    Available Tools:
    - get_weather(city: str): Takes city name and returns weather info.
    - run_command(cmd: str): Takes a Linux command and executes it on the user's system.
    """


# ── STT Setup ─────────────────────────────────────────────────────────────────
r = sr.Recognizer()

# ── Main Loop ─────────────────────────────────────────────────────────────────
with sr.Microphone() as source:
    r.adjust_for_ambient_noise(source)
    r.pause_threshold = 2

    print("🎙️  Voice Memory Agent Ready. Speak to begin...\n")

    while True:
        # 1. Listen
        print("🎤  Listening...")
        audio = r.listen(source)

        # 2. Speech → Text
        print("⚙️   Processing audio (STT)...")
        user_query = r.recognize_google(audio)
        print(f"🗣️  You said: {user_query}\n")

        # 3. Fetch relevant memories
        search_result = mem_client.search(
            query=user_query,
            filters={"user_id": USER_ID}
        )
        memories = [
            f"Memory: {mem.get('memory')}"
            for mem in search_result.get("results", [])
        ]
        print(f"🧠  Found {len(memories)} relevant memories")

        # 4. Build message history with memory-injected system prompt
        message_history = [
            {"role": "system", "content": build_system_prompt(memories)},
            {"role": "user",   "content": user_query},
        ]

        # 5. Agentic Chain of Thought loop
        final_output = None
        while True:
            response = client.chat.completions.parse(
                model="gpt-4.1",
                response_format=MyOutputFormat,
                messages=message_history
            )

            raw_result    = response.choices[0].message.content
            parsed_result = response.choices[0].message.parsed
            message_history.append({"role": "assistant", "content": raw_result})

            if parsed_result.step == "PLAN":
                print(f"🧠  {parsed_result.content}")
                continue

            if parsed_result.step == "TOOL":
                tool_name  = parsed_result.tool
                tool_input = parsed_result.input
                print(f"🛠️   Calling tool: {tool_name}({tool_input})")

                tool_response = available_tools[tool_name](tool_input)
                print(f"🛠️   Tool result: {tool_response}")

                message_history.append({
                    "role": "developer",
                    "content": json.dumps({
                        "step":   "OBSERVE",
                        "tool":   tool_name,
                        "input":  tool_input,
                        "output": tool_response
                    })
                })
                continue

            if parsed_result.step == "OUTPUT":
                final_output = parsed_result.content
                print(f"🤖  AI: {final_output}\n")
                asyncio.run(tts(speech=final_output))
                break

        # 6. Save conversation to memory (Vector + Graph)
        if final_output:
            mem_client.add(
                user_id=USER_ID,
                messages=[
                    {"role": "user",      "content": user_query},
                    {"role": "assistant", "content": final_output}
                ]
            )
            print("💾  Memory saved.\n")