import asyncio
import os
from agents import Agent, Runner
from dotenv import load_dotenv

load_dotenv()

async def test_memory():
    # Simple agent that just echoes or answers
    agent = Agent(
        name="MemoryBot",
        instructions="You are a helpful assistant. Remember what the user tells you."
    )
    
    print("--- Turn 1 ---")
    result1 = await Runner.run(
        starting_agent=agent,
        input="My name is James Bond."
    )
    print(f"Bot: {result1.final_output}")
    print(f"Result ID: {result1.last_response_id}")
    
    print("\n--- Turn 2 ---")
    # Try chaining with previous_response_id
    result2 = await Runner.run(
        starting_agent=agent,
        input="What is my name?",
        previous_response_id=result1.last_response_id
    )
    print(f"Bot: {result2.final_output}")

    print("\n--- Turn 3 (New Session) ---")
    # Start fresh
    result3 = await Runner.run(
        starting_agent=agent,
        input="What is my name?"
    )
    print(f"Bot: {result3.final_output}")

if __name__ == "__main__":
    asyncio.run(test_memory())
