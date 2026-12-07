import os
import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from langchain.agents import create_agent

# Model setup

load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    print("GROQ_API_KEY not found in environment variables. Please set it in the .env file.")
    sys.exit(1)
    
MODEL="openai/gpt-oss-120b"
llm=ChatGroq(   
    model=MODEL,
    temperature=0,
    max_retries=3,
    timeout=60,)

# Tools setup
@tool
def add(a:float, b:float) -> float:
    """Add two numbers."""
    return a + b
@tool

def multiply(a:float, b:float) -> float:
    """Multiply two numbers."""
    return a * b

# Fake data so the demo runs without an internet connection
orders = {
    "7781":{"status":"shipped","eta":"Thursday","city":"Chennai"},
    "7782":{"status":"delivered","eta":"Tuesday","city":"Bangalore"},
    "7783":{"status":"in_transit","eta":"Friday","city":"Hyderabad"}
}

weather={
    "Chennai":{"temp":"35C","condition":"sunny"},
    "Bangalore":{"temp":"28C","condition":"cloudy"},
    "Hyderabad":{"temp":"32C","condition":"sunny"}
}

@tool
def get_order_status(order_id:str) -> str:
    """Get the status of an order."""
    order = orders.get(order_id.strip())
    if order is None:
        return f"Order ID {order_id} not found."
    return f"Order ID {order_id} is {order['status']}. ETA: {order['eta']}. City: {order['city']}."

@tool
def get_weather(city:str) -> str:
    """Get the weather for a city."""
    return weather.get(city.strip(), f"Weather data for {city} not found.")

def header(title:str):
    print("\n" + "-"*len(title))
    print(title)
    print("-"*len(title))
    
# demo 1

def demo1_minimal_agent():
    header("Demo 1: Minimal Agent")
    agent=create_agent(
        model=llm,
        tools=[add, multiply],
        system_prompt="You are a precise calculator.Always use the tools for arithmetic;never compute in your head."
            )
    result=agent.invoke(
    {"messages":[{
        "role":"user",
        "content":"What is the sum of 3 and 5?"
    }]}
    )
    
       
    for message in result["messages"]:
        message.pretty_print()
        
# demo 2

def demo2_agent_with_memory():
    header("Demo 2: Aupport Agent with Memory")
    memory=InMemorySaver()
    agent=create_agent(
        model=llm,
        tools=[get_order_status, get_weather],
        system_prompt=(
            "You are a friendly support agent. You have access to the following tools: get_order_status and get_weather. "
            "if a tool returns no data, say so-do not make up an answer. "
        ),
        
        checkpointer=InMemorySaver(),
    )
    
    config={"configurable":{"thread_id":"customer-42"}}
    turn1=agent.invoke(
        {"messages":[
            {"role":"user",
             "content":"What is the status of my order 7781?"}]},
        config=config
    )
    
    print("\nTurn 1:")
    for message in turn1["messages"]:
        message.pretty_print()
        
    turn2=agent.invoke(
        {"messages":[

            {"role":"user","content":"How is the weather in Hyderabad?"},
            {"role":"user","content":"What was the order number I asked about?"}]},

        config=config
    )
    
    print("\nTurn 2:")
    for message in turn2["messages"]:
        message.pretty_print()
        
        
DEMOS={
    "1": demo1_minimal_agent,
    "2": demo2_agent_with_memory
}

if __name__=="__main__":
    choice=sys.argv[1:] or list(DEMOS)
    
    for key in choice:
        DEMOS[key]()
        
