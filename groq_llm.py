from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

print("Groq Agents")
print("-----------")
print("Type 'exit' to quit the program.")

messages=[
    {"role": "system", 
     "content": "You are a Insurance assistant."}
]

while True:
    user_input = input("User: ")
    if user_input.lower() == "exit":
        break

    messages.append({"role": "user", "content": user_input})

    print("\n Agent: ",end="",flush=True)
    
    stream=client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.7,
        stream=True
           )
    full_response=""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            content=chunk.choices[0].delta.content
            print(content,end="",flush=True)
            full_response+=content
    print("\n")
    
    messages.append({"role": "assistant", "content": full_response})


 
