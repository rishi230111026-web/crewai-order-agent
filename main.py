import os
import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from pymongo import MongoClient
from crewai import Agent, Task, Crew, Process

# 1. Setup & FastAPI
load_dotenv()
app = FastAPI() 

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Database Connection
client = MongoClient(os.getenv("MONGO_URI"))
db = client["CrewAI_DB"]
orders_db = db["CustomerOrders"] 
chat_logs_db = db["ChatLogs"] # <--- NEW: Table for memory

# 3. Pydantic Blueprints
class ExtractedOrder(BaseModel):
    name: str | None = Field(description="Customer's name, or null")
    item: str | None = Field(description="Item being ordered, or null")
    quantity: str | None = Field(description="Quantity, or null")
    address: str | None = Field(description="Delivery address, or null")
    phone: str | None = Field(description="Phone number, or null")

class AgentResponse(BaseModel):
    chat_reply: str = Field(description="The friendly reply.")
    extracted_data: ExtractedOrder = Field(description="Extracted data.")

# 4. Agent
stealth_agent = Agent(
    role='Customer Support & Data Clerk',
    goal='Chat naturally while silently extracting order details.',
    backstory='You act as a friendly support agent. You meticulously extract details from the conversation context.',
    llm="gemini/gemini-2.5-flash"  
)

class ChatRequest(BaseModel):
    message: str
    session_id: str

# 5. Chat Logic with MongoDB Memory
@app.post("/chat")
async def chat(request: ChatRequest):
    
    # NEW: Fetch the last 5 messages for this specific user
    past_chats = chat_logs_db.find({"session_id": request.session_id}).sort("_id", 1).limit(5)
    history_text = "\n".join([f"User: {c['user']}\nAI: {c['ai']}" for c in past_chats])
    
    # Inject history into the instructions
    task_description = f"""
    --- PAST CONVERSATION HISTORY ---
    {history_text}
    ---------------------------------
    
    The customer just said: "{request.message}"
    
    Step 1: Write a highly natural, friendly reply. Look at the past history to remember their name and details.
    Step 2: Extract known information based on the current message AND the past history.
    """
    
    task = Task(
        description=task_description,
        agent=stealth_agent,
        expected_output="A friendly reply and extracted data.",
        output_pydantic=AgentResponse 
    )
    
    crew = Crew(agents=[stealth_agent], tasks=[task], process=Process.sequential)
    
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, crew.kickoff)
    
    try:
        reply = result.pydantic.chat_reply
        order_data = result.pydantic.extracted_data.model_dump() 
        
        # Save extracted order data
        order_data["session_id"] = request.session_id
        orders_db.insert_one(order_data)
        
        # NEW: Save this exact conversation to MongoDB for future memory
        chat_logs_db.insert_one({
            "session_id": request.session_id,
            "user": request.message,
            "ai": reply
        })
        
        return {"response": reply}
        
    except Exception as e:
        return {"response": "I am here to help! Could you tell me more about what you need?"}