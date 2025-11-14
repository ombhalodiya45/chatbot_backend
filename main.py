import os
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Read Groq API key
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise RuntimeError("ERROR: Please set GROQ_API_KEY in your .env file")

# Groq Base URL
BASE_URL = "https://api.groq.com/openai/v1"

# Initialize FastAPI
app = FastAPI(title="Groq LLM Chat API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to frontend URL after deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request & Response Models
class MessageIn(BaseModel):
    message: str

class MessageOut(BaseModel):
    response: str

# Health Check
@app.get("/")
async def root():
    return {"message": "Backend is running successfully!"}

# Chat Endpoint
@app.post("/generate", response_model=MessageOut)
async def generate(msg: MessageIn):

    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Respond in plain text only."},
            {"role": "user", "content": msg.message}
        ],
        "temperature": 1,
        "max_completion_tokens": 512
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            groq_response = await client.post(
                f"{BASE_URL}/chat/completions",
                json=payload,
                headers=headers
            )
    except httpx.ReadTimeout:
        raise HTTPException(status_code=504, detail="Groq API timeout")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    print("Groq API Response:", groq_response.text)

    if groq_response.status_code != 200:
        raise HTTPException(
            status_code=groq_response.status_code,
            detail=f"Groq API Error: {groq_response.text}"
        )

    try:
        data = groq_response.json()
        reply_text = data["choices"][0]["message"]["content"]
    except Exception:
        reply_text = "Error: Could not read response from Groq model."

    # Clean markdown
    reply_text = re.sub(r"[#>*`]+", "", reply_text).strip()

    return MessageOut(response=reply_text)
