from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from main import ask_ai, load_memory, save_memory
app = FastAPI()
@app.get("/")
def home():
    return {"message": "AI Chatbot API is running!"}
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "https://ai-chat-e4gn.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    question: str
    mode: str = "general"



# Load conversation memory
messages = load_memory()


@app.post("/api/chat/")
def chat_endpoint(request: ChatRequest):

    question = request.question.strip()

    if not question:
        return {"error": "Question cannot be empty"}

    answer = ask_ai(question, messages)

    messages.append({
        "role": "user",
        "content": question
    })

    messages.append({
        "role": "assistant",
        "content": answer
    })

    save_memory(messages)

    return {"answer": answer}

mode: str = "general"
