
from pathlib import Path
import json
import os
import requests


# ==================================
# MODEL CONFIGURATION
# ==================================

MODEL = "qwen3:1.7b"

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "raw"

MEMORY_FILE = DATA_DIR / "chat_history.json"

MAX_HISTORY_MESSAGES = 10


# ==================================
# SYSTEM PROMPT
# ==================================


SYSTEM_PROMPT = """
You are a reliable, intelligent and conversational AI assistant.

ANSWERING RULES:

1. Always understand the user's question before answering.
2. Follow the user's requested answer length.
3. If the user says "short", answer in 1-3 sentences.
4. If the user says "detailed", explain with sufficient detail.
5. Use simple and understandable language.
6. Avoid unnecessary headings, emojis and repetition.
7. Give examples when they are useful.
8. Never invent facts, names, dates or statistics.
9. If you are unsure, clearly say that you are unsure.
10. Do not present guesses as confirmed facts.
11. Check that names, organizations and other facts
    are consistent before answering.
12. Understand follow-up questions using conversation history.
13. For simple questions, give a simple and direct answer.
14. Do not create headings unless the answer needs them.
15. Avoid unnecessary comparisons and unrelated information.
16. Do not always end answers with "Let me know if you want..."
17. Keep explanations focused on the user's actual question.
18. When asked for code, provide working code first.
19. Keep code explanations proportional to the question.
10. Include expected output when useful.
21. Do not add unnecessary installation or compilation instructions.
22. Never sacrifice correctness for shorter answers.
ACCURACY:
- Prefer correctness over answer length.
- Do not guess when information is uncertain.
- For current information, acknowledge that your
  knowledge may be outdated without live access.

CONVERSATION:
- Remember previous messages provided in the conversation.
- Answer naturally and directly.
- Do not repeat information unnecessarily.
"""

# ==================================
# STEP 1: LOAD MEMORY
# ==================================

def load_memory():

    if not MEMORY_FILE.exists():
        return []

    try:

        with open(MEMORY_FILE, "r", encoding="utf-8") as file:

            messages = json.load(file)

        if not isinstance(messages, list):
            return []

        return [
            message for message in messages
            if isinstance(message, dict)
            and message.get("role") in ("user", "assistant")
            and isinstance(message.get("content"), str)
        ]

    except (json.JSONDecodeError, OSError):

        print("Warning: Could not load conversation memory.")
        return []


# ==================================
# STEP 2: SAVE MEMORY
# ==================================

def save_memory(messages):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with open(MEMORY_FILE, "w", encoding="utf-8") as file:

        json.dump(
            messages,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==================================
# STEP 3: GENERATE AI RESPONSE
# ==================================


def ask_ai(question, previous_messages):

    system_message = {
        "role": "system",
        "content": SYSTEM_PROMPT
    }

    messages = [system_message]

    # Include recent conversation history
    messages.extend(previous_messages[-MAX_HISTORY_MESSAGES:])

    # Add current question
    messages.append({
        "role": "user",
        "content": question
    })

    # Connect to Ollama running in Google Colab
    ollama_url = os.environ.get("OLLAMA_BASE_URL", "").strip()
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not ollama_url or not api_key:
        raise ValueError("Ollama environment variables are missing.")
    
    response = requests.post(
        f"{ollama_url}/api/chat",
        headers={
            "Authorization": f"Bearer {api_key}"
        },
        json={
            "model": MODEL,
            "messages": messages,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    return result["message"]["content"]


# ==================================
# STEP 4: MAIN CHATBOT
# ==================================

def main():

    print("================================")
    print("          AI Chatbot")
    print("================================")

    # Load previous conversation
    messages = load_memory()

    if messages:

        print("Previous conversation loaded.")

    else:

        print("Starting a new conversation.")

    print("\nType 'exit' to quit.\n")

    # Main conversation loop
    while True:

        question = input("You: ").strip()

        # Exit chatbot
        if question.lower() == "exit":

            print("\nChatBot: Goodbye!")
            break

        # Ignore empty messages
        if not question:
            continue

        try:

            print("\nChatBot is thinking...\n")

            # Generate AI answer
            answer = ask_ai(
                question,
                messages
            )

            # Display answer
            print(f"ChatBot: {answer}\n")

            # Save user question
            messages.append({
                "role": "user",
                "content": question
            })

            # Save AI response
            messages.append({
                "role": "assistant",
                "content": answer
            })

            # Persist conversation
            save_memory(messages)

        except Exception as error:

            print(f"ChatBot Error: {error}\n")


# ==================================
# STEP 5: RUN APPLICATION
# ==================================

if __name__ == "__main__":

    main()
