import os
import subprocess
import time
import modal
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langchain_ollama import OllamaLLM
from pathlib import Path

# ---------------- Modal Image ----------------
image = (
    modal.Image.debian_slim()
    .apt_install("curl", "git", "procps")
    .run_commands([
        "curl -fsSL https://ollama.com/install.sh | bash"
    ])
    .pip_install(
        "langchain",
        "langchain-ollama",
        "fastapi[all]"
    )
)

app = modal.App("yolo-ollama-narrator-cont", image=image)

# ---------------- Class with Ollama Setup ----------------
@app.cls(image=image)
@modal.concurrent(max_inputs=100)
class NarrationContAPI:
    @modal.enter()
    def start_ollama(self):
        print("🔄 Starting Ollama server...")
        models_dir = Path("/models")
        models_dir.mkdir(parents=True, exist_ok=True)

        self.serve_proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "OLLAMA_MODELS": "/models"}
        )
        time.sleep(5)  # wait for Ollama to spin up

        model_path = models_dir / "llama3.2-3b"
        if not model_path.exists():
            print("⬇️ Model not found in volume. Pulling...")
            subprocess.run(["ollama", "pull", "llama3.2:3b"], check=True)
        else:
            print("✅ Model already present in volume")

        # hook up LangChain
        self.llm = OllamaLLM(model="llama3.2:3b", temperature=0.3)
        print("✅ Ollama LLM ready")

    async def narrate(self, objects):
        print(objects)
        # Construct the narration prompt
        prompt = f"""
You are assisting a blind person by describing their surroundings.  
Convert the following list of detected objects into a **short, factual, and situational description**.  

Objects: {objects}

Rules:
- Start with a guiding tone like: "Hey! Watch out for the following on your path:"  
- Be concise but clear, in plain English.  
- Mention relative positions if possible (e.g., "two people standing towards your left," "a chair in front of you").  
- Always include detected motions if present (walking, running, sitting, jumping, etc.).  
- Do not add guesses, extra context, or stories.  
- Do not sound poetic. Keep it strictly **informative and actionable**.  
- Limit to 2–3 short sentences maximum.
"""

        response = self.llm.invoke(prompt)
        return response.strip()

    # ---------------- FastAPI Endpoint ----------------
    @modal.fastapi_endpoint(method="POST", docs=True, requires_proxy_auth=False)
    async def query(self, request: Request):
        body = await request.json()
        objects = body.get("objects", [])
        if not objects:
            return JSONResponse({"error": "No objects provided"}, status_code=400)

        description = await self.narrate(objects)
        return JSONResponse({"description": description})