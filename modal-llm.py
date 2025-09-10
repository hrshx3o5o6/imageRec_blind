import os
import subprocess
import time
import modal
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langchain_ollama import OllamaLLM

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

app = modal.App("yolo-ollama-narrator", image=image)

# ---------------- Class with Ollama Setup ----------------
@app.cls(image=image)
@modal.concurrent(max_inputs=100)
class NarrationAPI:
    @modal.enter()
    def start_ollama(self):
        print("🔄 Starting Ollama server...")
        self.serve_proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "OLLAMA_MODELS": "/models"}
        )
        time.sleep(5)  # wait for Ollama to spin up

        # pull model if not exists
        subprocess.run(["ollama", "pull", "llama3.2:3b"], check=True)
        print("✅ Model pulled and ready")

        # hook up LangChain
        self.llm = OllamaLLM(model="llama3.2:3b", temperature=0.3)
        print("✅ Ollama LLM ready")

    async def narrate(self, objects):
        # Construct the narration prompt
        prompt = f"""
You are assisting a blind person by describing their surroundings.
Convert the following list of detected objects into a short, clear English description:

Objects: {objects}

Rules:
- Be concise (one or two sentences).
- Combine duplicates into counts (e.g., "two persons").
- Describe in plain English.
- Do not add anything that is not in the list.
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