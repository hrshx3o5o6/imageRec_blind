import modal 


volume = modal.Volume.from_name("ollama-models-vol", create_if_missing=True)
MODEL_DIR = "/models"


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

app = modal.App(
    "yolo-ollama-narrator",
    image=image,
    volumes={MODEL_DIR: volume}
)

@app.function(volumes={MODEL_DIR: volume})
def warmstart_model():
    import subprocess, os, time

    # Start Ollama server in background
    serve_proc = subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "OLLAMA_MODELS": MODEL_DIR}
    )

    # Give the server a few seconds to start
    time.sleep(5)

    model_path = f"{MODEL_DIR}/models/manifests/registry.ollama.ai/library/llama3.2:3b"
    if not os.path.exists(model_path):
        print("🔄 Pulling llama3.2:3b into volume...")
        subprocess.run(
            ["ollama", "pull", "llama3.2:3b"],
            check=True,
            env={**os.environ, "OLLAMA_MODELS": MODEL_DIR}
        )
        print("✅ Model pulled and cached in volume")
    else:
        print("✅ Model already cached in volume")

    # Clean up server process
    serve_proc.terminate()

