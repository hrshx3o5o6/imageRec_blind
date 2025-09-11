import modal
import subprocess
import time
from pathlib import Path

# ---------------- Modal Setup ----------------
app = modal.App("llama3b-volumes")

# Persistent volume for models
volume = modal.Volume.from_name("llama-model-vol", create_if_missing=True)

# Define container image
image = (
    modal.Image.debian_slim()
    .apt_install("curl")  # needed for ollama install script
    .run_commands(
        "curl -fsSL https://ollama.com/install.sh | sh"
    )
)

# ---------------- Functions ----------------
@app.function(
    image=image,
    volumes={"/models": volume},  # mount volume into /models
    secrets=[modal.Secret.from_name("ollama-api-key")],  # if you need API key
)
def prepare_model():
    """Ensure llama3.2:3b model is stored in /models volume."""

    models_dir = Path("/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "llama3.2-3b"

    if not model_path.exists():
        print("⬇️ Model not found in volume. Pulling with Ollama...")
        subprocess.run(["ollama", "pull", "llama3.2:3b"], check=True)
        print("✅ Model pulled and stored in /models")
    else:
        print("✅ Model already exists in /models")

    # Start Ollama pointing to /models
    env = {"OLLAMA_MODELS": str(models_dir)}
    proc = subprocess.Popen(["ollama", "serve"], env=env)
    time.sleep(5)
    print("🚀 Ollama is serving models from /models")


# ---------------- Entry Point ----------------
if __name__ == "__main__":
    with app.run():
        prepare_model.remote()