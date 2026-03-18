# 1. Create a virtual environment named 'venv'
python3 -m venv venv

# 2. Activate it
source venv/bin/activate

# 3. Upgrade pip (the package installer)
pip install --upgrade pip

# 4. Install the specific libraries we need
pip install llama-index-llms-ollama llama-index-embeddings-huggingface llama-index

# 5. Run the model
ollama run llama3.1:8b
