import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import re
import json
import shutil
import argparse
import datetime
from tqdm import tqdm
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter

# --- 1. GLOBAL SETTINGS ---
Settings.llm = Ollama(model="llama3.1:8b", request_timeout=300.0)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5",device="mps")
Settings.node_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=100)

Settings.context_window = 128000 # Llama 3.1 8B capacity

# --- 2. SMART LOG FILTER ---
def clean_log_content(text):
    high_value_keywords = ["GC", "memory", "heap", "pause", "duration", "Member joined", "Member departed", "view", "threshold", "timeout", "latency", "ack", "disk", "oplog", "recovery", "persistence", "gateway", "sender", "receiver", "queue", "auth", "login", "denied", "security"]
    fluff_patterns = [r"Checking for floating point", r"Communications verify", r"Invoking membership listener", r"Statistics disabled"]
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        line_upper = line.upper()
        if any(x in line_upper for x in ["WARN", "ERROR", "SEVERE", "EXCEPTION", "STUCK", "FORCED", "SHUTDOWN"]):
            cleaned.append(line)
            continue
        if "[INFO" in line_upper and any(key.upper() in line_upper for key in high_value_keywords):
            cleaned.append(line)
            continue
        if not any(re.search(p, line, re.IGNORECASE) for p in fluff_patterns):
            cleaned.append(line)
    return "\n".join(cleaned)

# --- 3. PERSONA LOADER ---
def get_persona(expert_type):
    try:
        with open("personas.json", "r") as f:
            return json.load(f).get(expert_type)
    except:
        return "You are a Senior GemFire Engineer. Provide a 'What Did NOT Happen' section."

# --- 4. MAIN ANALYZER ---
def run_analyzer(log_path, reset=False, expert="general", clean=False):
    folder_name = os.path.basename(os.path.normpath(log_path))
    mode_suffix = "cleaned" if clean else "raw"
    persist_dir = f"./cache_{folder_name}_{mode_suffix}"
    session_log_file = f"analysis_{folder_name}_{mode_suffix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.txt"

    if reset and os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)

    if os.path.exists(persist_dir):
        print(f"🧠 Loading Index: {folder_name} ({mode_suffix.upper()})")
        index = load_index_from_storage(StorageContext.from_defaults(persist_dir=persist_dir))
    else:
        print(f"🔍 Indexing: {log_path}...")
        reader = SimpleDirectoryReader(input_dir=log_path, recursive=True, required_exts=[".log", ".out"])

        documents = []
        for filepath in tqdm(reader.input_files, desc=f"Ingesting {mode_suffix}"):
            # We use the reader to get the raw data
            # But we'll process the text manually to bypass the Pydantic setter issue
            file_docs = SimpleDirectoryReader(input_files=[filepath]).load_data()
            for d in file_docs:
                if clean:
                    # Get the existing text, clean it, and put it back properly
                    cleaned_text = clean_log_content(d.get_content())
                    d.set_content(cleaned_text) # This is the "official" way to update text

                d.metadata["source_file"] = os.path.basename(filepath)
                documents.append(d)

        index = VectorStoreIndex.from_documents(documents, show_progress=True, num_workers=8)
        index.storage_context.persist(persist_dir=persist_dir)

    query_engine = index.as_query_engine(streaming=True, similarity_top_k=10)
    persona_prompt = get_persona(expert)

    # --- AUTOMATED INITIAL DIAGNOSTIC ---
    diagnostic_query = (
        "Analyze these logs for any disruption in service. Start by identifying "
        "the exact moment the cluster behavior deviated from 'Normal'. "
        "Then, describe the chain of events: Who was affected first? How did it. Include timestamps and timeframes. "
        "spread to other nodes? Finally, summarize what was NOT found to rule out "
        "obvious culprits like network partitions or crashes."
    )

    print(f"\n🚀 Running Initial Health Check for {folder_name}...")
    with open(session_log_file, "a") as f:
        f.write(f"--- INITIAL HEALTH CHECK ---\nPersona: {expert}\n\n")
        response = query_engine.query(f"{persona_prompt}\n\n{diagnostic_query}")
        for token in response.response_gen:
            print(token, end="", flush=True)
            f.write(token)
        f.write("\n\n" + "="*50 + "\n")

    # --- INTERACTIVE LOOP ---
    while True:
        user_query = input("\n📝 Follow-up Query (or 'exit'): ")
        if user_query.lower() in ['exit', 'quit']: break

        print("\n🤖 AI Analyzing...\n")
        with open(session_log_file, "a") as f:
            f.write(f"\n--- QUERY: {user_query} ---\n")
            response = query_engine.query(f"{persona_prompt}\n\nQuestion: {user_query}")
            for token in response.response_gen:
                print(token, end="", flush=True)
                f.write(token)
            f.write("\n\n" + "="*50 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--expert", default="general")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    run_analyzer(args.path, args.reset, args.expert, args.clean)
