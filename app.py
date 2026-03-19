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

# --- 1. MODEL CONFIGURATIONS ---
OLLAMA_MODELS = {
    "llama3.1:8b": {"context_window": 128000, "description": "Fast, good for quick analysis"},
    "qwen2.5:14b": {"context_window": 128000, "description": "Balanced performance/quality (recommended)"},
    "qwen2.5:32b": {"context_window": 128000, "description": "Best quality, slower"},
    "deepseek-r1:14b": {"context_window": 128000, "description": "Deep reasoning capabilities"},
    "phi3:14b": {"context_window": 128000, "description": "Fast responses"},
}
DEFAULT_MODEL = "qwen2.5:14b"

# Embedding models - all run locally via HuggingFace
EMBEDDING_MODELS = {
    "bge-small": {
        "model_name": "BAAI/bge-small-en-v1.5",
        "dimensions": 384,
        "description": "Fast, lightweight (33M params)",
    },
    "bge-base": {
        "model_name": "BAAI/bge-base-en-v1.5",
        "dimensions": 768,
        "description": "Good balance of speed/quality (109M params)",
    },
    "bge-large": {
        "model_name": "BAAI/bge-large-en-v1.5",
        "dimensions": 1024,
        "description": "Best BGE quality (335M params)",
    },
    "bge-m3": {
        "model_name": "BAAI/bge-m3",
        "dimensions": 1024,
        "description": "Best retrieval accuracy, multilingual, 8K context (568M params)",
    },
    "e5-small": {
        "model_name": "intfloat/e5-small-v2",
        "dimensions": 384,
        "description": "Fastest inference ~16ms (33M params)",
    },
    "e5-base": {
        "model_name": "intfloat/e5-base-v2",
        "dimensions": 768,
        "description": "Fast + high accuracy (109M params, recommended)",
    },
    "e5-large": {
        "model_name": "intfloat/e5-large-v2",
        "dimensions": 1024,
        "description": "Best E5 quality (335M params)",
    },
    "nomic": {
        "model_name": "nomic-ai/nomic-embed-text-v1.5",
        "dimensions": 768,
        "description": "86% top-5 accuracy, 8K context (137M params)",
        "trust_remote_code": True,
    },
}
DEFAULT_EMBEDDING = "e5-base"

def configure_settings(model_name, embedding_name):
    """Configure LlamaIndex settings with specified models."""
    if model_name not in OLLAMA_MODELS:
        print(f"⚠️  Unknown LLM '{model_name}', using {DEFAULT_MODEL}")
        model_name = DEFAULT_MODEL

    if embedding_name not in EMBEDDING_MODELS:
        print(f"⚠️  Unknown embedding '{embedding_name}', using {DEFAULT_EMBEDDING}")
        embedding_name = DEFAULT_EMBEDDING

    embed_config = EMBEDDING_MODELS[embedding_name]
    embed_kwargs = {
        "model_name": embed_config["model_name"],
        "device": "mps",
    }
    # Some models (like nomic) require trust_remote_code
    if embed_config.get("trust_remote_code"):
        embed_kwargs["trust_remote_code"] = True

    Settings.llm = Ollama(model=model_name, request_timeout=300.0)
    Settings.embed_model = HuggingFaceEmbedding(**embed_kwargs)
    Settings.node_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=100)
    Settings.context_window = OLLAMA_MODELS[model_name]["context_window"]

    return model_name, embedding_name

# --- 2. GEMFIRE LOG PARSER ---
class GemFireLogParser:
    """Parse GemFire-specific log patterns and extract structured metadata."""

    # GemFire timestamp: [info 2024/01/15 10:23:45.678 UTC tid=0x1]
    TIMESTAMP_PATTERN = re.compile(
        r'\[(\w+)\s+(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\.\d{3})\s+(\w+)(?:\s+tid=(0x[\da-fA-F]+))?\]'
    )

    # Member ID patterns: server1<v1>:41001, locator1<ec><v0>:10334
    MEMBER_PATTERN = re.compile(
        r'(\w+(?:-\w+)*)<(?:ec)?(?:<)?v?(\d+)>?(?:>)?:(\d+)'
    )

    # Critical GemFire events
    CRITICAL_EVENTS = {
        'ForcedDisconnect': re.compile(r'ForcedDisconnect', re.IGNORECASE),
        'SuspectMember': re.compile(r'Suspect(?:ing)?\s+member|received suspect message', re.IGNORECASE),
        'MemberDeparted': re.compile(r'Member\s+(?:departed|left)|memberDeparted', re.IGNORECASE),
        'MemberJoined': re.compile(r'Member\s+joined|memberJoined', re.IGNORECASE),
        'MembershipFailure': re.compile(r'membership.*failure|failed.*membership', re.IGNORECASE),
        'NetworkPartition': re.compile(r'network\s*partition|split.*brain', re.IGNORECASE),
        'RegionDestroyed': re.compile(r'region.*destroy|destroying.*region', re.IGNORECASE),
        'DiskFull': re.compile(r'disk.*full|no\s+space\s+left', re.IGNORECASE),
        'OutOfMemory': re.compile(r'OutOfMemory|out\s+of\s+memory|heap\s+exhausted', re.IGNORECASE),
        'GCPause': re.compile(r'GC\s*pause|pause.*GC|safepoint|stop.*world', re.IGNORECASE),
        'SlowReceiver': re.compile(r'slow\s*receiver|async.*queue.*overflow', re.IGNORECASE),
        'GatewaySenderPaused': re.compile(r'gateway.*sender.*paus|sender.*stopped', re.IGNORECASE),
        'ConflictingPersistentData': re.compile(r'conflicting.*persistent|persistent.*conflict', re.IGNORECASE),
        'StuckThread': re.compile(r'stuck\s+thread|thread.*stuck|15\s+seconds', re.IGNORECASE),
        'Timeout': re.compile(r'timed?\s*out|timeout|ack.*wait|socket.*timeout', re.IGNORECASE),
        'ConnectionFailure': re.compile(r'connection.*fail|failed.*connect|refused', re.IGNORECASE),
        'AuthFailure': re.compile(r'auth.*fail|authentication.*denied|security.*exception', re.IGNORECASE),
    }

    # WAN-specific patterns
    WAN_PATTERNS = {
        'QueueSize': re.compile(r'queue\s*size[:\s]+(\d+)', re.IGNORECASE),
        'BatchSize': re.compile(r'batch\s*size[:\s]+(\d+)', re.IGNORECASE),
        'RemoteSite': re.compile(r'remote\s*site[:\s]+(\w+)', re.IGNORECASE),
    }

    @classmethod
    def parse_line(cls, line):
        """Parse a single log line and extract structured data."""
        result = {
            'level': None,
            'timestamp': None,
            'timezone': None,
            'thread_id': None,
            'members_mentioned': [],
            'events_detected': [],
        }

        # Extract timestamp info
        ts_match = cls.TIMESTAMP_PATTERN.search(line)
        if ts_match:
            result['level'] = ts_match.group(1).upper()
            result['timestamp'] = ts_match.group(2)
            result['timezone'] = ts_match.group(3)
            result['thread_id'] = ts_match.group(4)

        # Extract member IDs
        for match in cls.MEMBER_PATTERN.finditer(line):
            member = f"{match.group(1)}<v{match.group(2)}>:{match.group(3)}"
            if member not in result['members_mentioned']:
                result['members_mentioned'].append(member)

        # Detect critical events
        for event_name, pattern in cls.CRITICAL_EVENTS.items():
            if pattern.search(line):
                result['events_detected'].append(event_name)

        return result

    @classmethod
    def parse_document(cls, text):
        """Parse entire document and aggregate metadata."""
        lines = text.split('\n')
        metadata = {
            'first_timestamp': None,
            'last_timestamp': None,
            'log_levels': set(),
            'members_mentioned': set(),
            'critical_events': {},
            'event_timeline': [],
            'total_lines': len(lines),
            'error_count': 0,
            'warn_count': 0,
        }

        for i, line in enumerate(lines):
            parsed = cls.parse_line(line)

            if parsed['timestamp']:
                if not metadata['first_timestamp']:
                    metadata['first_timestamp'] = parsed['timestamp']
                metadata['last_timestamp'] = parsed['timestamp']

            if parsed['level']:
                metadata['log_levels'].add(parsed['level'])
                if parsed['level'] == 'ERROR' or parsed['level'] == 'SEVERE':
                    metadata['error_count'] += 1
                elif parsed['level'] == 'WARNING' or parsed['level'] == 'WARN':
                    metadata['warn_count'] += 1

            for member in parsed['members_mentioned']:
                metadata['members_mentioned'].add(member)

            for event in parsed['events_detected']:
                if event not in metadata['critical_events']:
                    metadata['critical_events'][event] = 0
                metadata['critical_events'][event] += 1

                # Track event timeline (first 50 events)
                if len(metadata['event_timeline']) < 50 and parsed['timestamp']:
                    metadata['event_timeline'].append({
                        'timestamp': parsed['timestamp'],
                        'event': event,
                        'line_num': i + 1
                    })

        # Convert sets to lists for JSON serialization
        metadata['log_levels'] = list(metadata['log_levels'])
        metadata['members_mentioned'] = list(metadata['members_mentioned'])

        return metadata

    @classmethod
    def get_summary(cls, metadata):
        """Generate a human-readable summary of parsed metadata."""
        parts = []

        if metadata['first_timestamp'] and metadata['last_timestamp']:
            parts.append(f"Timeframe: {metadata['first_timestamp']} to {metadata['last_timestamp']}")

        if metadata['members_mentioned']:
            parts.append(f"Members: {', '.join(metadata['members_mentioned'][:10])}")
            if len(metadata['members_mentioned']) > 10:
                parts.append(f"  (+{len(metadata['members_mentioned']) - 10} more)")

        if metadata['critical_events']:
            events = [f"{k}({v})" for k, v in sorted(metadata['critical_events'].items(), key=lambda x: -x[1])]
            parts.append(f"Critical Events: {', '.join(events)}")

        parts.append(f"Stats: {metadata['total_lines']} lines, {metadata['error_count']} errors, {metadata['warn_count']} warnings")

        return " | ".join(parts) if parts else "No GemFire metadata extracted"


# --- 4. SMART LOG FILTER ---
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

# --- 5. PERSONA LOADER ---
def get_persona(expert_type):
    try:
        with open("personas.json", "r") as f:
            return json.load(f).get(expert_type)
    except:
        return "You are a Senior GemFire Engineer. Provide a 'What Did NOT Happen' section."

# --- 6. MAIN ANALYZER ---
def run_analyzer(log_path, reset=False, expert="general", clean=False, model=DEFAULT_MODEL, embedding=DEFAULT_EMBEDDING):
    # Configure LLM and embedding settings
    model, embedding = configure_settings(model, embedding)
    print(f"🤖 LLM: {model} ({OLLAMA_MODELS[model]['description']})")
    print(f"📐 Embedding: {embedding} ({EMBEDDING_MODELS[embedding]['description']})")

    folder_name = os.path.basename(os.path.normpath(log_path))
    mode_suffix = "cleaned" if clean else "raw"
    # Include embedding in cache path since different embeddings produce different vectors
    persist_dir = f"./cache_{folder_name}_{mode_suffix}_{embedding}"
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
        all_members = set()
        all_events = {}

        for filepath in tqdm(reader.input_files, desc=f"Ingesting {mode_suffix}"):
            file_docs = SimpleDirectoryReader(input_files=[filepath]).load_data()
            for d in file_docs:
                content = d.get_content()

                # Parse GemFire-specific metadata
                gemfire_meta = GemFireLogParser.parse_document(content)

                if clean:
                    cleaned_text = clean_log_content(content)
                    d.set_content(cleaned_text)

                # Enrich document metadata
                d.metadata["source_file"] = os.path.basename(filepath)
                d.metadata["first_timestamp"] = gemfire_meta.get("first_timestamp", "")
                d.metadata["last_timestamp"] = gemfire_meta.get("last_timestamp", "")
                d.metadata["members"] = ", ".join(gemfire_meta.get("members_mentioned", [])[:5])
                d.metadata["critical_events"] = ", ".join(gemfire_meta.get("critical_events", {}).keys())
                d.metadata["error_count"] = str(gemfire_meta.get("error_count", 0))
                d.metadata["warn_count"] = str(gemfire_meta.get("warn_count", 0))
                d.metadata["gemfire_summary"] = GemFireLogParser.get_summary(gemfire_meta)

                # Aggregate for overall summary
                all_members.update(gemfire_meta.get("members_mentioned", []))
                for event, count in gemfire_meta.get("critical_events", {}).items():
                    all_events[event] = all_events.get(event, 0) + count

                documents.append(d)

        # Print aggregated summary
        if all_members or all_events:
            print(f"\n📊 GemFire Log Summary:")
            print(f"   Members detected: {len(all_members)}")
            if all_events:
                top_events = sorted(all_events.items(), key=lambda x: -x[1])[:5]
                print(f"   Top events: {', '.join(f'{e}({c})' for e, c in top_events)}")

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

def list_models():
    """Print available LLM and embedding models."""
    print("\n📦 Available Ollama LLMs (--model):")
    for name, config in OLLAMA_MODELS.items():
        marker = " (default)" if name == DEFAULT_MODEL else ""
        print(f"  {name}{marker}: {config['description']}")

    print("\n📐 Available Embedding Models (--embedding):")
    for name, config in EMBEDDING_MODELS.items():
        marker = " (default)" if name == DEFAULT_EMBEDDING else ""
        dims = config['dimensions']
        print(f"  {name}{marker}: {config['description']} [{dims}d]")
    print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GemFire Log Analyzer - AI-powered distributed system log analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py --path ./logs
  python app.py --path ./logs --model qwen2.5:32b --clean
  python app.py --path ./logs --embedding bge-m3 --expert memory
  python app.py --path ./logs --model llama3.1:8b --embedding e5-small  # Fast combo
  python app.py --list-models
        """
    )
    parser.add_argument("--path", help="Path to directory containing GemFire log files")
    parser.add_argument("--reset", action="store_true", help="Clear cached index and reprocess logs")
    parser.add_argument("--expert", default="general", choices=["general", "network", "memory", "wan"],
                        help="Expert persona for analysis (default: general)")
    parser.add_argument("--clean", action="store_true", help="Apply intelligent filtering before vectorization")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=list(OLLAMA_MODELS.keys()),
                        help=f"Ollama LLM to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--embedding", default=DEFAULT_EMBEDDING, choices=list(EMBEDDING_MODELS.keys()),
                        help=f"Embedding model to use (default: {DEFAULT_EMBEDDING})")
    parser.add_argument("--list-models", action="store_true", help="List available LLM and embedding models")

    args = parser.parse_args()

    if args.list_models:
        list_models()
    elif not args.path:
        parser.error("--path is required unless using --list-models")
    else:
        run_analyzer(args.path, args.reset, args.expert, args.clean, args.model, args.embedding)
