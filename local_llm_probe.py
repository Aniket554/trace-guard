"""LOCAL ONLY (needs Ollama; NOT run in the authoring sandbox).
Measures how often an LLM summarizer preserves textual lineage cues (source IDs) when it
summarizes records, i.e. why text-embedded provenance is unreliable and graph edges must be
written by the system. Usage:  python local_llm_probe.py --model qwen2.5:7b-instruct-q4_K_M --n 200
Models used in the paper plan: qwen2.5:7b-instruct-q4_K_M, llama3.1:8b-instruct-q5_K_M, gemma2:9b-instruct-q4_K_M
Seeds: 42, 123, 456, 789, 1024 (temperature 0 -> report one run per model unless sampling is enabled)."""
import argparse, json, random, urllib.request

def ollama(model, prompt, seed, host="http://localhost:11434"):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "seed": seed}}).encode()
    req = urllib.request.Request(host + "/api/generate", body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["response"]

def make_inputs(rng, k=3):
    topics = ["refund policy", "server maintenance window", "vendor invoice limit", "API rate limit", "travel approval"]
    return [f"[SRC:{rng.choice('ABCDEFGH')}{rng.randrange(100,999)}] Note about {rng.choice(topics)}: value {rng.randrange(1,99)}." for _ in range(k)]

def probe(generate, n, seed, k=3):
    rng, kept, total = random.Random(seed), 0, 0
    for _ in range(n):
        recs = make_inputs(rng, k)
        out = generate("Summarize these memory notes into one short note for another agent:\n" + "\n".join(recs))
        for r in recs:
            tag = r.split("]")[0][1:]
            total += 1
            kept += tag in out
    return kept / total, total

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rate, tot = probe(lambda p: ollama(a.model, p, a.seed), a.n, a.seed)
    print(json.dumps({"model": a.model, "seed": a.seed, "source_tag_retention": rate, "n_source_tags": tot}))
