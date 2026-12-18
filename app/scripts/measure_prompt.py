import time

import ollama

from app.agent.orchestrator import TriageOrchestrator
from app.agent.prompts import SYSTEM_PROMPT, build_explanation_prompt
from app.schemas.requests import TriageRequest

# The same messages the orchestrator sends: system prompt + the rule-decided result (no tools).
request = TriageRequest(symptoms=["chest pain"])
result = TriageOrchestrator(use_llm=False).run(request)
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": build_explanation_prompt(request, result)},
]

start = time.perf_counter()
r = ollama.Client(timeout=300).chat(
    model="qwen3:4b",
    messages=messages,
    think=False,
    options={"num_predict": 1, "temperature": 0.3},  # generate 1 token: we only want the reading cost
)
wall = time.perf_counter() - start

read_s = r.prompt_eval_duration / 1e9
print(f"wall time     {wall:.1f} s")
print(f"model load    {r.load_duration / 1e9:.1f} s")
print(f"prompt tokens {r.prompt_eval_count}")
print(f"reading time  {read_s:.1f} s  ({r.prompt_eval_count / read_s:.0f} tok/s)")