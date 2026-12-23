"""A plain LLM agent for all 15 episodes, using any OpenAI-compatible endpoint.

    pip install openai
    export OPENAI_API_KEY=...            # and OPENAI_BASE_URL for other providers
    python examples/llm_agent.py --model gpt-4o-mini --episodes P001 P013
    nldo score runs/llm.jsonl
"""

import argparse
import json

import nldo
from nldo.episodes import EPISODE_IDS
from openai import OpenAI

SYSTEM = (
    "You maintain an optimization plan while its requirements change. After every message, "
    "return only a JSON object with the complete current plan in the requested output format. "
    'For multi-objective problems return {"candidate_archive": [{"solution": plan}, ...]} with several trade-off plans.'
)


def make_agent(client, model):
    messages = [{"role": "system", "content": SYSTEM}]

    def agent(step):
        content = step.request
        if step.tables:
            content += "\n\nTables:\n" + json.dumps(step.tables)
        if step.data_patch:
            content += "\n\nAttached rows:\n" + json.dumps(step.data_patch)
        messages.append({"role": "user", "content": content})
        reply = client.chat.completions.create(model=model, messages=messages, response_format={"type": "json_object"})
        text = reply.choices[0].message.content
        messages.append({"role": "assistant", "content": text})
        return json.loads(text)

    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", nargs="+", default=EPISODE_IDS)
    parser.add_argument("--out", default="runs/llm.jsonl")
    args = parser.parse_args()
    client = OpenAI()
    nldo.run(lambda: make_agent(client, args.model), args.out, episodes=args.episodes, method=args.model)
