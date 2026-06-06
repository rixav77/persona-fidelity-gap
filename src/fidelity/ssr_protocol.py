"""Semantic Similarity Rating — personas rate probe items."""
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path

SSR_SYSTEM_TEMPLATE = """You are role-playing as the following person:

{persona_description}

You must respond ONLY from this person's perspective. Stay completely in character.
Your responses should reflect this specific person's tastes, priorities, and values."""

SSR_USER_TEMPLATE = """Based on your personal preferences, how likely would you
be to purchase the following product?

Product: {item_title}
Description: {item_description}
Price: ${item_price}
Category: {item_category}

Rate your purchase likelihood on a scale of 1-5:
1 = Definitely would NOT buy
2 = Unlikely to buy
3 = Might buy, might not
4 = Likely to buy
5 = Definitely would buy

Respond with ONLY a single number (1, 2, 3, 4, or 5). No explanation."""


def _resolve_item_category(item, default_category: str) -> str:
    val = item.get("category", default_category) if hasattr(item, "get") else default_category
    if isinstance(val, str) and val:
        return val.replace("_", " ")
    return default_category


def parse_rating(text: str) -> int:
    match = re.search(r'\b([1-5])\b', text.strip())
    if match:
        return int(match.group(1))
    first = text.strip()[:1]
    if first in "12345":
        return int(first)
    return 3


def load_vllm_model(model_name: str, gpu_memory_utilization: float = 0.85):
    """Load vLLM model once; reuse across multiple collect_ssr_vllm calls."""
    from vllm import LLM
    print(f"[vllm] loading model {model_name} ...", flush=True)
    llm = LLM(
        model=model_name,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=2048,
        dtype="half",
        enforce_eager=True,  # skip torch.compile/CUDA graph capture (~5-10 min overhead)
    )
    print("[vllm] model loaded", flush=True)
    return llm


def collect_ssr_vllm(
    personas: list[dict],
    probe_items: pd.DataFrame,
    llm,
    category_label: str = "this category",
) -> pd.DataFrame:
    """Run SSR inference with a pre-loaded vLLM model."""
    from vllm import SamplingParams

    sampling_params = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=8)
    tokenizer = llm.get_tokenizer()

    all_prompts = []
    all_meta = []

    for persona in personas:
        system_msg = SSR_SYSTEM_TEMPLATE.format(persona_description=persona["persona_description"])

        for _, item in probe_items.iterrows():
            raw_desc = item.get("description", "")
            if isinstance(raw_desc, (list, np.ndarray)):
                desc = " ".join(str(x) for x in raw_desc)[:300]
            elif pd.notna(raw_desc) if np.isscalar(raw_desc) else False:
                desc = str(raw_desc)[:300]
            else:
                desc = ""
            title = str(item.get("product_title", "Unknown"))
            raw_price = item.get("price", "N/A")
            price = raw_price if (np.isscalar(raw_price) and pd.notna(raw_price) and raw_price != "") else "N/A"

            item_category = _resolve_item_category(item, category_label)
            user_msg = SSR_USER_TEMPLATE.format(
                item_title=title,
                item_description=desc,
                item_price=price,
                item_category=item_category,
            )
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
            formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            all_prompts.append(formatted)
            all_meta.append({"persona_id": persona["persona_id"], "parent_asin": item["parent_asin"]})

    print(f"Collecting {len(all_prompts)} SSR ratings...", flush=True)
    outputs = llm.generate(all_prompts, sampling_params)

    results = []
    for meta, output in zip(all_meta, outputs):
        rating = parse_rating(output.outputs[0].text)
        results.append({**meta, "rating": rating})

    return pd.DataFrame(results)


def collect_ssr_api(
    api_base: str,
    model_name: str,
    personas: list[dict],
    probe_items: pd.DataFrame,
    category_label: str = "this category",
    max_workers: int = 30,
) -> pd.DataFrame:
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed

    tasks = []
    for persona in personas:
        system_msg = SSR_SYSTEM_TEMPLATE.format(persona_description=persona["persona_description"])
        for _, item in probe_items.iterrows():
            raw_desc = item.get("description", "")
            if isinstance(raw_desc, (list, np.ndarray)):
                desc = " ".join(str(x) for x in raw_desc)[:300]
            elif pd.notna(raw_desc) if np.isscalar(raw_desc) else False:
                desc = str(raw_desc)[:300]
            else:
                desc = ""
            title = str(item.get("product_title", "Unknown"))
            raw_price = item.get("price", "N/A")
            price = raw_price if (np.isscalar(raw_price) and pd.notna(raw_price) and raw_price != "") else "N/A"
            item_category = _resolve_item_category(item, category_label)
            user_msg = SSR_USER_TEMPLATE.format(
                item_title=title, item_description=desc, item_price=price,
                item_category=item_category,
            )
            tasks.append({
                "persona_id": persona["persona_id"],
                "parent_asin": item["parent_asin"],
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            })

    total = len(tasks)
    print(f"Collecting {total} SSR ratings with {max_workers} workers...")

    def _call(task):
        resp = requests.post(
            f"{api_base}/chat/completions",
            json={
                "model": model_name,
                "messages": task["messages"],
                "temperature": 0.1,
                "top_p": 0.95,
                "max_tokens": 8,
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return {
            "persona_id": task["persona_id"],
            "parent_asin": task["parent_asin"],
            "rating": parse_rating(text),
        }

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_call, t): i for i, t in enumerate(tasks)}
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 2000 == 0:
                print(f"  Progress: {len(results)}/{total} ({100*len(results)/total:.0f}%)")

    print(f"  Completed {total}/{total} ratings")
    return pd.DataFrame(results)


def collect_ssr_transformers(
    model_name: str,
    personas: list[dict],
    probe_items: pd.DataFrame,
    category_label: str = "this category",
    device: str = "cuda",
) -> pd.DataFrame:
    import torch
    from transformers import pipeline

    pipe = pipeline(
        "text-generation",
        model=model_name,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    results = []
    total = len(personas) * len(probe_items)
    count = 0

    for persona in personas:
        system_msg = SSR_SYSTEM_TEMPLATE.format(persona_description=persona["persona_description"])

        for _, item in probe_items.iterrows():
            raw_desc = item.get("description", "")
            if isinstance(raw_desc, (list, np.ndarray)):
                desc = " ".join(str(x) for x in raw_desc)[:300]
            elif pd.notna(raw_desc) if np.isscalar(raw_desc) else False:
                desc = str(raw_desc)[:300]
            else:
                desc = ""
            title = str(item.get("product_title", "Unknown"))
            raw_price = item.get("price", "N/A")
            price = raw_price if (np.isscalar(raw_price) and pd.notna(raw_price) and raw_price != "") else "N/A"

            item_category = _resolve_item_category(item, category_label)
            user_msg = SSR_USER_TEMPLATE.format(
                item_title=title,
                item_description=desc,
                item_price=price,
                item_category=item_category,
            )
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]

            output = pipe(messages, max_new_tokens=8, temperature=0.1, top_p=0.95, do_sample=True)
            text = output[0]["generated_text"][-1]["content"]
            rating = parse_rating(text)
            results.append({
                "persona_id": persona["persona_id"],
                "parent_asin": item["parent_asin"],
                "rating": rating,
            })

            count += 1
            if count % 500 == 0:
                print(f"  Progress: {count}/{total} ({100*count/total:.0f}%)")

    return pd.DataFrame(results)
