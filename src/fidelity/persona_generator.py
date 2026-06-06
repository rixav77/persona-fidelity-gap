"""Generate LLM personas via vLLM or transformers fallback."""
import json
import random
from pathlib import Path

DEMOGRAPHIC_SYSTEM = """You are tasked with creating a realistic, detailed persona
for a consumer. Generate a persona with the following demographic attributes.
Be specific and avoid stereotypes. The persona should feel like a real individual
with nuanced preferences."""

DEMOGRAPHIC_USER_TEMPLATE = """Create a detailed consumer persona with these attributes:
- Age: {age}
- Gender: {gender}
- Location: {location}
- Occupation: {occupation}
- Household income: {income}
- Education: {education}

Describe this person's:
1. Shopping habits and preferences
2. Brand affinities and dislikes
3. Decision-making style (impulsive vs. researched)
4. Price sensitivity
5. Key life priorities that influence purchasing
6. Specific product categories they care most about

Respond with a detailed paragraph (150-250 words)."""

BACKSTORY_SYSTEM = """You are a creative writer generating a rich, detailed backstory
for a consumer persona. The backstory should include life history, current situation,
hobbies, values, and specific experiences that shape their purchasing preferences.
Make this person feel real, complex, and unique."""

BACKSTORY_USER_TEMPLATE = """Generate a unique, detailed consumer backstory that
includes:
1. Life trajectory (childhood, education, career path)
2. Current living situation and daily routines
3. Hobbies, interests, and social circles
4. Core values and what matters most to them
5. Specific past experiences that shaped their product preferences
6. Quirks and contradictions in their consumer behavior
7. At least one unusual or surprising preference

The backstory should be 200-300 words and feel like a real person, not a stereotype.
Make them distinct from a generic consumer profile."""

AGES = list(range(18, 80))
GENDERS = ["male", "female", "non-binary"]
LOCATIONS = [
    "New York City, NY", "Los Angeles, CA", "Chicago, IL", "Houston, TX",
    "Phoenix, AZ", "rural Montana", "suburban Atlanta, GA", "Portland, OR",
    "Miami, FL", "Denver, CO", "Seattle, WA", "Austin, TX",
    "Minneapolis, MN", "Nashville, TN", "small town in Ohio",
    "college town in North Carolina", "San Francisco Bay Area, CA",
    "Detroit, MI", "New Orleans, LA", "Salt Lake City, UT",
]
OCCUPATIONS = [
    "software engineer", "nurse", "teacher", "electrician", "retired",
    "college student", "freelance graphic designer", "accountant",
    "construction worker", "stay-at-home parent", "restaurant manager",
    "social worker", "real estate agent", "truck driver", "lawyer",
    "warehouse worker", "marketing manager", "veterinarian",
    "small business owner", "unemployed, looking for work",
]
INCOMES = ["$20K-30K", "$30K-50K", "$50K-75K", "$75K-100K", "$100K-150K", "$150K-250K", "$250K+"]
EDUCATIONS = [
    "high school diploma", "some college", "associate degree",
    "bachelor's degree", "master's degree", "PhD", "trade school",
    "GED", "currently in college",
]


def sample_demographic_params(rng: random.Random) -> dict:
    return {
        "age": rng.choice(AGES),
        "gender": rng.choice(GENDERS),
        "location": rng.choice(LOCATIONS),
        "occupation": rng.choice(OCCUPATIONS),
        "income": rng.choice(INCOMES),
        "education": rng.choice(EDUCATIONS),
    }


def build_prompts(strategy: str, n_personas: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    prompts = []

    for i in range(n_personas):
        if strategy == "demographic":
            params = sample_demographic_params(rng)
            user_msg = DEMOGRAPHIC_USER_TEMPLATE.format(**params)
            system_msg = DEMOGRAPHIC_SYSTEM
        elif strategy == "backstory":
            params = {}
            user_msg = BACKSTORY_USER_TEMPLATE
            system_msg = BACKSTORY_SYSTEM
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        prompts.append({
            "persona_id": f"{strategy}_{i:04d}",
            "strategy": strategy,
            "params": params,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        })

    return prompts


def generate_with_vllm(
    model_name: str,
    prompts: list[dict],
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 4096,
    seed: int = 42,
) -> list[dict]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_name,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        dtype="half",
    )
    sampling_params = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=512, seed=seed)
    tokenizer = llm.get_tokenizer()

    formatted = []
    for p in prompts:
        text = tokenizer.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True)
        formatted.append(text)

    outputs = llm.generate(formatted, sampling_params)

    results = []
    for p, output in zip(prompts, outputs):
        p["persona_description"] = output.outputs[0].text.strip()
        p["model"] = model_name
        del p["messages"]
        results.append(p)

    return results


def generate_with_transformers(
    model_name: str,
    prompts: list[dict],
    device: str = "cuda",
) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype=torch.float16,
    )

    results = []
    for i, p in enumerate(prompts):
        text = tokenizer.apply_chat_template(
            p["messages"], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.9,
                top_p=0.95,
                do_sample=True,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        generated = tokenizer.decode(new_tokens, skip_special_tokens=True)
        p["persona_description"] = generated.strip()
        p["model"] = model_name
        del p["messages"]
        results.append(p)
        if (i + 1) % 10 == 0:
            print(f"  Generated {i+1}/{len(prompts)} personas")

    return results


def generate_with_api(
    api_base: str,
    model_name: str,
    prompts: list[dict],
    max_workers: int = 20,
) -> list[dict]:
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _call(idx_prompt):
        idx, p = idx_prompt
        resp = requests.post(
            f"{api_base}/chat/completions",
            json={
                "model": model_name,
                "messages": p["messages"],
                "temperature": 0.9,
                "top_p": 0.95,
                "max_tokens": 512,
            },
            timeout=120,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        return idx, text

    results = [None] * len(prompts)
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_call, (i, p)): i for i, p in enumerate(prompts)}
        for future in as_completed(futures):
            idx, text = future.result()
            p = prompts[idx]
            p["persona_description"] = text
            p["model"] = model_name
            del p["messages"]
            results[idx] = p
            done += 1
            if done % 20 == 0:
                print(f"  Generated {done}/{len(prompts)} personas")

    print(f"  Generated {len(prompts)}/{len(prompts)} personas")
    return results


def save_personas(results: list[dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(results)} personas -> {output_path}")
