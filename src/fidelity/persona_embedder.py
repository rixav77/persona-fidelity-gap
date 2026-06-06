"""Embed LLM personas into the user embedding space."""
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd


def embed_persona_optimize(
    persona_ratings: dict,
    item_emb_indices: dict,
    trained_model,
    item_embs_raw: np.ndarray,
    n_steps: int = 200,
    lr: float = 0.01,
    device: str = "cuda",
) -> np.ndarray:
    model = trained_model
    model.eval()
    model.to(device)

    for p in model.parameters():
        p.requires_grad = False

    K = model.user_learner.k
    d_pref = model.user_learner.d_pref
    w = torch.randn(1, K, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=lr)

    items = list(persona_ratings.keys())
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            ra, rb = persona_ratings[items[i]], persona_ratings[items[j]]
            if abs(ra - rb) >= 1:
                if ra > rb:
                    pairs.append((items[i], items[j]))
                else:
                    pairs.append((items[j], items[i]))

    if not pairs:
        return np.zeros(d_pref)

    item_tensor = torch.tensor(item_embs_raw, dtype=torch.float32, device=device)

    pref_a_indices = torch.tensor([item_emb_indices[p[0]] for p in pairs], device=device)
    pref_b_indices = torch.tensor([item_emb_indices[p[1]] for p in pairs], device=device)

    with torch.no_grad():
        embs_a = item_tensor[pref_a_indices]
        embs_b = item_tensor[pref_b_indices]
        proj_a = model.item_learner(embs_a)
        proj_b = model.item_learner(embs_b)

    for step in range(n_steps):
        optimizer.zero_grad()

        softmax_w = F.softmax(w / model.user_learner.sfx_temperature, dim=-1)

        context = embs_a
        projs = []
        for k_idx in range(K):
            projs.append(model.user_learner.projectors[k_idx](context))
        proto_stack = torch.stack(projs, dim=1)
        user_emb = (softmax_w.unsqueeze(-1) * proto_stack).sum(dim=1)

        score_a = F.cosine_similarity(user_emb, proj_a, dim=-1)
        score_b = F.cosine_similarity(user_emb, proj_b, dim=-1)
        loss = -F.logsigmoid(score_a - score_b).mean()

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        softmax_w = F.softmax(w / model.user_learner.sfx_temperature, dim=-1)
        mean_context = item_tensor.mean(dim=0, keepdim=True).expand(1, -1)
        projs = []
        for k_idx in range(K):
            projs.append(model.user_learner.projectors[k_idx](mean_context))
        proto_stack = torch.stack(projs, dim=1)
        final_emb = (softmax_w.unsqueeze(-1) * proto_stack).sum(dim=1)

    return final_emb.squeeze(0).cpu().numpy()


def embed_persona_weighted_avg(
    persona_ratings: dict,
    item_emb_indices: dict,
    item_embs_projected: np.ndarray,
) -> np.ndarray:
    indices = []
    weights = []
    for asin, rating in persona_ratings.items():
        if asin in item_emb_indices:
            indices.append(item_emb_indices[asin])
            weights.append(rating - 3.0)

    if not indices:
        return np.zeros(item_embs_projected.shape[1])

    embs = item_embs_projected[indices]
    w = np.array(weights)

    w_pos = np.maximum(w, 0)
    if w_pos.sum() > 0:
        w_norm = w_pos / w_pos.sum()
    else:
        w_norm = np.ones(len(w)) / len(w)

    return w_norm @ embs


def embed_all_personas(
    ratings_df: pd.DataFrame,
    item_emb_indices: dict,
    trained_model,
    item_embs_raw: np.ndarray,
    method: str = "optimize",
    device: str = "cuda",
) -> np.ndarray:
    persona_ids = ratings_df["persona_id"].unique()
    embeddings = []

    if method == "weighted_avg":
        import torch
        trained_model.eval()
        trained_model.to(device)
        with torch.no_grad():
            raw_tensor = torch.tensor(item_embs_raw, dtype=torch.float32, device=device)
            item_projected = trained_model.item_learner(raw_tensor).cpu().numpy()

    from tqdm import tqdm
    for pid in tqdm(persona_ids, desc="  embed personas", unit="persona",
                    dynamic_ncols=False, file=__import__("sys").stdout):
        persona_ratings = dict(
            zip(
                ratings_df[ratings_df["persona_id"] == pid]["parent_asin"],
                ratings_df[ratings_df["persona_id"] == pid]["rating"],
            )
        )

        if method == "optimize":
            emb = embed_persona_optimize(
                persona_ratings, item_emb_indices, trained_model,
                item_embs_raw, device=device,
            )
        elif method == "weighted_avg":
            emb = embed_persona_weighted_avg(
                persona_ratings, item_emb_indices, item_projected,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        embeddings.append(emb)

    return np.array(embeddings)
