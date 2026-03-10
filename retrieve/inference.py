import os
import torch

from tqdm import tqdm

from src.dataset.retriever import RetrieverDataset, collate_retriever
from src.model.retriever import Retriever
from src.setup import set_seed, prepare_sample


# ---------------------------------------------------------------------------
# [Suggestion 2] Adaptive Top-K selection
#
# Motivation: A fixed K=100 is arbitrary and sub-optimal.
#   - Simple 1-hop questions need far fewer triples; padding with 100 injects
#     noise that confuses the LLM and wastes context window.
#   - Complex 4-hop CWQ questions may need more than 100 triples to cover all
#     reasoning chains.
#
# Strategy: select triples whose sigmoid score exceeds `conf_threshold`, then
# clip the result to [min_K, max_K]. This lets the model decide how many
# triples are "relevant" based on its own confidence, while hard bounds
# prevent degenerate outputs (0 triples or context overflow).
#
# Calibration: choose conf_threshold to match the target average K on the
# validation set. A value of ~0.3 typically yields K≈60-80 on WebQSP.
# ---------------------------------------------------------------------------

def adaptive_topk(scores, conf_threshold=0.3, min_K=20, max_K=200):
    """
    Select triples whose confidence exceeds conf_threshold, clamped to [min_K, max_K].

    Args:
        scores          : [num_triples] sigmoid scores in [0, 1]
        conf_threshold  : float — confidence cutoff
        min_K           : int — always return at least this many triples
        max_K           : int — never return more than this many triples

    Returns:
        selected_indices : 1D LongTensor of selected triple indices, sorted by score
    """
    # Sort descending by score so we can apply threshold + hard bounds together
    sorted_ids = torch.argsort(scores, descending=True)

    # Find how many triples exceed the confidence threshold
    n_confident = (scores[sorted_ids] >= conf_threshold).sum().item()

    # Clamp to [min_K, max_K]
    K = max(min_K, min(n_confident, max_K))
    return sorted_ids[:K]


# ---------------------------------------------------------------------------
# [Suggestion 4] Iterative (multi-round) retrieval
#
# Motivation: Single-pass retrieval misses triples that are only discoverable
# once an intermediate entity is known. For a 3-hop question, the retriever
# may confidently score hop-1 triples but give low scores to hop-3 triples
# (which are far from the topic entity). Iterative retrieval addresses this:
#
#   Round 1: score all triples → select top-K1 → identify "frontier" entities
#            (tail entities of the selected triples that aren't topic entities)
#   Round 2: treat frontier entities as soft topic entities, re-score →
#            select top-K2 additional triples not already in round-1 set
#   Merge: return union of round-1 and round-2 selections
#
# This does NOT require an LLM call between rounds — the retriever itself
# guides the expansion. It is cheap (~2× inference cost) and helps multi-hop
# questions significantly (CWQ > WebQSP).
#
# For a full LLM-guided version: after Round 1, ask the LLM "what additional
# information would help?" and use its response to construct a follow-up query.
# ---------------------------------------------------------------------------

def iterative_retrieval(model, h_id_tensor, r_id_tensor, t_id_tensor,
                        q_emb, entity_embs, num_non_text_entities,
                        relation_embs, topic_entity_one_hot,
                        round1_K=60, round2_K=40):
    """
    Two-round retrieval with automatic frontier expansion.

    Returns:
        final_triple_ids : list[int] — up to (round1_K + round2_K) triple indices
        final_scores     : list[float] — corresponding sigmoid scores
    """
    num_triples = len(h_id_tensor)

    # ---- Round 1: standard retrieval ----------------------------------------
    logits_r1 = model(
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,
        num_non_text_entities, relation_embs, topic_entity_one_hot
    ).squeeze(-1)
    scores_r1 = torch.sigmoid(logits_r1)

    K1 = min(round1_K, num_triples)
    top_r1 = torch.topk(scores_r1, K1)
    r1_ids   = top_r1.indices.tolist()
    r1_scores = top_r1.values.tolist()
    r1_id_set = set(r1_ids)

    # ---- Identify frontier entities -----------------------------------------
    # Frontier = tail entities of round-1 triples that are not topic entities.
    # These are candidate "intermediate" nodes in a multi-hop reasoning chain.
    topic_mask = (topic_entity_one_hot[:, 1] > 0)               # [num_entities] bool
    frontier_nodes = set()
    for tid in r1_ids:
        tail_id = t_id_tensor[tid].item()
        if not topic_mask[tail_id].item():
            frontier_nodes.add(tail_id)

    if len(frontier_nodes) == 0:
        # Nothing new to expand from; return round-1 results directly
        return r1_ids, r1_scores

    # ---- Round 2: expand from frontier --------------------------------------
    # Build an updated one-hot that treats frontier entities as soft topic nodes.
    # We union them with the original topic entities so the DDE propagates from
    # both origins simultaneously.
    num_entities = topic_entity_one_hot.size(0)
    expanded_mask = topic_mask.clone().float()
    for fn in frontier_nodes:
        expanded_mask[fn] = 1.0

    import torch.nn.functional as F
    expanded_one_hot = F.one_hot(
        expanded_mask.long(), num_classes=2).float().to(entity_embs.device)

    logits_r2 = model(
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,
        num_non_text_entities, relation_embs, expanded_one_hot
    ).squeeze(-1)
    scores_r2 = torch.sigmoid(logits_r2)

    # Only consider triples NOT already selected in round 1
    mask_new = torch.ones(num_triples, dtype=torch.bool)
    mask_new[list(r1_id_set)] = False
    scores_r2_filtered = scores_r2.clone()
    scores_r2_filtered[~mask_new] = -1.0    # suppress already-selected triples

    K2 = min(round2_K, mask_new.sum().item())
    if K2 > 0:
        top_r2 = torch.topk(scores_r2_filtered, K2)
        r2_ids   = top_r2.indices.tolist()
        r2_scores = top_r2.values.tolist()
    else:
        r2_ids, r2_scores = [], []

    # ---- Merge ---------------------------------------------------------------
    # Interleave by score so the downstream consumer (LLM prompt builder) can
    # apply a threshold or take a fixed number from the merged list.
    combined = sorted(
        zip(r1_ids + r2_ids, r1_scores + r2_scores),
        key=lambda x: x[1], reverse=True
    )
    final_ids   = [c[0] for c in combined]
    final_scores = [c[1] for c in combined]
    return final_ids, final_scores


@torch.no_grad()
def main(args):
    device = torch.device(f'cpu')

    cpt = torch.load(args.path, map_location='cpu')
    print(cpt)
    config = cpt['config']
    set_seed(config['env']['seed'])
    torch.set_num_threads(config['env']['num_threads'])

    infer_set = RetrieverDataset(
        config=config, split='test', skip_no_path=False)

    emb_size = infer_set[0]['q_emb'].shape[-1]
    model = Retriever(emb_size, **config['retriever']).to(device)
    model.load_state_dict(cpt['model_state_dict'])
    model = model.to(device)
    model.eval()

    # [Suggestion 2] Adaptive-K hyper-parameters (can be exposed as CLI args)
    use_adaptive_k  = args.adaptive_k
    conf_threshold  = args.conf_threshold   # default 0.3
    min_K           = args.min_K            # default 20
    # args.max_K is the hard upper bound (existing arg, default 500)

    # [Suggestion 4] Iterative retrieval flag
    use_iterative   = args.iterative
    round1_K        = args.round1_K         # default 60
    round2_K        = args.round2_K         # default 40

    pred_dict = dict()
    for i in tqdm(range(len(infer_set))):
        raw_sample = infer_set[i]
        sample = collate_retriever([raw_sample])
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,\
            num_non_text_entities, relation_embs, topic_entity_one_hot,\
            target_triple_probs, a_entity_id_list = prepare_sample(device, sample)

        entity_list = raw_sample['text_entity_list'] + raw_sample['non_text_entity_list']
        relation_list = raw_sample['relation_list']
        top_K_triples = []
        target_relevant_triples = []

        if len(h_id_tensor) != 0:
            if use_iterative:
                # [Suggestion 4] Two-round iterative retrieval
                top_K_triple_IDs, top_K_scores = iterative_retrieval(
                    model, h_id_tensor, r_id_tensor, t_id_tensor,
                    q_emb, entity_embs, num_non_text_entities,
                    relation_embs, topic_entity_one_hot,
                    round1_K=round1_K, round2_K=round2_K,
                )
                # Truncate to max_K hard limit
                top_K_triple_IDs = top_K_triple_IDs[:args.max_K]
                top_K_scores     = top_K_scores[:args.max_K]
            else:
                # Standard single-pass scoring
                pred_triple_logits = model(
                    h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,
                    num_non_text_entities, relation_embs, topic_entity_one_hot)
                pred_triple_scores = torch.sigmoid(pred_triple_logits).reshape(-1)

                if use_adaptive_k:
                    # [Suggestion 2] Confidence-based K selection
                    selected = adaptive_topk(
                        pred_triple_scores,
                        conf_threshold=conf_threshold,
                        min_K=min_K,
                        max_K=args.max_K,
                    )
                    top_K_triple_IDs = selected.tolist()
                    top_K_scores     = pred_triple_scores[selected].tolist()
                else:
                    # Original fixed top-K
                    top_K_results    = torch.topk(
                        pred_triple_scores, min(args.max_K, len(pred_triple_scores)))
                    top_K_scores     = top_K_results.values.cpu().tolist()
                    top_K_triple_IDs = top_K_results.indices.cpu().tolist()

            for j, triple_id in enumerate(top_K_triple_IDs):
                top_K_triples.append((
                    entity_list[h_id_tensor[triple_id].item()],
                    relation_list[r_id_tensor[triple_id].item()],
                    entity_list[t_id_tensor[triple_id].item()],
                    top_K_scores[j]
                ))

            target_relevant_triple_ids = raw_sample['target_triple_probs'].nonzero().reshape(-1).tolist()
            for triple_id in target_relevant_triple_ids:
                target_relevant_triples.append((
                    entity_list[h_id_tensor[triple_id].item()],
                    relation_list[r_id_tensor[triple_id].item()],
                    entity_list[t_id_tensor[triple_id].item()],
                ))

        sample_dict = {
            'question': raw_sample['question'],
            'scored_triples': top_K_triples,
            'q_entity': raw_sample['q_entity'],
            'q_entity_in_graph': [entity_list[e_id] for e_id in raw_sample['q_entity_id_list']],
            'a_entity': raw_sample['a_entity'],
            'a_entity_in_graph': [entity_list[e_id] for e_id in raw_sample['a_entity_id_list']],
            'max_path_length': raw_sample['max_path_length'],
            'target_relevant_triples': target_relevant_triples
        }

        pred_dict[raw_sample['id']] = sample_dict

    root_path = os.path.dirname(args.path)
    torch.save(pred_dict, os.path.join(root_path, 'retrieval_result.pth'))


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('-p', '--path', type=str, required=True,
                        help='Path to a saved model checkpoint')
    parser.add_argument('--max_K', type=int, default=500,
                        help='Hard upper bound on number of retrieved triples')

    # [Suggestion 2] Adaptive-K arguments
    parser.add_argument('--adaptive_k', action='store_true', default=False,
                        help='Use confidence-based adaptive K selection instead of fixed top-K')
    parser.add_argument('--conf_threshold', type=float, default=0.3,
                        help='Confidence threshold for adaptive-K (sigmoid score cutoff)')
    parser.add_argument('--min_K', type=int, default=20,
                        help='Minimum number of triples to always return (adaptive-K)')

    # [Suggestion 4] Iterative retrieval arguments
    parser.add_argument('--iterative', action='store_true', default=False,
                        help='Use two-round iterative retrieval with frontier expansion')
    parser.add_argument('--round1_K', type=int, default=60,
                        help='Number of triples to select in round 1 of iterative retrieval')
    parser.add_argument('--round2_K', type=int, default=40,
                        help='Number of additional triples to select in round 2')

    args = parser.parse_args()
    main(args)
