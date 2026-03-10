import os
import re
import json
import torch
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from datasets import load_dataset
from .prepare_prompts import unique_preserve_order


def get_subgraphs(dataset_name, split):
    input_file = os.path.join("rmanluo", f"RoG-{dataset_name}")
    return load_dataset(input_file, split=split)


def extract_reasoning_paths(text):
    pattern = r"Reasoning Paths:(.*?)\n\nQuestion:"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        reasoning_paths = match.group(1).strip()
        return reasoning_paths
    else:
        return None


def add_good_triplets_from_rog(data):
    print("Adding good triplets from ROG...")
    total_good_triplets = 0
    total_good_triplets_in_graph = 0
    total_good_triplets_not_in_graph = 0
    for idx, each_qa in enumerate(tqdm(data)):
        all_paths = extract_reasoning_paths(each_qa["input"]).split("\n")
        data[idx]["good_paths_rog"] = all_paths
        all_good_triplets = []
        for each_path in all_paths:
            each_path = each_path.split(" -> ")
            good_triplets = []
            i = 0
            while i < len(each_path):
                if i + 2 < len(each_path):
                    triplet = (each_path[i], each_path[i + 1], each_path[i + 2])
                    temp_triplet = (each_path[i + 2], each_path[i + 1], each_path[i])
                    total_good_triplets += 1
                    good_triplets.append(triplet)
                i += 2
            all_good_triplets.extend(good_triplets)
        data[idx]["good_triplets_rog"] = unique_preserve_order(all_good_triplets)
    return data


def add_gt_if_not_present(triple_score_dict):
    st = [','.join(list(each)[:3]) for each in triple_score_dict['scored_triples']]
    tt = [','.join(list(each)[:3]) for each in triple_score_dict['target_relevant_triples']]
    for each in tt:
        if each in st:
            continue
        else:
            triple_score_dict["scored_triples"].insert(0, tuple(each.split(',')))
    return triple_score_dict["scored_triples"]


def add_scored_triplets(data, score_dict_path, prompt_mode):
    print("Adding scored triplets...")
    new_data = []
    cnt = 0
    triple_score_dict = torch.load(score_dict_path, weights_only=False)

    running_baselines = False
    if 'triples' in triple_score_dict[next(iter(triple_score_dict))]:
        running_baselines = True
        for k, v in tqdm(triple_score_dict.items()):
            triple_score_dict[k]['scored_triples'] = v['triples']

    for each_qa in tqdm(data):
        if each_qa["id"] in triple_score_dict:
            if 'gt' in prompt_mode:
                scored_triples = add_gt_if_not_present(triple_score_dict[each_qa["id"]])
            else:
                scored_triples = triple_score_dict[each_qa["id"]]["scored_triples"]
            each_qa['scored_triplets'] = scored_triples
            new_data.append(each_qa)
        else:
            print(f"Triplets not found for {each_qa['id']}")
            if running_baselines:
                each_qa['scored_triplets'] = [('', '', '')]
                new_data.append(each_qa)
            else:
                cnt += 1
    print(f"Triplets not found for {cnt} questions")
    return new_data


def sample_random_triplets(data, num_triplets, seed=0):
    print(f"Sampling {num_triplets} random triplets...")
    np.random.seed(seed)
    for idx, each_qa in enumerate(tqdm(data)):
        all_triplets = np.array(each_qa["graph"])
        sampled_triplets = np.random.permutation(all_triplets)[:num_triplets]
        data[idx][f"sampled_triplets_{num_triplets}"] = sampled_triplets.tolist()
    return data


# ---------------------------------------------------------------------------
# [Suggestion 6] Graph-structured triple prompts
#
# Motivation: Feeding triples as a flat unordered list loses structural
# information. The LLM must mentally group triples by entity to understand
# the graph, which is cognitively expensive and error-prone for longer
# contexts. Grouping triples by their head entity gives the LLM a natural
# adjacency-list view of the subgraph, reducing hallucination and improving
# multi-hop reasoning.
#
# Example flat (original):
#   Obama, place_of_birth, Hawaii
#   Hawaii, located_in, USA
#   Obama, spouse, Michelle
#
# Example grouped (structured):
#   Obama:
#     - place_of_birth → Hawaii
#     - spouse → Michelle
#   Hawaii:
#     - located_in → USA
#
# The grouped format also makes it easier for the LLM to identify which
# entities it has already "visited" in a chain-of-thought reasoning trace.
# ---------------------------------------------------------------------------

def group_triples_by_entity(scored_triples):
    """
    Re-formats a flat list of (head, relation, tail, score) tuples into a
    dict mapping each head entity to its list of (relation, tail, score).

    Args:
        scored_triples : list of (head, relation, tail, score) or (h, r, t)

    Returns:
        dict: { head_entity_str -> [(relation, tail, score), ...] }
              sorted by head entity name for deterministic prompt order.
    """
    grouped = defaultdict(list)
    for triple in scored_triples:
        head = triple[0]
        rel  = triple[1]
        tail = triple[2]
        score = triple[3] if len(triple) > 3 else None
        grouped[head].append((rel, tail, score))
    return dict(sorted(grouped.items()))


def format_grouped_triples_as_text(grouped, max_triples=100):
    """
    Converts the grouped triple dict into a human-readable string for the
    LLM prompt. Triples are ordered by score (descending) within each entity
    group so the most relevant facts appear first.

    Args:
        grouped     : output of group_triples_by_entity()
        max_triples : hard cap on total triples included (budget for context)

    Returns:
        str — formatted knowledge graph text for insertion into a prompt.

    Example output:
        Barack_Obama:
          - place_of_birth → Hawaii (score: 0.92)
          - spouse → Michelle_Obama (score: 0.87)
        Hawaii:
          - located_in → United_States (score: 0.81)
    """
    lines = []
    total = 0
    for head, edges in grouped.items():
        if total >= max_triples:
            break
        # Sort edges by score descending (None scores go last)
        edges_sorted = sorted(
            edges, key=lambda x: (x[2] is not None, x[2] if x[2] is not None else 0),
            reverse=True)
        lines.append(f"{head}:")
        for rel, tail, score in edges_sorted:
            if total >= max_triples:
                break
            score_str = f" (score: {score:.2f})" if score is not None else ""
            lines.append(f"  - {rel} → {tail}{score_str}")
            total += 1
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# [Suggestion 7] Explicit path prompting
#
# Motivation: Multi-hop reasoning requires the LLM to mentally chain triples.
# Presenting explicit paths (sequences of connected triples from a topic
# entity to a candidate answer entity) reduces the cognitive load on the LLM
# and makes multi-hop inference more reliable.
#
# Example path:
#   Barack_Obama → place_of_birth → Hawaii → part_of → United_States
#
# We enumerate paths by doing a simple BFS/DFS from each topic entity through
# the scored triple set. Only triples above a score threshold are included to
# keep paths relevant. Paths are sorted by length (shortest first) and by
# minimum triple score (highest first) as a tie-breaker.
#
# This is complementary to Suggestion 6: use grouped format for context-rich
# prompts and path format for chain-of-thought scaffolding.
# ---------------------------------------------------------------------------

def build_adjacency(scored_triples, score_threshold=0.0):
    """
    Build an adjacency list from scored triples for path enumeration.

    Args:
        scored_triples  : list of (head, relation, tail, score)
        score_threshold : only include triples above this score

    Returns:
        dict: { head_entity -> [(relation, tail_entity, score), ...] }
    """
    adj = defaultdict(list)
    for triple in scored_triples:
        head, rel, tail = triple[0], triple[1], triple[2]
        score = triple[3] if len(triple) > 3 else 1.0
        if score >= score_threshold:
            adj[head].append((rel, tail, score))
    return adj


def enumerate_paths(adj, start_entities, max_hops=3, max_paths=20,
                    score_threshold=0.0):
    """
    BFS from each topic (start) entity to enumerate all paths up to max_hops.

    Args:
        adj             : adjacency list from build_adjacency()
        start_entities  : list of topic entity strings
        max_hops        : maximum path length (number of triples)
        max_paths       : maximum total paths to return
        score_threshold : minimum score for each edge on a path

    Returns:
        List of paths, where each path is a list of (head, relation, tail, score)
        tuples. Paths are sorted shortest-first, then by minimum edge score.
    """
    paths = []
    # BFS state: (current_entity, path_so_far, visited_entities)
    queue = [(entity, [], {entity}) for entity in start_entities]

    while queue and len(paths) < max_paths * 2:
        node, path, visited = queue.pop(0)

        if len(path) > 0:
            # Record any non-empty path as a valid partial path
            paths.append(path.copy())

        if len(path) >= max_hops:
            continue

        for rel, tail, score in adj.get(node, []):
            if tail not in visited and score >= score_threshold:
                new_path = path + [(node, rel, tail, score)]
                queue.append((tail, new_path, visited | {tail}))

    # Sort: shortest first, then by minimum edge score descending
    paths.sort(key=lambda p: (len(p), -min(e[3] for e in p)))
    return paths[:max_paths]


def format_paths_as_text(paths):
    """
    Converts enumerated paths into a human-readable string for the LLM prompt.

    Example output:
        Path 1 (1 hop):
          Barack_Obama → place_of_birth → Hawaii
        Path 2 (2 hops):
          Barack_Obama → place_of_birth → Hawaii → part_of → United_States
    """
    lines = []
    for i, path in enumerate(paths):
        hop_count = len(path)
        hop_word = "hop" if hop_count == 1 else "hops"
        # Build the chain string: e0 → r0 → e1 → r1 → e2 → ...
        chain_parts = [path[0][0]]  # start entity
        for head, rel, tail, score in path:
            chain_parts.append(rel)
            chain_parts.append(tail)
        chain_str = " → ".join(chain_parts)
        lines.append(f"Path {i+1} ({hop_count} {hop_word}):")
        lines.append(f"  {chain_str}")
    return "\n".join(lines)


def add_structured_context(data, prompt_mode, score_threshold=0.0,
                           max_paths=15, max_hops=3):
    """
    Enriches each data sample with two additional context fields:
      - 'grouped_triples_text' : entity-grouped adjacency view (Suggestion 6)
      - 'path_text'            : enumerated paths from topic entities (Suggestion 7)

    These fields can be used by prompt builders (prepare_prompts.py) to
    construct richer LLM inputs. The original 'scored_triplets' field is
    preserved for backwards compatibility.

    Args:
        data            : list of QA dicts (output of add_scored_triplets)
        prompt_mode     : string — used to gate which format is active
        score_threshold : minimum triple score for inclusion in paths
        max_paths       : maximum paths per question for path prompting
        max_hops        : maximum path length in hops

    Usage in prompt builder:
        if 'grouped' in prompt_mode:
            context = each_qa['grouped_triples_text']
        elif 'paths' in prompt_mode:
            context = each_qa['path_text']
        else:
            context = <original flat triple formatting>
    """
    print("Adding structured context (grouped triples + paths)...")
    for idx, each_qa in enumerate(tqdm(data)):
        scored = each_qa.get('scored_triplets', [])

        # [Suggestion 6] Group triples by head entity
        grouped = group_triples_by_entity(scored)
        data[idx]['grouped_triples_text'] = format_grouped_triples_as_text(grouped)

        # [Suggestion 7] Enumerate paths from topic entities
        adj = build_adjacency(scored, score_threshold=score_threshold)
        topic_entities = each_qa.get('q_entity', [])
        if isinstance(topic_entities, str):
            topic_entities = [topic_entities]
        paths = enumerate_paths(
            adj, topic_entities,
            max_hops=max_hops, max_paths=max_paths,
            score_threshold=score_threshold,
        )
        data[idx]['path_text'] = format_paths_as_text(paths)

    return data


def get_data(dataset_name, pred_file_path, score_dict_path, split, prompt_mode,
             seed=0, triplets_to_sample=[50, 100, 200, 300],
             # [Suggestion 6,7] Set to True to add structured context fields
             add_structured=False,
             score_threshold=0.0, max_paths=15, max_hops=3):
    with open(pred_file_path, "r") as f:
        raw_data = [json.loads(line) for line in f]

    print("Loading subgraphs...")
    subgraphs = get_subgraphs(dataset_name, split)

    print("Adding subgraphs to data...")
    data = []
    for i, each_qa in enumerate(tqdm(raw_data)):
        assert each_qa["id"] == subgraphs[i]["id"]
        each_qa["graph"] = [tuple(each) for each in subgraphs[i]["graph"]]
        each_qa['a_entity'] = subgraphs[i]['a_entity']
        data.append(each_qa)

    data = add_good_triplets_from_rog(data)
    data = add_scored_triplets(data, score_dict_path, prompt_mode)

    # [Suggestion 6, 7] Optionally add graph-structured and path-based context.
    # Enable by passing add_structured=True (or via a 'grouped'/'paths' flag
    # in prompt_mode) so that prompt builders can use 'grouped_triples_text'
    # and 'path_text' fields instead of the raw 'scored_triplets' list.
    if add_structured or 'grouped' in prompt_mode or 'paths' in prompt_mode:
        data = add_structured_context(
            data, prompt_mode,
            score_threshold=score_threshold,
            max_paths=max_paths,
            max_hops=max_hops,
        )

    return data
