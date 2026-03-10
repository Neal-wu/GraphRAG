import numpy as np
import os
import pandas as pd
import time
import torch
import torch.nn.functional as F
import wandb

from collections import defaultdict
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config.retriever import load_yaml
from src.dataset.retriever import RetrieverDataset, collate_retriever
from src.model.retriever import Retriever
from src.setup import set_seed, prepare_sample
import multiprocessing


# ---------------------------------------------------------------------------
# [Suggestion 3] LLM-cited triple supervision (InfoNCE / trace loss)
#
# Motivation: BCE on shortest-path triples is a weak proxy for "what the LLM
# actually needs." A stronger signal comes from asking an LLM to answer with
# the full subgraph visible, then recording which triples it cites in its
# chain-of-thought. Those cited triples become positives; non-cited retrieved
# triples that still appear in the top-K become hard negatives.
#
# The InfoNCE objective encourages each positive (cited triple) to score
# higher than all hard negatives:
#
#   L_trace = -1/|P| * Σ_{p∈P} [ s_p/τ - log Σ_{j∈P∪N} exp(s_j/τ) ]
#
# where P = cited triples, N = non-cited top-K triples, τ = temperature.
#
# In practice:
#   1. Run Phase 0 (standard BCE) to get a trained retriever.
#   2. Use the retriever to produce top-K subgraphs for each question.
#   3. Feed each subgraph + question to an LLM; parse cited triple IDs from
#      the chain-of-thought (see reason/preprocess/prepare_data.py helpers).
#   4. Save cited_triple_masks alongside the dataset.
#   5. Re-run training (Phase 1) with lambda_trace > 0 to add L_trace.
# ---------------------------------------------------------------------------

def infonce_loss(pred_logits, cited_triple_mask, temperature=0.1):
    """
    InfoNCE loss for trace supervision.

    Args:
        pred_logits       : [num_triples] — raw scores from the retriever
        cited_triple_mask : [num_triples] bool — True for LLM-cited triples
        temperature       : float — controls sharpness (lower → harder)

    Returns:
        Scalar loss. Returns 0 if there are no positives or no negatives
        (e.g. LLM cited everything or nothing — skip gracefully).
    """
    pos_mask = cited_triple_mask.bool()
    neg_mask = ~pos_mask

    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        # Cannot compute contrastive loss without both positives and negatives
        return torch.tensor(0.0, device=pred_logits.device, requires_grad=True)

    pos_logits = pred_logits[pos_mask] / temperature   # [num_pos]
    neg_logits = pred_logits[neg_mask] / temperature   # [num_neg]

    # Denominator: logsumexp over all positives + all negatives
    all_logits = torch.cat([pos_logits, neg_logits])   # [num_pos + num_neg]
    log_denom = torch.logsumexp(all_logits, dim=0)

    # For each positive, compute log P(positive | all) and average
    loss = -(pos_logits - log_denom).mean()
    return loss


# ---------------------------------------------------------------------------
# [Suggestion 10] Joint end-to-end training via REINFORCE
#
# Motivation: The retriever is trained to maximize triple recall, but the
# downstream objective is LLM answer correctness. These objectives are
# misaligned: a set of triples can have high recall yet still confuse the LLM
# with irrelevant triples (noise). REINFORCE bridges this gap:
#
#   L_rl = -reward * Σ_{selected triples} log P(triple selected)
#
# where reward = 1 if the LLM answers correctly, 0 otherwise, and
# P(triple selected) = sigmoid(retriever_score).
#
# Practical considerations:
#   - Online REINFORCE requires an LLM call per training sample — very slow.
#   - Off-policy REINFORCE (cached rewards from previous epoch) is a cheap
#     approximation: save LLM correctness flags alongside each sample, then
#     update the retriever using those stale rewards. One epoch of staleness
#     is generally acceptable (PPO-style clipping can bound the drift).
#   - High reward variance is common; use a mean-baseline subtraction:
#       advantage = reward - mean(rewards_in_batch)
#     to reduce variance and stabilize gradients.
# ---------------------------------------------------------------------------

def reinforce_loss(pred_logits, selected_triple_mask, reward, baseline=0.0):
    """
    REINFORCE policy-gradient loss for retriever fine-tuning.

    Args:
        pred_logits          : [num_triples] — retriever raw scores
        selected_triple_mask : [num_triples] bool — which triples were shown to LLM
        reward               : float — 1 if LLM correct, 0 otherwise
        baseline             : float — running mean reward (for variance reduction)

    Returns:
        Scalar loss.

    Usage (off-policy, one-epoch lag):
        cached_reward[sample_id] is computed during inference and stored on disk.
        During next training epoch, load cached_reward[sample_id] as `reward`.
        This avoids needing a live LLM call inside the training loop.
    """
    # Advantage: subtract baseline to reduce gradient variance
    advantage = reward - baseline

    # Log probability of each selected triple under the current policy
    log_probs = F.logsigmoid(pred_logits[selected_triple_mask])

    # Policy gradient: maximize E[advantage * log P(selection)]
    # → minimize -advantage * mean(log P)
    return -advantage * log_probs.mean()


@torch.no_grad()
def eval_epoch(config, device, data_loader, model):
    model.eval()

    metric_dict = defaultdict(list)

    for sample in tqdm(data_loader):
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,\
        num_non_text_entities, relation_embs, topic_entity_one_hot,\
        target_triple_probs, a_entity_id_list = prepare_sample(device, sample)

        pred_triple_logits = model(
            h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,
            num_non_text_entities, relation_embs, topic_entity_one_hot).reshape(-1)

        # Triple ranking
        sorted_triple_ids_pred = torch.argsort(
            pred_triple_logits, descending=True).cpu()
        triple_ranks_pred = torch.empty_like(sorted_triple_ids_pred)
        triple_ranks_pred[sorted_triple_ids_pred] = torch.arange(
            len(triple_ranks_pred))

        target_triple_ids = target_triple_probs.nonzero().squeeze(-1)
        num_target_triples = len(target_triple_ids)

        if num_target_triples == 0:
            continue

        num_total_entities = len(entity_embs) + num_non_text_entities
        for k in config['eval']['k_list']:
            recall_k_sample = (
                triple_ranks_pred[target_triple_ids] < k).sum().item()
            metric_dict[f'triple_recall@{k}'].append(
                recall_k_sample / num_target_triples)

            triple_mask_k = triple_ranks_pred < k
            entity_mask_k = torch.zeros(num_total_entities)
            entity_mask_k[h_id_tensor[triple_mask_k]] = 1.
            entity_mask_k[t_id_tensor[triple_mask_k]] = 1.
            recall_k_sample_ans = entity_mask_k[a_entity_id_list].sum().item()
            metric_dict[f'ans_recall@{k}'].append(
                recall_k_sample_ans / len(a_entity_id_list))

    for key, val in metric_dict.items():
        metric_dict[key] = np.mean(val)

    return metric_dict


def train_epoch(device, train_loader, model, optimizer,
                # [Suggestion 3] InfoNCE (trace supervision) settings
                lambda_trace=0.0,
                infonce_temperature=0.1,
                # [Suggestion 10] REINFORCE settings
                lambda_rl=0.0,
                rl_reward_cache=None):    # dict: sample_id → float reward
    """
    One training epoch.

    lambda_trace > 0 activates InfoNCE trace supervision (Suggestion 3).
    lambda_rl    > 0 activates REINFORCE policy gradient (Suggestion 10).

    Both are additive to the base BCE loss:
        L = L_bce + lambda_trace * L_trace + lambda_rl * L_rl
    """
    model.train()
    epoch_loss = 0

    # [Suggestion 10] Running mean reward baseline for variance reduction
    reward_baseline = (
        float(np.mean(list(rl_reward_cache.values())))
        if rl_reward_cache else 0.0
    )

    for sample in tqdm(train_loader):
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,\
        num_non_text_entities, relation_embs, topic_entity_one_hot,\
        target_triple_probs, a_entity_id_list = prepare_sample(device, sample)

        if len(h_id_tensor) == 0:
            continue

        pred_triple_logits = model(
            h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs,
            num_non_text_entities, relation_embs, topic_entity_one_hot)
        target_triple_probs = target_triple_probs.to(device).unsqueeze(-1)

        # Base loss: binary cross-entropy on shortest-path weak labels
        loss = F.binary_cross_entropy_with_logits(
            pred_triple_logits, target_triple_probs)

        # [Suggestion 3] InfoNCE trace supervision
        # Requires: sample contains a 'cited_triple_mask' field (bool tensor
        # produced by the LLM annotation step — see reason/preprocess/).
        if lambda_trace > 0 and 'cited_triple_mask' in sample[0]:
            cited_mask = sample[0]['cited_triple_mask'].to(device)
            l_trace = infonce_loss(
                pred_triple_logits.squeeze(-1), cited_mask, infonce_temperature)
            loss = loss + lambda_trace * l_trace

        # [Suggestion 10] REINFORCE policy gradient
        # Requires: rl_reward_cache[sample_id] = LLM correctness flag (0/1)
        # populated from a previous inference pass (off-policy, one epoch lag).
        if lambda_rl > 0 and rl_reward_cache is not None:
            sample_id = sample[0].get('id')
            if sample_id in rl_reward_cache:
                reward = rl_reward_cache[sample_id]
                # Treat triples shown to LLM (top-K from previous epoch) as
                # the "selected" set. Here we approximate with top-100 by score.
                with torch.no_grad():
                    top_k = min(100, len(pred_triple_logits))
                    top_ids = torch.topk(
                        pred_triple_logits.squeeze(-1), top_k).indices
                    sel_mask = torch.zeros(
                        len(pred_triple_logits), dtype=torch.bool, device=device)
                    sel_mask[top_ids] = True
                l_rl = reinforce_loss(
                    pred_triple_logits.squeeze(-1), sel_mask,
                    reward, baseline=reward_baseline)
                loss = loss + lambda_rl * l_rl

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    epoch_loss /= len(train_loader)
    return {'loss': epoch_loss}


def main(args):
    # Modify the config file for advanced settings and extensions.
    config_file = f'configs/retriever/{args.dataset}.yaml'
    config = load_yaml(config_file)
    print(config)
    device = torch.device('cpu')
    num_threads = multiprocessing.cpu_count()
    torch.set_num_threads(num_threads)
    set_seed(config['env']['seed'])

    ts = time.strftime('%b%d-%H:%M:%S', time.gmtime())
    config_df = pd.json_normalize(config, sep='/')
    exp_prefix = config['train']['save_prefix']
    exp_name = f'{exp_prefix}_{ts}'
    os.makedirs(exp_name, exist_ok=True)

    train_set = RetrieverDataset(config=config, split='train')
    val_set = RetrieverDataset(config=config, split='val')

    train_loader = DataLoader(
        train_set, batch_size=1, shuffle=True, collate_fn=collate_retriever)
    val_loader = DataLoader(
        val_set, batch_size=1, collate_fn=collate_retriever)

    emb_size = train_set[0]['q_emb'].shape[-1]
    model = Retriever(emb_size, **config['retriever']).to(device)
    optimizer = Adam(model.parameters(), **config['optimizer'])

    # [Suggestion 3] Load lambda_trace from config if present
    lambda_trace = config.get('train', {}).get('lambda_trace', 0.0)
    infonce_temp  = config.get('train', {}).get('infonce_temperature', 0.1)

    # [Suggestion 10] Load per-sample LLM correctness cache if present
    # Expected format: { sample_id (str) -> reward (float 0 or 1) }
    rl_reward_cache_path = config.get('train', {}).get('rl_reward_cache', None)
    rl_reward_cache = None
    lambda_rl = config.get('train', {}).get('lambda_rl', 0.0)
    if rl_reward_cache_path and os.path.exists(rl_reward_cache_path):
        rl_reward_cache = torch.load(rl_reward_cache_path)
        print(f"Loaded RL reward cache ({len(rl_reward_cache)} entries) "
              f"from {rl_reward_cache_path}")

    num_patient_epochs = 0
    best_val_metric = 0
    for epoch in range(config['train']['num_epochs']):
        num_patient_epochs += 1

        val_eval_dict = eval_epoch(config, device, val_loader, model)
        target_val_metric = val_eval_dict['triple_recall@100']

        if target_val_metric >= best_val_metric:
            print(f"New best validation metric: {target_val_metric}")
            num_patient_epochs = 0
            best_val_metric = target_val_metric
            best_state_dict = {
                'config': config,
                'model_state_dict': model.state_dict()
            }
            torch.save(best_state_dict, os.path.join(exp_name, f'cpt.pth'))

            val_log = {'val/epoch': epoch}
            for key, val in val_eval_dict.items():
                val_log[f'val/{key}'] = val

        train_log_dict = train_epoch(
            device, train_loader, model, optimizer,
            lambda_trace=lambda_trace,
            infonce_temperature=infonce_temp,
            lambda_rl=lambda_rl,
            rl_reward_cache=rl_reward_cache,
        )

        train_log_dict.update({
            'num_patient_epochs': num_patient_epochs,
            'epoch': epoch
        })

        if num_patient_epochs == config['train']['patience']:
            break


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, required=True,
                        choices=['webqsp', 'cwq'], help='Dataset name')
    args = parser.parse_args()

    main(args)
