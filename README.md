# SubgraphRAG

**GraphRAG** is a two-stage pipeline for multi-hop Knowledge Graph Question Answering (KGQA). It combines a lightweight neural retriever to score relevant triples from a knowledge graph subgraph, followed by an LLM reasoning step to produce the final answer.

## Overview

Given a natural language question and a set of candidate triples from a knowledge graph (Freebase), the system:

1. **Retrieves** the most relevant triples using a learned MLP scorer with structural features. The retriever supports two encoding modes: the original Directed Diffusion Encoding (DDE) with uniform mean aggregation, and a relation-aware variant (RDDE) where aggregation weights are conditioned on both the relation type and the query. Additional structural features such as log-scaled entity in/out degree can be appended to enrich the triple representation. At inference time, the number of retrieved triples can be selected adaptively based on a confidence threshold rather than a fixed K, and an optional two-round iterative retrieval expands the initial selection by propagating through frontier entities to better cover multi-hop questions. The retriever is trained with binary cross-entropy on shortest-path weak labels, with optional InfoNCE trace supervision using LLM-cited triples as positives and non-cited triples as hard negatives, and optional REINFORCE policy gradient using downstream LLM answer correctness as the reward signal.
2. **Reasons** over the retrieved triples using an LLM (Llama-3.1-8B or GPT-4) to produce an answer. The retrieved triples can be presented to the LLM as a flat scored list, as an entity-grouped adjacency view, or as explicit multi-hop paths enumerated from topic entities. The reasoning stage supports standard greedy decoding as well as self-consistency decoding, which samples multiple traces and takes a majority vote over extracted answers. Fine-tuning data for a smaller domain-specialized reasoning model can also be exported during inference.

### Supported Datasets

| Dataset | Hops | KG | Split sizes |
|---------|------|----|-------------|
| WebQSP  | 1–2  | Freebase | ~3K / 250 / 1.6K (train/val/test) |
| CWQ     | 2–4  | Freebase | ~28K / 4K / 3.5K |

---

## Repository Structure

```
GraphRAG/
├── retrieve/               # Stage 1: Triple retrieval
│   ├── emb.py              # Embedding pre-computation
│   ├── train.py            # Retriever training (BCE, InfoNCE, REINFORCE)
│   ├── inference.py        # Retriever inference (fixed-K, adaptive-K, iterative)
│   ├── eval.py             # Retrieval evaluation
│   ├── configs/            # YAML configs for datasets
│   ├── requirements/       # Per-environment requirements
│   └── src/
│       ├── model/
│       │   └── retriever.py   # DDE, RDDE, structural features, MLP scorer
│       └── dataset/
│           └── retriever.py   # Dataset loading and path scoring
└── reason/                 # Stage 2: LLM reasoning
    ├── main.py             # Inference entry point
    ├── llm_utils.py        # LLM inference, self-consistency, fine-tuning helpers
    ├── preprocess/
    │   ├── prepare_data.py    # Data loading, grouped prompts, path enumeration
    │   └── prepare_prompts.py # Prompt templates
    └── metrics/            # Evaluation scripts
```

---

## Stage 1: Retrieval

### Installation

**Step 1a — Embedding environment:**
```bash
conda create -n gte_large_en_v1-5 python=3.10 -y
conda activate gte_large_en_v1-5
pip install -r retrieve/requirements/gte_large_en_v1-5.txt
pip install -U xformers --index-url https://download.pytorch.org/whl/cu121
```

**Step 1b — Retriever environment:**
```bash
conda create -n retriever python=3.10 -y
conda activate retriever
pip install -r retrieve/requirements/retriever.txt
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric==2.5.3
pip install pyg_lib==0.3.1 torch_scatter==2.1.2 torch_sparse==0.6.18 \
    -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
```

### Step 1: Embedding Pre-Computation

Pre-compute and cache entity/relation embeddings using `gte-large-en-v1.5`.

```bash
conda activate gte_large_en_v1-5
cd retrieve
python emb.py -d webqsp   # or -d cwq
```

Outputs are saved to `data_files/{dataset}/processed/` and `data_files/{dataset}/emb/gte-large-en-v1.5/`.

### Step 2: Train the Retriever

```bash
conda activate retriever
cd retrieve
python train.py -d webqsp   # or -d cwq
```

The best checkpoint is saved to `{dataset}_{timestamp}/cpt.pth`. Training curves are logged to Wandb.

To enable RDDE or structural features, set the following in `configs/retriever/webqsp.yaml`:

```yaml
retriever:
  use_rdde: true
  rdde_kwargs:
    num_relations: 1948
    q_dim: 1024
  use_struct_feats: true
```

To enable InfoNCE trace supervision or REINFORCE:

```yaml
train:
  lambda_trace: 1.0          # weight for InfoNCE loss (0 to disable)
  infonce_temperature: 0.1
  lambda_rl: 0.1             # weight for REINFORCE loss (0 to disable)
  rl_reward_cache: path/to/reward_cache.pth
```

### Step 3: Retriever Inference

```bash
python inference.py -p webqsp_Nov08-01:14:47/cpt.pth
```

To use adaptive-K selection:

```bash
python inference.py -p webqsp_Nov08-01:14:47/cpt.pth \
    --adaptive_k --conf_threshold 0.3 --min_K 20 --max_K 200
```

To use two-round iterative retrieval:

```bash
python inference.py -p webqsp_Nov08-01:14:47/cpt.pth \
    --iterative --round1_K 60 --round2_K 40
```

Retrieval results are saved alongside the checkpoint as `retrieval_result.pth`.

### Step 4: Evaluate Retrieval

```bash
python eval.py -d webqsp -p webqsp_Nov08-01:14:47/retrieval_result.pth
```

Reports answer-entity recall and shortest-path triple recall at various K values.

---

## Stage 2: Reasoning

### Installation

```bash
conda create -n reasoner python=3.10.14 -y
conda activate reasoner
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.5.5 openai==1.50.2 wandb
```

### Using Pre-Processed Retrieval Results

Download pre-processed retrieval results and reasoning outputs for full reproducibility:

```bash
huggingface-cli download siqim311/SubgraphRAG --revision main --local-dir ./
```

Then run inference:

```bash
cd reason
python main.py -d webqsp --prompt_mode scored_100
python main.py -d cwq --prompt_mode scored_100
```

To present triples as an entity-grouped adjacency view, use `grouped` in the prompt mode:

```bash
python main.py -d webqsp --prompt_mode grouped_scored_100
```

To present explicit multi-hop paths from topic entities, use `paths` in the prompt mode:

```bash
python main.py -d webqsp --prompt_mode paths_scored_100
```

### Using Custom Retrieval Results

Pass the path to your own retrieval result:

```bash
python main.py -d webqsp --prompt_mode scored_100 \
    -p ../retrieve/webqsp_Nov08-01:14:47/retrieval_result.pth
```

### Self-Consistency Decoding

To sample multiple reasoning traces and majority-vote on the answer, set `self_consistent=True` in the `llm_inf_all` call in `main.py`:

```python
res = llm_inf_all(llm, each_qa, llm_mode, model_name,
                  self_consistent=True, num_samples=10, sc_temperature=0.7)
```

### Using GPT Models

```bash
export OPENAI_API_KEY=your_key_here
python main.py -d webqsp --prompt_mode scored_100 \
    --model_name gpt-4o --llm_mode sys_icl_dc
```

---

## Results

Results (F1, exact match, hit@1) are saved to `reason/results/KGQA/{dataset}/SubgraphRAG/`.

To evaluate predictions:

```bash
cd reason
python metrics/evaluate_results_corrected.py \
    --prediction_file results/KGQA/webqsp/.../predictions.jsonl
```
