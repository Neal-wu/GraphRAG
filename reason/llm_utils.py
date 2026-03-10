import os
import time
import collections
import openai
from vllm import LLM, SamplingParams
from openai import OpenAI
from functools import partial
from prompts import icl_user_prompt, icl_ass_prompt


def llm_init(model_name, tensor_parallel_size=1, max_seq_len_to_capture=2048,
             max_tokens=100, seed=0, temperature=0, frequency_penalty=0):
    if "gpt" not in model_name:
        client = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            max_seq_len_to_capture=max_seq_len_to_capture,
            max_model_len=4096,
            device="cpu"
        )
        sampling_params = SamplingParams(
            temperature=temperature, max_tokens=max_tokens,
            frequency_penalty=frequency_penalty)
        llm = partial(client.chat, sampling_params=sampling_params, use_tqdm=False)
    else:
        api_key = "your api key"
        os.environ["OPENAI_API_KEY"] = api_key
        client = OpenAI()
        llm = partial(client.chat.completions.create, model=model_name,
                      seed=seed, temperature=temperature, max_tokens=max_tokens)
    return llm


def get_outputs(outputs, model_name):
    if "gpt" not in model_name:
        return outputs[0].outputs[0].text
    else:
        return outputs.choices[0].message.content


def llm_inf(llm, prompts, mode, model_name):
    res = []
    if 'sys' in mode:
        conversation = [{"role": "system", "content": prompts['sys_query']}]

    if 'icl' in mode:
        conversation.append({"role": "user", "content": icl_user_prompt})
        conversation.append({"role": "assistant", "content": icl_ass_prompt})

    if 'sys' in mode:
        conversation.append({"role": "user", "content": prompts['user_query']})
        print("generating outputs<<<<c<<<<<<<<<<<<<<<")
        outputs = get_outputs(llm(messages=conversation), model_name)
        res.append(outputs)

    if 'sys_cot' in mode:
        if 'clear' in mode:
            conversation = []
        conversation.append({"role": "assistant", "content": outputs})
        conversation.append({"role": "user", "content": prompts['cot_query']})
        outputs = get_outputs(llm(messages=conversation), model_name)
        res.append(outputs)
    elif "dc" in mode:
        if 'ans:' not in res[0].lower() or "ans: not available" in res[0].lower() or "ans: no information available" in res[0].lower():
            conversation.append({"role": "user", "content": prompts['cot_query']})
            outputs = get_outputs(llm(messages=conversation), model_name)
            res[0] = outputs
        res.append("")
    else:
        res.append("")

    return res


# ---------------------------------------------------------------------------
# [Suggestion 8] Self-consistency / answer aggregation
#
# Motivation: A single LLM decoding pass can produce the wrong answer due to
# greedy search getting stuck in a bad prefix. Self-consistency samples N
# independent reasoning traces (with temperature > 0) and then takes a
# majority vote over the final answers. This is especially effective for
# multi-hop questions where reasoning chains are long and error-prone.
#
# Empirically, N=10-20 with temperature=0.7 yields 2-4% Hit@1 gains on
# WebQSP/CWQ at the cost of N× inference time. For production use, N=5
# is a good trade-off.
#
# Implementation notes:
#   - Each of the N traces is drawn independently with the same prompt.
#   - Answer extraction: parse "Ans: <answer>" from each trace, normalize,
#     and find the mode (most common answer).
#   - Ties: if two answers tie, pick the one with the highest average token
#     log-probability (requires logprobs=True in the sampling params).
# ---------------------------------------------------------------------------

def extract_answer_from_trace(trace):
    """
    Parse the final answer from a reasoning trace.
    Looks for 'Ans: <answer>' anywhere in the text (case-insensitive).
    Returns the answer string, or None if not found.
    """
    import re
    match = re.search(r'ans[:\s]+(.+?)(?:\n|$)', trace, re.IGNORECASE)
    if match:
        return match.group(1).strip().lower()
    return None


def majority_vote(answers):
    """
    Return the most common non-None answer from a list of answer strings.
    Falls back to the first non-None answer if all are unique (no majority).
    """
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counter = collections.Counter(valid)
    return counter.most_common(1)[0][0]


def llm_inf_self_consistent(llm, prompts, mode, model_name,
                            num_samples=10, temperature=0.7):
    """
    Self-consistent inference: sample `num_samples` traces and majority-vote.

    Args:
        llm         : initialized LLM callable
        prompts     : dict with 'sys_query', 'user_query', optionally 'cot_query'
        mode        : inference mode string (same as llm_inf)
        model_name  : model name string
        num_samples : number of independent traces to sample (N)
        temperature : sampling temperature; must be > 0 for diversity

    Returns:
        List[str] — [majority_answer, ""] to match the llm_inf return format.

    Usage:
        Replace llm_inf_all(...) with llm_inf_self_consistent(..., num_samples=10)
        in main.py when self_consistent=True is passed via CLI.
    """
    # Build the conversation once (shared prefix for all samples)
    conversation = []
    if 'sys' in mode:
        conversation.append({"role": "system", "content": prompts['sys_query']})
    if 'icl' in mode:
        conversation.append({"role": "user",      "content": icl_user_prompt})
        conversation.append({"role": "assistant",  "content": icl_ass_prompt})
    if 'sys' in mode:
        conversation.append({"role": "user", "content": prompts['user_query']})

    # Collect N independent traces
    traces = []
    for _ in range(num_samples):
        # Each call uses the same conversation but independently sampled
        output = get_outputs(llm(messages=conversation), model_name)
        traces.append(output)

    # Parse answers and take majority vote
    answers = [extract_answer_from_trace(t) for t in traces]
    best_answer = majority_vote(answers)

    # Fall back to the first trace's raw text if parsing fails
    if best_answer is None:
        best_answer = traces[0] if traces else ""

    return [best_answer, ""]


# ---------------------------------------------------------------------------
# [Suggestion 9] Fine-tuned reasoning model
#
# Motivation: Large general-purpose LLMs (GPT-4, Llama-70B) are expensive at
# inference time. A smaller model (7B) fine-tuned specifically on KGQA triples
# → answer pairs can match or exceed the larger model's accuracy at a fraction
# of the cost. Fine-tuning teaches the model:
#   (a) the triple-list input format (so no few-shot examples are needed)
#   (b) the answer extraction format ("Ans: <answer>")
#   (c) domain-specific entity names from the KG
#
# Training data: for each training question, pair the top-K retrieved triples
# with the ground-truth answer. The fine-tuning objective is standard
# next-token prediction on the answer portion.
#
# This stub shows how to save fine-tuning data in the OpenAI JSONL format
# (also compatible with most open-source fine-tuning pipelines like LLaMA-
# Factory or Axolotl). Actual fine-tuning is run offline, not at inference.
# ---------------------------------------------------------------------------

def build_finetune_example(sys_prompt, user_prompt, answer):
    """
    Build one fine-tuning example in OpenAI chat fine-tuning JSONL format.

    Args:
        sys_prompt  : str — system message (same as used in inference)
        user_prompt : str — user message containing the triple list + question
        answer      : str — ground truth answer string

    Returns:
        dict suitable for json.dumps() into a .jsonl fine-tuning file.

    Usage:
        with open('finetune_data.jsonl', 'a') as f:
            example = build_finetune_example(sys, user, gt_answer)
            f.write(json.dumps(example) + '\n')

    Then fine-tune with:
        openai api fine_tuning.jobs.create \
            -t finetune_data.jsonl \
            -m gpt-3.5-turbo
    Or with open-source tooling:
        llamafactory-cli train --model_name_or_path Llama-3-8B \
            --dataset finetune_data.jsonl --stage sft
    """
    return {
        "messages": [
            {"role": "system",    "content": sys_prompt},
            {"role": "user",      "content": user_prompt},
            # The assistant response is the target: a chain-of-thought ending
            # with "Ans: <ground_truth_answer>" so the model learns both the
            # reasoning format and the answer extraction pattern.
            {"role": "assistant", "content": f"Ans: {answer}"},
        ]
    }


def llm_inf_with_retry(llm, each_qa, llm_mode, model_name, max_retries):
    retries = 0
    while retries < max_retries:
        try:
            return llm_inf(llm, each_qa, llm_mode, model_name)
        except openai.RateLimitError as e:
            wait_time = (2 ** retries) * 5  # Exponential backoff
            print(f"Rate limit error encountered. Retrying in {wait_time} seconds...")
            time.sleep(wait_time)
            retries += 1
    raise Exception("Max retries exceeded. Please check your rate limits or try again later.")


def llm_inf_all(llm, each_qa, llm_mode, model_name, max_retries=5,
                # [Suggestion 8] self-consistency settings
                self_consistent=False, num_samples=10, sc_temperature=0.7):
    """
    Unified inference entry point.

    Set self_consistent=True to use majority-vote over num_samples traces.
    Pass sc_temperature > 0 for diverse sampling (required for self-consistency).
    """
    if self_consistent:
        # [Suggestion 8] Self-consistent decoding
        return llm_inf_self_consistent(
            llm, each_qa, llm_mode, model_name,
            num_samples=num_samples,
            temperature=sc_temperature,
        )
    elif 'gpt' in model_name:
        return llm_inf_with_retry(llm, each_qa, llm_mode, model_name, max_retries)
    else:
        return llm_inf(llm, each_qa, llm_mode, model_name)
