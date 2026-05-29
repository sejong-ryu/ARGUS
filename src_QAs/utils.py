import re
import string
import pandas as pd
import numpy as np
import os
import torch
import torch.nn.functional as F
import ujson as json


############################## evaluate function ##############################
## evaluate open-book QA
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

            
############################## Input template function ##############################

def build_inputs_for_model(args, tokenizer, prompt, gen_max_length: int, max_length: int, device, is_chat):
    if is_chat:
        gen_max_length = gen_max_length + 1
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        processed_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        processed_prompt = prompt

    tokenized_inputs = tokenizer(
        processed_prompt,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length - gen_max_length,
    )
    tokenized_inputs["input_ids"] = tokenized_inputs["input_ids"].to(device)
    tokenized_inputs["attention_mask"] = tokenized_inputs["attention_mask"].to(device)

    return tokenized_inputs, processed_prompt, gen_max_length

############################## save and load data ##############################

def load_parquet_data(dataset_path: str):
    data = pd.read_parquet(dataset_path)
    return data.to_dict(orient="records")

def save_as_parquet(path_to_save: str, data_to_save):
    make_dir(path_to_save)
    df = pd.DataFrame(data_to_save)
    df.to_parquet(path_to_save, index=False)
    print(f'file saved in {path_to_save}')
    
def append_jsonl(path, record):
    with open(path, "a") as f:
        json.dump(record, f)
        f.write("\n")
        
def append_json(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, "w") as f:
            f.write("[")
            json.dump(record, f)
            f.write("]")
        return

    with open(path, "r+b") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
        if last != b"]":
            raise ValueError("Invalid JSON array file")

        f.seek(-1, os.SEEK_END)
        f.truncate()
        f.write(b",")
        f.write(json.dumps(record).encode("utf-8"))
        f.write(b"]")

def make_dir(path: str):
    dir_path = os.path.dirname(path)
    os.makedirs(dir_path, exist_ok=True)


############################## aggregation function ##############################

def list_aggregate(operation, lists, weights=None):
    assert len(lists) > 0, "lists must not be empty"
    length = len(lists[0])
    assert all(len(lst) == length for lst in lists), "All lists must have the same length."

    if weights is None:
        weights = [1.0] * len(lists)
    assert len(weights) == len(lists), "weights length must match number of lists."

    out = []
    for values in zip(*lists):  # values = (v1, v2, v3, ...)
        if operation == 'add':
            # weighted sum
            out.append(sum(w * v for w, v in zip(weights, values)))
        
        elif operation == 'sub':
            # weighted subtraction
            out.append(sum([w * v if i == 0 else -w * v for i, (w, v) in enumerate(zip(weights, values))]))

        elif operation == 'mul':
            # weighted product: v1^w1 * v2^w2 * ...
            prod = 1.0
            for w, v in zip(weights, values):
                prod *= (v * w)
            out.append(prod)
            
        elif operation == 'div':
            # weighted division: v1^w1 / v2^w2 / ...
            div = values[0] * weights[0]
            for w, v in zip(weights[1:], values[1:]):
                div /= (v * w)
            out.append(div)

        else:
            raise ValueError("Unsupported operation.")

    return out


############################## hook functions ##############################

class StepSumAccumulator:
    """
    Sum outputs across selected layers at each forward call.
    Stores only one tensor per forward step, not one tensor per layer.
    """

    def __init__(self, selected_layers_1based, accum_device='cuda:0'):
        self.selected_layers_0based = sorted([l - 1 for l in selected_layers_1based])
        self.selected_set = set(self.selected_layers_0based)
        self.num_selected = len(self.selected_layers_0based)
        self.accum_device = accum_device

        self.current_sum = None
        self.current_count = 0
        self.outputs = []   # one tensor per forward call

    def update(self, layer_idx, x):
        if layer_idx not in self.selected_set:
            return

        x_det = x.detach().to(self.accum_device, non_blocking=True)

        if self.current_sum is None:
            self.current_sum = x_det
            self.current_count = 1
        else:
            self.current_sum = self.current_sum + x_det
            self.current_count += 1

        # when all selected layers for this forward pass are seen
        if self.current_count == self.num_selected:
            self.outputs.append(self.current_sum.cpu())
            self.current_sum = None
            self.current_count = 0

    def get_cat(self, gen_max_length=None, batch_idx=0):
        """
        Returns: [step, dim]
        """
        if len(self.outputs) == 0:
            return None

        x = torch.cat(self.outputs, dim=1)   # [B, total_q, D]
        x = x[batch_idx]                     # [total_q, D]

        if gen_max_length is not None:
            x = x[-gen_max_length:, :]
        return x


def repeat_kv(value_states, num_query_heads):
    """
    value_states: [B, H_kv, K, D]
    -> [B, H_q, K, D]
    """
    B, H_kv, K, D = value_states.shape

    if H_kv == num_query_heads:
        return value_states

    if num_query_heads % H_kv != 0:
        raise ValueError(
            f"num_query_heads ({num_query_heads}) must be divisible by num_kv_heads ({H_kv})"
        )

    n_rep = num_query_heads // H_kv
    value_states = value_states[:, :, None, :, :].expand(B, H_kv, n_rep, K, D)
    value_states = value_states.reshape(B, H_kv * n_rep, K, D)
    return value_states


def _compute_slice_out_chunked(
    attn_probs,
    value_states,
    index_ranges,
    q_chunk=128,
):
    """
    attn_probs:   [B, H, Q, K]
    value_states: [B, H, K, D]
    return:       [B, H, Q, D]
    """

    B, H, Q, K = attn_probs.shape
    D = value_states.shape[-1]

    if q_chunk is None or q_chunk <= 0:
        q_chunk = Q

    valid_ranges = []
    for (s, e) in index_ranges:
        s = max(0, s)
        e = min(K, e)
        if s < e:
            valid_ranges.append((s, e))
    if len(valid_ranges) == 0:
        return None

    chunk_outputs = []

    for qs in range(0, Q, q_chunk):
        qe = min(Q, qs + q_chunk)

        # [B, H, qlen, K]
        probs_chunk_full = attn_probs[:, :, qs:qe, :]

        agg = []

        for (s, e) in valid_ranges:
            # [B, H, qlen, Kr]
            slice_probs = probs_chunk_full[..., s:e]
            # [B, H, Kr, D]
            slice_value_states = value_states[..., s:e, :]

            # [B,H,qlen,Kr] @ [B,H,Kr,D] -> [B,H,qlen,D]
            slice_out_c = torch.matmul(slice_probs, slice_value_states)

            agg.append(slice_out_c)

        chunk_out = torch.stack(agg, dim=0).sum(dim=0)  # [B,H,qlen,D]
        chunk_outputs.append(chunk_out)

    return torch.cat(chunk_outputs, dim=2)  # [B,H,Q,D]


def make_attn_slice_sum_hook(layer_idx, accumulator, index_ranges, q_chunk=128):
    """
    No normalization version.
    Multiple ranges are summed, not concatenated.
    """

    def hook(module, inputs, output):
        attn_probs = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else None
        pkv = output[2] if isinstance(output, (tuple, list)) and len(output) > 2 else None

        if attn_probs is None or pkv is None:
            return

        value_states = pkv[layer_idx][1]
        B, H, Q, K = attn_probs.shape

        value_states = repeat_kv(value_states, H)   # [B,H,K,D]

        slice_out = _compute_slice_out_chunked(
            attn_probs=attn_probs,
            value_states=value_states,
            index_ranges=index_ranges,
            q_chunk=q_chunk,
        )
        if slice_out is None:
            return

        B, H, Q, D = slice_out.shape
        slice_out = slice_out.transpose(1, 2).contiguous().view(B, Q, H * D)
        slice_out = module.o_proj(slice_out)   # [B,Q,hidden_dim]

        accumulator.update(layer_idx, slice_out)

    return hook


def make_attn_sum_hook(layer_idx, accumulator):
    def hook(module, inputs, output):
        attn_out = output[0] if isinstance(output, (tuple, list)) else output
        accumulator.update(layer_idx, attn_out)
    return hook


def make_ffn_sum_hook(layer_idx, accumulator):
    def hook(module, inputs, output):
        ffn_out = output if torch.is_tensor(output) else output[0]
        accumulator.update(layer_idx, ffn_out)
    return hook


def _resolve_llama_layers(model):
    m = model
    if hasattr(m, "module"):
        m = m.module
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    if hasattr(m, "transformer") and hasattr(m.transformer, "h"):
        return m.transformer.h
    raise RuntimeError("Cannot find LLaMA layers for hooks (unsupported model wrapper).")


def attach_llama_hooks_sum(model, prompt_range, cxt_range, layers):
    llama_layers = _resolve_llama_layers(model)
    all_layers = list(range(1, len(llama_layers) + 1))
    
    all_attn_accum = StepSumAccumulator(all_layers)
    all_ffn_accum = StepSumAccumulator(all_layers)

    attn_accum = StepSumAccumulator(layers)
    prompt_accum = StepSumAccumulator(layers)
    cxt_accum = StepSumAccumulator(layers)
    ffn_accum = StepSumAccumulator(layers)
    
    hooks = []

    for layer_1based in all_layers:
        i = layer_1based - 1
        layer = llama_layers[i]
        
        hooks.append(layer.self_attn.register_forward_hook(
            make_attn_sum_hook(i, all_attn_accum)
        ))
        hooks.append(layer.mlp.register_forward_hook(
            make_ffn_sum_hook(i, all_ffn_accum)
        ))
        
        if layer_1based in layers:
            hooks.append(layer.self_attn.register_forward_hook(
                make_attn_sum_hook(i, attn_accum)
            ))
            hooks.append(layer.self_attn.register_forward_hook(
                make_attn_slice_sum_hook(i, prompt_accum, prompt_range)
            ))
            hooks.append(layer.self_attn.register_forward_hook(
                make_attn_slice_sum_hook(i, cxt_accum, cxt_range)
            ))
            hooks.append(layer.mlp.register_forward_hook(
                make_ffn_sum_hook(i, ffn_accum)
            ))

    return attn_accum, prompt_accum, cxt_accum, ffn_accum, all_attn_accum, all_ffn_accum, hooks
