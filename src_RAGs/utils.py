from collections import Counter
import re
import string
import pandas as pd
import numpy as np
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
import statistics
import torch
import torch.nn.functional as F
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve, auc, average_precision_score
from itertools import product
from scipy.stats import pearsonr, spearmanr
import heapq

############################## save and load data ##############################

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
        
def append_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
        f.write("\n")


############################## aggregation function ########################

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
        elif operation == 'max':
            out.append(max([w * v for w, v in zip(weights, values)]))
        elif operation == 'min':
            out.append(min([w * v for w, v in zip(weights, values)]))
        elif operation == 'mean':
            out.append(sum(w * v for w, v in zip(weights, values)) / len(values))
            
        else:
            raise ValueError("Unsupported operation.")

    return out


############################## plot function ###############################
    
def plot_histograms(score_dict, metrics): ### Plot functions
    """
    metrics: List of tuples -> (metric_name, correct_scores, incorrect_scores)
    """
    row = (len(metrics)+3)//4 
    fig, axes = plt.subplots(row, 4, figsize=(12, 3*row))

    for ax, (metric, _) in zip(axes.flatten(), metrics):
        title = metric
        truth = score_dict[metric]['test_truth']
        hallucination = score_dict[metric]['test_hallu']

        ax.hist(truth, bins=50, alpha=0.7, color='blue', label='Truth')
        ax.hist(hallucination, bins=50, alpha=0.7, color='red', label='Hallucination')
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()

    
def plot_boxplots(score_dict, metrics):
    """
    metrics: List of tuples -> (metric_name, correct_scores, incorrect_scores)
    """
    row = (len(metrics)+3)//4
    fig, axes = plt.subplots(row, 4, figsize=(12, 3*row))

    for ax, (metric, _) in zip(axes.flatten(), metrics):
        title = metric
        truth = score_dict[metric]['test_truth']
        hallucination = score_dict[metric]['test_hallu']
        
        ax.boxplot([truth, hallucination], tick_labels=['Truth', 'Hallucination'])
        ax.set_title(title)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()

    
def evaluate_and_plot_roc(score_dict, metrics, threshold_method='f1'):
    def _make_scores_labels(truth, hallu, hallu_positive=True):
        # labels: truth=0, hallucination=1
        y = np.array([0]*len(truth) + [1]*len(hallu))
        s = np.array(list(truth) + list(hallu), dtype=float)
        if not hallu_positive:
            s = -s
        return s, y

    def _acc_f1_at_threshold(scores, labels, thr):
        y_pred = (scores >= thr).astype(int)
        TP = np.sum((y_pred==1)&(labels==1))
        TN = np.sum((y_pred==0)&(labels==0))
        FP = np.sum((y_pred==1)&(labels==0))
        FN = np.sum((y_pred==0)&(labels==1))
        P, N = TP+FN, TN+FP
        acc = (TP+TN)/(P+N) if (P+N)>0 else 0.0
        prec = TP/(TP+FP) if (TP+FP)>0 else 0.0
        rec  = TP/P if P>0 else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
        return acc, f1, prec, rec

    row = (len(metrics)+3)//4 
    fig, axes = plt.subplots(row, 4, figsize=(12, 3*row))

    for ax, (item, _) in zip(axes.flatten(), metrics):
        title = item
        te_truth = score_dict[item]['test_truth']
        te_hallu = score_dict[item]['test_hallu']
        tr_truth = score_dict[item]['train_truth']
        tr_hallu = score_dict[item]['train_hallu']
        hallu_positive = score_dict[item]['hallu_positive']

        s_tr, y_tr = _make_scores_labels(tr_truth, tr_hallu, hallu_positive)

        fpr_tr, tpr_tr, thr_tr = roc_curve(y_tr, s_tr)
    
        if threshold_method == 'youden':
            finite_mask = np.isfinite(thr_tr)
            fpr_tr, tpr_tr, thr_tr = fpr_tr[finite_mask], tpr_tr[finite_mask], thr_tr[finite_mask]

            # --- Train (Youden's J) ---
            J = tpr_tr - fpr_tr
            best_idx = int(np.argmax(J))
            best_thr = float(thr_tr[best_idx])
        else:
            # --- Train ---
            best_key = None  # (ACC, F1, -FPR_at_thr, thr)
            best_thr = None
            for thr in thr_tr:
                acc, f1, prec, rec = _acc_f1_at_threshold(s_tr, y_tr, thr)
                y_pred = (s_tr >= thr).astype(int)
                FP = np.sum((y_pred==1)&(y_tr==0))
                TN = np.sum((y_pred==0)&(y_tr==0))
                FPR = FP/(TN+FP) if (TN+FP)>0 else 0.0

                if threshold_method == 'acc':
                    key = (acc, f1, rec, float(thr))
                elif threshold_method == 'f1':
                    key = (f1, acc, rec, float(thr))
                elif threshold_method == 'rec':
                    key = (rec, f1, acc, float(thr))
                elif threshold_method == 'fpr':
                    key = (-FPR, f1, acc, float(thr))
                if (best_key is None) or (key > best_key):
                    best_key = key
                    best_thr = float(thr)

        # --- Test ---
        s_te, y_te = _make_scores_labels(te_truth, te_hallu, hallu_positive)

        # Test ROC & AUC
        auc = roc_auc_score(y_te, s_te)
        fpr, tpr, thresholds = roc_curve(y_te, s_te)

        # Apply best threshold from Train to Test
        acc, f1, prec, rec = _acc_f1_at_threshold(s_te, y_te, best_thr)
        
        # Pearson correlation
        pcc, _ = pearsonr(y_te, s_te)
        spearman, _ = spearmanr(y_te, s_te)

        # --- Plot (Test ROC) ---
        ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
        ax.plot([0,1], [0,1], '--', c='gray')
        ax.set_title(f"{title}\nAcc: {acc:.4f}, Pcc: {pcc:.4f}, Spearman: {spearman:.4f}\nRec: {rec:.4f}, F1: {f1:.4f}, Thr: {best_thr:.4f}", size=8)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.show()


def evaluate_and_make_df(score_dict, metrics, threshold_method='f1'):
    def _make_scores_labels(truth, hallu, hallu_positive=True):
        # labels: truth=0, hallucination=1
        y = np.array([0]*len(truth) + [1]*len(hallu))
        s = np.array(list(truth) + list(hallu), dtype=float)
        if not hallu_positive:
            s = -s
        return s, y

    def _acc_f1_at_threshold(scores, labels, thr):
        y_pred = (scores >= thr).astype(int)
        TP = np.sum((y_pred==1)&(labels==1))
        TN = np.sum((y_pred==0)&(labels==0))
        FP = np.sum((y_pred==1)&(labels==0))
        FN = np.sum((y_pred==0)&(labels==1))
        P, N = TP+FN, TN+FP
        acc = (TP+TN)/(P+N) if (P+N)>0 else 0.0
        prec = TP/(TP+FP) if (TP+FP)>0 else 0.0
        rec  = TP/P if P>0 else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
        return acc, f1, prec, rec

    rows = []

    for (item, _) in metrics:
        name = item
        te_truth = score_dict[item]['test_truth']
        te_hallu = score_dict[item]['test_hallu']
        tr_truth = score_dict[item]['train_truth']
        tr_hallu = score_dict[item]['train_hallu']
        hallu_positive = score_dict[item]['hallu_positive']

        s_tr, y_tr = _make_scores_labels(tr_truth, tr_hallu, hallu_positive)

        fpr_tr, tpr_tr, thr_tr = roc_curve(y_tr, s_tr)
    
        if threshold_method == 'youden':
            finite_mask = np.isfinite(thr_tr)
            fpr_tr, tpr_tr, thr_tr = fpr_tr[finite_mask], tpr_tr[finite_mask], thr_tr[finite_mask]

            # --- Train (Youden's J) ---
            J = tpr_tr - fpr_tr
            best_idx = int(np.argmax(J))
            best_thr = float(thr_tr[best_idx])
        else:
            # --- Train ---
            best_key = None  # (ACC, F1, -FPR_at_thr, thr)
            best_thr = None
            for thr in thr_tr:
                acc, f1, prec, rec = _acc_f1_at_threshold(s_tr, y_tr, thr)
                y_pred = (s_tr >= thr).astype(int)
                FP = np.sum((y_pred==1)&(y_tr==0))
                TN = np.sum((y_pred==0)&(y_tr==0))
                FPR = FP/(TN+FP) if (TN+FP)>0 else 0.0

                if threshold_method == 'acc':
                    key = (acc, f1, rec, float(thr))
                elif threshold_method == 'f1':
                    key = (f1, acc, rec, float(thr))
                elif threshold_method == 'avg':
                    key = ((acc+rec)/2, f1, acc, float(thr))
                elif threshold_method == 'rec':
                    key = (rec, f1, acc, float(thr))
                elif threshold_method == 'fpr':
                    key = (-FPR, f1, acc, float(thr))
                if (best_key is None) or (key > best_key):
                    best_key = key
                    best_thr = float(thr)

        # --- Test ---
        s_te, y_te = _make_scores_labels(te_truth, te_hallu, hallu_positive)
    
        rows.append({
            "Name": name,
            "AUC": roc_auc_score(y_te, s_te),
            "PCC": pearsonr(y_te, s_te)[0],
            "PRC": average_precision_score(y_te, s_te),
            "Rec": _acc_f1_at_threshold(s_te, y_te, best_thr)[3],
            "F1":  _acc_f1_at_threshold(s_te, y_te, best_thr)[1],
            "Spearman": spearmanr(y_te, s_te)[0],
        })

    df = pd.DataFrame(rows).set_index("Name").round(4)
    return df


############################## hook functions ##############################
class StepSumAccumulator:
    """
    Sum outputs across selected layers at each forward call.
    Stores only one tensor per forward step, not one tensor per layer.
    """

    def __init__(self, selected_layers_1based, accum_device='cuda:0'):
        # user passes e.g. [1, 2, 5, 8]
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
            x = x[-gen_max_length-1:-1, :]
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
