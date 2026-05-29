import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList, logging
logging.set_verbosity_error()
import logging
from datetime import datetime
from argparse import ArgumentParser
import utils
from utils import normalize_answer, build_inputs_for_model, attach_llama_hooks_sum
from statistics import mean


def set_logger(args):
    current_time = datetime.now()
    log_folder = f"../logs/{args.model}/{args.data}"
    if not os.path.exists(log_folder):
        utils.make_dir(log_folder)
    log_filename = os.path.join(log_folder, f"{args.model}-{args.data}-{current_time.strftime('%Y_%m_%d-%H_%M_%S')}.txt")
    utils.make_dir(log_filename)

    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.FileHandler(log_filename), logging.StreamHandler()]
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    return logger


def set_seed(random_seed=0):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def get_stop_token_indices(stop_tokens, tokenizer):
    stop_token_ids = set()
    for token in stop_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            stop_token_ids.add(token_id)
    if tokenizer.eos_token_id is not None:
        stop_token_ids.add(tokenizer.eos_token_id)
    return list(stop_token_ids)


def safe_mean_log_prob(log_probs):
    finite = [lp for lp in log_probs if np.isfinite(lp)]
    return mean(finite) if finite else -100.0


class FP16StableLogitsProcessor(LogitsProcessor):
    def __init__(self, clamp=None):
        super().__init__()
        self.clamp = clamp

    def __call__(self, input_ids, scores):
        s = scores.to(torch.float32)
        finite = torch.isfinite(s)
        if not finite.all():
            s = torch.where(finite, s, torch.full_like(s, -1e9))
        if self.clamp is not None:
            s = torch.clamp(s, min=-self.clamp, max=self.clamp)
        row_all_bad = torch.isclose(s.max(dim=-1).values, torch.tensor(-1e9, device=s.device))
        if row_all_bad.any():
            idx = row_all_bad.nonzero(as_tuple=False).squeeze(-1)
            s[idx, 0] = 0.0
        return s


class PunctuationStopper(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = set(stop_token_ids)

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids[0, -1].item() in self.stop_token_ids


class Model:
    def __init__(self, args):
        self.model, self.tokenizer = self.load_model_and_tokenizer(args)
        self.device = self.model.device
        self.set_up(args.model)
        self.context_ids = None

    def load_model_and_tokenizer(self, args):
        model_path = args.model_path

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map='auto',
            attn_implementation="eager",
        ).eval()

        tokenizer = AutoTokenizer.from_pretrained(model_path)

        config = AutoConfig.from_pretrained(model_path)
        self.vocab_size = config.vocab_size
        self.max_length = min(2048, config.max_position_embeddings)
        self.num_layers = config.num_hidden_layers
        self.num_heads = config.num_attention_heads

        return model, tokenizer

    def set_up(self, model_name):
        model_name_lower = model_name.lower()
        model_config = {
            'llama-2': {'end_token_ids': [13, 29871]},
            'mistral': {'end_token_ids': [28705]},
            'llama-3': {'end_token_ids': [13, 198, 220, 128009]},
        }
        for key, config in model_config.items():
            if key in model_name_lower:
                self.end_token_ids = config['end_token_ids']
                break
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

    def locate_context_position(self, offset_mapping, prompt, context):
        start_char = prompt.find(context)
        if start_char == -1:
            return None, None
        end_char = start_char + len(context)
        token_starts = offset_mapping[:, 0]
        token_ends   = offset_mapping[:, 1]
        valid_tokens = (token_ends > start_char) & (token_starts < end_char)
        token_indices = np.nonzero(valid_tokens)[0]
        return token_indices[0], token_indices[-1]

    def generate(self, args, question, context, gen_max_length=10, numk=3, is_chat=False):
        '''
        v2: single generate pass collects ks vectors + likelihood simultaneously.
        No gen_max_length <= 1 split. KV-cache reuse for alt-gen, reasoning, and
        batch reason scoring. rsp_vector, firsp_vector, softmax marginalization.
        '''
        if args.layer is None:
            args.layer = self.model.model.config.num_hidden_layers
            layers = list(range(1, self.model.model.config.num_hidden_layers + 1))
        else:
            layers = list(range(1, args.layer + 1))

        prompt = (f'Given the following information:{context}\n'
                  f'Answer the following question based on the given information with one or few words: {question}\n'
                  f'Answer:')

        tokenized_inputs, processed_prompt, gen_max_length = build_inputs_for_model(
            args, self.tokenizer, prompt, gen_max_length, self.max_length, self.device, is_chat
        )

        input_ids      = tokenized_inputs['input_ids']
        attention_mask = tokenized_inputs['attention_mask']
        offset_mapping = tokenized_inputs['offset_mapping'][0]
        if torch.is_tensor(offset_mapping):
            offset_mapping = offset_mapping.cpu().numpy()
        else:
            offset_mapping = np.array(offset_mapping)

        context_start, context_end = self.locate_context_position(offset_mapping, processed_prompt, context)
        self.context_ids = input_ids.squeeze(0)[context_start: context_end + 1]

        input_len     = input_ids.shape[-1]
        prompt_range  = [(0, input_len)]
        context_range = [(context_start, context_end + 1)]

        stop_token_list = ['.', '. ', '.\n', '.\r', '."', ".'", '?', '? ', '?\n', '?\r', '?"', "?'",
                           '!', '! ', '!\n', '!\r', '!"', "!'", '\n', '\r',
                           'Answer:', 'Answer: ', 'Answer:\n', 'Answer: \n']
        logits_processor = LogitsProcessorList([FP16StableLogitsProcessor(clamp=None)])

        def _force_attn_out(module, args_, kwargs_):
            return args_, {**kwargs_, 'output_attentions': True}

        with torch.inference_mode():
            ##################################  Phase 1: Generate greedy answer with hooks  ##################################

            selected_layer_indices = [l - 1 for l in layers]
            _force_attn_handles = [
                self.model.model.layers[i].self_attn.register_forward_pre_hook(_force_attn_out, with_kwargs=True)
                for i in selected_layer_indices
            ]

            # Collect per-step embedding and last-layer output.
            _inpt_vecs, _final_vecs = [], []
            def _hook_inpt(module, inp, out):
                _inpt_vecs.append(out[0, -1:, :].detach().cpu())
            def _hook_last(module, inp, out):
                _final_vecs.append(out[0, -1:, :].detach().cpu())
            h_inpt = self.model.model.embed_tokens.register_forward_hook(_hook_inpt)
            h_last = self.model.model.norm.register_forward_hook(_hook_last)

            attn_accum, prmt_accum, cxt_accum, ffn_accum, all_attn_accum, all_ffn_accum, hooks = \
                attach_llama_hooks_sum(self.model, prompt_range=prompt_range, cxt_range=context_range,
                                                  layers=layers)

            outputs_main = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=gen_max_length,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=True,
                output_scores=True,
                logits_processor=logits_processor,
                use_cache=True,
            )

            for h in hooks: h.remove()
            h_inpt.remove()
            h_last.remove()
            for h in _force_attn_handles: h.remove()

            # -- Scores & tokens --
            top_sequence = outputs_main.sequences[0]
            gen_tokens = top_sequence[input_len:]                                            # [gen_max_length]
            scores     = torch.stack(outputs_main.scores, dim=0).squeeze(1).float()          # [gen_max_length, vocab]
            log_Z      = torch.logsumexp(scores, dim=-1)                                     # [gen_max_length]
            gen_log_probs = (scores.gather(1, gen_tokens.unsqueeze(1).to(scores.device))
                             .squeeze(1) - log_Z)                                            # [gen_max_length]

            top_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

            # -- Extract full/prefix KV for reuse --
            _main_past = outputs_main.past_key_values
            if hasattr(_main_past, 'key_cache'):             # DynamicCache (transformers >= 4.38)
                full_past_kv = tuple(
                    (k, v) for k, v in zip(_main_past.key_cache, _main_past.value_cache)
                )
                prefix_past_kv = tuple(
                    (k[..., :input_len, :], v[..., :input_len, :])
                    for k, v in full_past_kv
                )
            else:                                            # legacy tuple-of-tuples
                full_past_kv = tuple(
                    (kv[0], kv[1]) for kv in _main_past
                )
                prefix_past_kv = tuple(
                    (kv[0][..., :input_len, :], kv[1][..., :input_len, :])
                    for kv in full_past_kv
                )
            del outputs_main, _main_past

            # -- Topk from first decode-step distribution (for alternatives) --
            first_log_probs = F.log_softmax(scores[0], dim=-1)                                  # [vocab]
            topk_log_probs, topk_tokens = torch.topk(first_log_probs, k=numk, sorted=False)     # [numk]
            match = (topk_tokens == gen_tokens[0]).nonzero(as_tuple=False)
            top_index = match[0, 0].item() if match.numel() > 0 else 0

            # -- KS vectors: skip index 0 (prefill = last prompt token), keep decode steps
            # Use actual_gen_len (may be < gen_max_length on early EOS) so that
            # get_cat() does not bleed into prompt positions when slicing the accumulator.
            actual_gen_len = gen_tokens.shape[0]
            attn_sum_top     = attn_accum.get_cat(gen_max_length=actual_gen_len)
            prmt_sum_top     = prmt_accum.get_cat(gen_max_length=actual_gen_len)
            cxt_sum_top      = cxt_accum.get_cat(gen_max_length=actual_gen_len)
            ffn_sum_top      = ffn_accum.get_cat(gen_max_length=actual_gen_len)
            all_attn_sum_top = all_attn_accum.get_cat(gen_max_length=actual_gen_len)
            all_ffn_sum_top  = all_ffn_accum.get_cat(gen_max_length=actual_gen_len)
            inpt_vector  = torch.cat(_inpt_vecs,  dim=0)   # [actual_gen_len, dim]
            final_vector = torch.cat(_final_vecs, dim=0)   # [actual_gen_len, dim]

            # -- Likelihood for top answer --
            numk_log_probs  = [0.0] * numk
            numk_texts      = [''] * numk

            numk_log_probs[top_index]  = gen_log_probs.mean().item()
            numk_texts[top_index]      = top_text

            ##################################  Phase 2: Batch alt generate for k-1 alternatives  ##################################

            if numk > 1 and args.gen > 0:
                other_indices    = [i for i in range(numk) if i != top_index]
                other_first_toks = topk_tokens[other_indices]                                # [numk-1]

                if gen_max_length > 1:
                    batch_input_ids_alt = torch.cat([
                        input_ids.expand(len(other_indices), -1),
                        other_first_toks.unsqueeze(1).to(input_ids.device),
                    ], dim=1)                                                                # [numk-1, input_len+1]

                    batch_past_kv = tuple(
                        (kv[0].expand(len(other_indices), -1, -1, -1).contiguous(),
                         kv[1].expand(len(other_indices), -1, -1, -1).contiguous())
                        for kv in prefix_past_kv
                    )

                    batch_gen = self.model.generate(
                        input_ids=batch_input_ids_alt,
                        past_key_values=batch_past_kv,
                        max_new_tokens=gen_max_length - 1,
                        do_sample=False,
                        num_beams=1,
                        return_dict_in_generate=True,
                        output_scores=True,
                        logits_processor=logits_processor,
                        use_cache=True,
                    )

                    _gen_scores_b = torch.stack(batch_gen.scores, dim=0).float()            # [gen_max_length-1, numk-1, vocab]
                    _gen_log_Z_b  = torch.logsumexp(_gen_scores_b, dim=-1)                  # [gen_max_length-1, numk-1]

                    num_other = len(other_indices)
                    other_tokens_batch = batch_gen.sequences[:, input_len:]                 # [numk-1, gen_len]
                    other_rest_batch   = batch_gen.sequences[:, input_len + 1:]             # [numk-1, gen_len-1]

                    lp_first_vec = topk_log_probs[other_indices].to(_gen_scores_b.device)   # [numk-1]

                    if other_rest_batch.numel() > 0:
                        rest_len = other_rest_batch.shape[1]
                        if self.tokenizer.eos_token_id is not None:
                            eos_mask = (other_rest_batch == self.tokenizer.eos_token_id)     # [numk-1, rest_len]
                            has_eos = eos_mask.any(dim=1)
                            first_eos = torch.argmax(eos_mask.to(torch.int64), dim=1)
                            valid_lens = torch.where(
                                has_eos,
                                first_eos,
                                torch.full_like(first_eos, rest_len),
                            )
                        else:
                            valid_lens = torch.full(
                                (num_other,),
                                rest_len,
                                dtype=torch.int64,
                                device=other_rest_batch.device,
                            )

                        rest_tokens_t = other_rest_batch.transpose(0, 1).to(_gen_scores_b.device)
                        rest_logit_t = _gen_scores_b.gather(2, rest_tokens_t.unsqueeze(-1)).squeeze(-1)
                        rest_lp_t = rest_logit_t - _gen_log_Z_b                                  # [rest_len, numk-1]

                        step_idx = torch.arange(rest_len, device=rest_lp_t.device).unsqueeze(0)
                        valid_mask = step_idx < valid_lens.to(rest_lp_t.device).unsqueeze(1)
                        valid_mask_t = valid_mask.transpose(0, 1).to(rest_lp_t.dtype)

                        rest_lp_sum = (rest_lp_t * valid_mask_t).sum(dim=0)
                        denom = valid_lens.to(rest_lp_t.dtype) + 1.0
                        mean_lp_vec = (lp_first_vec + rest_lp_sum) / denom
                    else:
                        valid_lens = torch.zeros(num_other, dtype=torch.int64, device=other_rest_batch.device)
                        mean_lp_vec = lp_first_vec

                    for b_idx, k_idx in enumerate(other_indices):
                        numk_log_probs[k_idx] = mean_lp_vec[b_idx].item()
                        numk_texts[k_idx] = self.tokenizer.decode(other_tokens_batch[b_idx], skip_special_tokens=True)

                    del batch_gen

                else:
                    # gen_max_length == 1: alternatives are single tokens, no generate needed
                    for k_idx in other_indices:
                        lp = topk_log_probs[k_idx].item()
                        tok = topk_tokens[k_idx].unsqueeze(0)
                        text = self.tokenizer.decode(tok, skip_special_tokens=True)
                        numk_log_probs[k_idx]  = lp
                        numk_texts[k_idx]      = text

            ##################################  Phase 3: Bi-direction  ##################################
            
            if args.gen > 0:
                stop_tokens_stopper = self.tokenizer.convert_tokens_to_ids(stop_token_list)
                stopping_criteria   = StoppingCriteriaList([PunctuationStopper(stop_tokens_stopper)])

                pred_ans_text    = numk_texts[top_index]
                reasoning_prompt = (prompt + f' {pred_ans_text}\nRefer to the given information and briefly state the '
                                            f'reason behind your previous answer.\nReason: ')

                reasoning_tokenized_inputs, _, _ = build_inputs_for_model(
                    args, self.tokenizer, reasoning_prompt, gen_max_length, self.max_length, self.device, is_chat
                )
                reasoning_input_ids = reasoning_tokenized_inputs['input_ids']

                top_total_len = input_len + gen_tokens.shape[0]
                _reason_reuse_full = (
                    reasoning_input_ids.shape[-1] > top_total_len and
                    torch.equal(reasoning_input_ids[0, :top_total_len], top_sequence[:top_total_len])
                )
                _reason_reuse_prefix = (
                    reasoning_input_ids.shape[-1] > input_len and
                    torch.equal(reasoning_input_ids[0, :input_len], input_ids[0])
                )
                reason_past_kv = full_past_kv if _reason_reuse_full else (prefix_past_kv if _reason_reuse_prefix else None)

                reasoning_outputs = self.model.generate(
                    input_ids=reasoning_input_ids,
                    past_key_values=reason_past_kv,
                    max_new_tokens=args.gen,
                    do_sample=False,
                    num_beams=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                    stopping_criteria=stopping_criteria,
                    logits_processor=logits_processor,
                    use_cache=True,
                )

                reasoning_token_ids = reasoning_outputs.sequences[:, reasoning_input_ids.shape[-1]:]
                reasoning_text = self.tokenizer.decode(reasoning_token_ids[0], skip_special_tokens=True)

                _r_scores = torch.stack(reasoning_outputs.scores, dim=0).squeeze(1).float()    # [reason_len, vocab]
                _r_log_Z  = torch.logsumexp(_r_scores, dim=-1)
                _r_target = _r_scores.gather(
                    1, reasoning_token_ids[0].unsqueeze(1).to(_r_scores.device)
                ).squeeze(1)
                log_prob_reason_top = safe_mean_log_prob((_r_target - _r_log_Z).tolist())

                # Batch reason scoring with prefix KV reuse via DynamicCache
                from transformers import DynamicCache

                reason_only_ids = reasoning_token_ids.cpu()     # [1, reason_len]
                reason_len_r    = reason_only_ids.shape[1]
                _reason_tok     = reason_only_ids[0]            # (reason_len,)

                other_suffix_list      = []
                other_suffix_lens_list = []
                other_k_indices        = []

                for k_idx, text_k in enumerate(numk_texts):
                    if k_idx == top_index:
                        continue
                    reasoning_prompt_k = (prompt + f' {text_k}\nRefer to the given information and briefly state the '
                                                f'reason behind your previous answer.\nReason: ')
                    reasoning_tokenized_k, _, _ = build_inputs_for_model(
                        args, self.tokenizer, reasoning_prompt_k, gen_max_length, self.max_length, self.device, is_chat
                    )
                    full_ids_k   = reasoning_tokenized_k['input_ids'].cpu()
                    suffix_ids_k = full_ids_k[:, input_len:]
                    total_suffix_k = torch.cat([suffix_ids_k, reason_only_ids], dim=1)
                    other_suffix_list.append(total_suffix_k)
                    other_suffix_lens_list.append(suffix_ids_k.shape[1])
                    other_k_indices.append(k_idx)

                numk_reasoning_log_probs = [log_prob_reason_top if k == top_index else 0.0 for k in range(numk)]

                if other_suffix_list:
                    pad_token_id = (self.tokenizer.pad_token_id
                                    if self.tokenizer.pad_token_id is not None
                                    else self.tokenizer.eos_token_id)
                    num_other   = len(other_suffix_list)
                    max_suf_len = max(s.shape[1] for s in other_suffix_list)

                    batch_suffix = torch.full((num_other, max_suf_len), pad_token_id, dtype=torch.long)
                    batch_attn   = torch.zeros(num_other, input_len + max_suf_len, dtype=torch.long)
                    for b, suf in enumerate(other_suffix_list):
                        suf_len = suf.shape[1]
                        batch_suffix[b, :suf_len] = suf[0]
                        batch_attn[b, :input_len]                    = 1
                        batch_attn[b, input_len:input_len + suf_len] = 1

                    batch_prefix_cache = DynamicCache()
                    for layer_idx, (k_, v_) in enumerate(prefix_past_kv):
                        batch_prefix_cache.update(
                            k_.expand(num_other, -1, -1, -1).contiguous(),
                            v_.expand(num_other, -1, -1, -1).contiguous(),
                            layer_idx,
                        )

                    batch_r_outputs = self.model(
                        input_ids=batch_suffix.to(self.device),
                        attention_mask=batch_attn.to(self.device),
                        past_key_values=batch_prefix_cache,
                        return_dict=True,
                        use_cache=False,
                    )

                    _r_logits_b = batch_r_outputs.logits.float()
                    _r_log_Z_b  = torch.logsumexp(_r_logits_b, dim=-1)
                    _reason_tok_dev = _reason_tok.to(_r_logits_b.device)

                    suffix_pos_t = torch.tensor(other_suffix_lens_list, dtype=torch.long, device=_r_logits_b.device) - 1
                    reason_offsets = torch.arange(reason_len_r, dtype=torch.long, device=_r_logits_b.device).unsqueeze(0)
                    pos_mat = suffix_pos_t.unsqueeze(1) + reason_offsets                                    # [num_other, reason_len]

                    b_idx_mat = torch.arange(num_other, device=_r_logits_b.device).unsqueeze(1).expand(-1, reason_len_r)
                    reason_logits = _r_logits_b[b_idx_mat, pos_mat, :]                                      # [num_other, reason_len, vocab]
                    reason_log_z = _r_log_Z_b[b_idx_mat, pos_mat]                                           # [num_other, reason_len]

                    reason_tok_mat = _reason_tok_dev.unsqueeze(0).expand(num_other, -1)                     # [num_other, reason_len]
                    reason_target = reason_logits.gather(2, reason_tok_mat.unsqueeze(-1)).squeeze(-1)       # [num_other, reason_len]
                    reason_lp = reason_target - reason_log_z

                    finite = torch.isfinite(reason_lp)
                    lp_sum = torch.where(finite, reason_lp, torch.zeros_like(reason_lp)).sum(dim=1)
                    lp_cnt = finite.sum(dim=1)
                    lp_mean = torch.where(
                        lp_cnt > 0,
                        lp_sum / lp_cnt.clamp_min(1),
                        torch.full_like(lp_sum, -100.0),
                    )

                    for idx_in_batch, k_idx in enumerate(other_k_indices):
                        numk_reasoning_log_probs[k_idx] = lp_mean[idx_in_batch].item()

                    del batch_r_outputs, batch_prefix_cache
                del reasoning_outputs, full_past_kv, prefix_past_kv

                ##################################  Phase 4: Marginalization  ##################################

                numk_log_probs_t           = torch.tensor(numk_log_probs, dtype=torch.float32)
                numk_reasoning_log_probs_t = torch.tensor(numk_reasoning_log_probs, dtype=torch.float32)
                numk_joint_log_probs       = numk_log_probs_t + numk_reasoning_log_probs_t
                numk_joint_log_probs       = torch.nan_to_num(numk_joint_log_probs, nan=-100.0, posinf=100.0, neginf=-100.0)
                bi_dir_prob                = torch.softmax(numk_joint_log_probs, dim=0)[top_index]

        ###########################################################################################

        lkhd       = np.exp(numk_log_probs[top_index])
        if args.gen > 0:
            bidir_lkhd = bi_dir_prob.item()
        else:
            bidir_lkhd = 1.0
            reasoning_text = ''

        ##################################  Phase 5: Hidden-state Vector Metrics  ##################################

        full_prmt_vector = prmt_sum_top                         # prompt = query + context
        full_cxt_vector  = cxt_sum_top
        full_qry_vector  = full_prmt_vector - full_cxt_vector
        full_rsp_vector  = attn_sum_top - full_prmt_vector      # all other tokens attending to the response (gen tokens)
        full_ffn_vector  = ffn_sum_top

        full_end_vector   = inpt_vector + all_attn_sum_top + all_ffn_sum_top
        full_final_vector = final_vector

        eps = self.model.model.norm.variance_epsilon
        gamma = self.model.model.norm.weight.detach().cpu()
        rms = torch.rsqrt(full_end_vector.pow(2).mean(dim=-1, keepdim=True) + eps)
        common_scale = rms * gamma  # [step, dim]

        # Batch vectorization: build all vectors together, move once, cosine once.
        fi_vectors_cpu = torch.stack([
            full_cxt_vector,
            full_prmt_vector,
            full_qry_vector,
            full_rsp_vector,
            full_ffn_vector,
        ], dim=0) * common_scale.unsqueeze(0)  # [5, step, dim]

        compute_device = self.device if torch.cuda.is_available() else torch.device("cpu")
        fi_vectors_dev = fi_vectors_cpu.to(compute_device, non_blocking=True)
        final_vec_dev = full_final_vector.to(compute_device, non_blocking=True)

        conflict_all = F.cosine_similarity(
            fi_vectors_dev,
            final_vec_dev.unsqueeze(0).expand_as(fi_vectors_dev),
            dim=-1,
        )  # [5, step]
        conflict_all = torch.nan_to_num(conflict_all, nan=0.0).cpu()

        conflict_context  = conflict_all[0].tolist()
        conflict_prompt = conflict_all[1].tolist()
        conflict_query  = conflict_all[2].tolist()
        conflict_response  = conflict_all[3].tolist()
        conflict_ffn  = conflict_all[4].tolist()
        return (numk_texts[top_index], reasoning_text,
                lkhd, bidir_lkhd,
                conflict_context, conflict_prompt, conflict_query, conflict_response, conflict_ffn)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--model',   type=str, default='meta-llama/Llama-2-7b-hf')
    parser.add_argument('--data',    type=str, default='HotpotQA')
    parser.add_argument('--mode',    type=str, default='test')
    parser.add_argument('--gen',     type=int, default=100, help='max reasoning generation length')
    parser.add_argument('--seed',    type=int, default=0)
    parser.add_argument('--ratio',   type=float, default=0.02)
    parser.add_argument('--numk',    type=int, default=3)
    parser.add_argument('--layer',   type=int, default=None)
    parser.add_argument('--is_chat', type=str, default=None)
    args = parser.parse_args()
    args.model_path = args.model
    args.model = os.path.basename(args.model).lower()

    set_seed(args.seed)
    logger = set_logger(args)

    model = Model(args)

    data_path = (f'../datasets/validation/{args.data}.parquet' if args.mode == 'test'
                 else f'../datasets/train/{args.data}.parquet')
    datas = utils.load_parquet_data(data_path)

    sample_size = int(len(datas) * args.ratio)
    datas = random.sample(datas, sample_size)

    if args.is_chat is None:
        is_chat = hasattr(model.tokenizer, "chat_template") and model.tokenizer.chat_template is not None
    elif args.is_chat == 'True':
        is_chat = True
    else:
        is_chat = False

    chat_suffix = '-chat' if is_chat else ''
    base_save_path = (f'../results/{args.model}/{args.data}/{args.mode}/'
                      f'ARGUS-gen{args.gen}-seed{args.seed}-ratio{args.ratio}'
                      f'-numk{args.numk}-layer{args.layer}{chat_suffix}')
    save_path = base_save_path + '.json'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    open(save_path, "w").close()

    for i, data in enumerate(tqdm(datas)):
        question = data['question']
        context  = data['context']
        gold_ans = data['answers'].tolist()

        tgt_len = max(len(model.tokenizer.encode(ans, add_special_tokens=False)) for ans in gold_ans)

        (response_text, reasoning_text,
         lkhd, bidir_lkhd,
         conflict_context, conflict_prompt, conflict_query,
         conflict_response, conflict_ffn) = model.generate(
            args=args,
            question=question,
            context=context,
            gen_max_length=tgt_len,
            numk=args.numk,
            is_chat=is_chat
        )

        res = dict()
        res['context']  = context
        res['question'] = question
        res['gold_ans'] = gold_ans
        res['pred_ans'] = (response_text, normalize_answer(response_text))
        res['reason'] = reasoning_text
 
        res['likelihood']       = lkhd
        res['bidir_lkhd']       = bidir_lkhd

        res['conflict_context']  = conflict_context
        res['conflict_prompt'] = conflict_prompt
        res['conflict_query']  = conflict_query
        res['conflict_response']  = conflict_response
        res['conflict_ffn']  = conflict_ffn

        utils.append_json(save_path, res)
        
    print("Finished")
