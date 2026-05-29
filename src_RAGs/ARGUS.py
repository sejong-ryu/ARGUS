import os
import torch
import random
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
import json
from torch.nn import functional as F
from tqdm import tqdm
import argparse
import utils
from utils import attach_llama_hooks_sum


def set_seed(random_seed=2025):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)
    

class FP16StableLogitsProcessor(LogitsProcessor):
    def __init__(self, clamp: float = 50.0):
        super().__init__()
        self.clamp = clamp  

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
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
        return s  # fp32 
    

parser = argparse.ArgumentParser(description='Script for processing data and models.')
parser.add_argument('--model_name', type=str, default='llama2-7b', help='llama2-7b or llama2-13b or llama3-8b or mistral-7b')
parser.add_argument(
    '--dataset', 
    type=str, 
    default="ragtruth", 
    help='ragtruth, dolly'
)
parser.add_argument('--mode',type=str, default='test', help='train or test')
parser.add_argument('--gen', type=int, default=100, help='length of token generation')
parser.add_argument('--seed', type=int, default=0, help='random seed for sampling subset of data')
parser.add_argument('--ratio', type=float, default=0.1, help='ratio of reponses(datas)')
parser.add_argument('--numk', type=int, default=3, help='num k alternative chunks')
parser.add_argument('--layer', type=int, default=None, help='which layers to extract until')
args = parser.parse_args()
set_seed(args.seed)

if args.dataset == "ragtruth":
    if args.model_name == "llama3-8b":
        response_path = "../datasets/RAGTruth/response_with_llama3_8b.jsonl"
    else:
        response_path = "../datasets/RAGTruth/response.jsonl"
elif args.dataset == "dolly":
    response_path = "../datasets/RAGTruth/response_dolly.jsonl"

response = []
with open(response_path, 'r') as f:
    for line in f:
        data = json.loads(line)
        response.append(data)
        
### Sample a subset of data
sample_size = int(len(response) * args.ratio)
response = random.sample(response, sample_size) 
        
if args.dataset == "ragtruth":
    source_info_path = "../datasets/RAGTruth/source_info.jsonl"
elif args.dataset == "dolly":
    source_info_path = "../datasets/RAGTruth/source_info_dolly.jsonl"
source_info_dict = {}

if args.dataset == "ragtruth" or args.dataset == "dolly":
    with open(source_info_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            source_info_dict[data['source_id']] = data

if args.model_name == "llama2-7b":
    model_name = "meta-llama/Llama-2-7b-chat-hf"
elif args.model_name == "llama2-13b":
    model_name = "meta-llama/Llama-2-13b-chat-hf"
elif args.model_name == "llama3-8b":
    model_name = "meta-llama/Meta-Llama-3-8b-instruct"
elif args.model_name == "mistral-7b":
    model_name = "mistralai/Mistral-7B-Instruct-v0.2"
    
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    attn_implementation="eager",
    device_map="auto",
    torch_dtype=torch.float16,
).eval()
tokenizer = AutoTokenizer.from_pretrained(model_name)
device = "cuda"

### Layer to extract
if args.layer is None:
    args.layer = model.model.config.num_hidden_layers
    layers = list(range(1, model.model.config.num_hidden_layers+1))
else:
    layers = list(range(1, args.layer+1))

def get_reason_prompt(dataset, prompt):
    if dataset == "ragtruth":
        if "summarize" in prompt[:100].lower():
            context_object = "news"
        elif "objective" in prompt[:100].lower():
            context_object = "structured data"
        elif "briefly" in prompt[:100].lower():
            context_object = "passages"
        else:
            context_object = "information"
    elif dataset == "dolly":
        context_object = "content"

    return context_object


def add_special_template(prompt):
    if args.dataset == "ragtruth" or args.dataset == "dolly":
        messages = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return text


def add_special_template_multiturn(prompt, response, prompt2):
    if args.dataset == "ragtruth" or args.dataset == "dolly":
        messages = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": prompt2}
                ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return text


def is_hallucination_token(token_id, hallucination_spans):
    for span in hallucination_spans:
        if token_id >= span[0] and token_id <= span[1]:
            return True
    return False


def calculate_hallucination_spans(response, text, response_rag, tokenizer, prefix_len):
    hallucination_span = []
    #if "dolly" in source_info_path:
    if args.dataset == "dolly" or args.model_name == "llama3-8b":
        return response
    for item in response:
        start_id = item['start']
        end_id = item['end']
        start_text = text+response_rag[:start_id]
        end_text = text+response_rag[:end_id]
        start_text_id = tokenizer(start_text, return_tensors="pt").input_ids
        end_text_id = tokenizer(end_text, return_tensors="pt").input_ids
        start_id = start_text_id.shape[-1]
        end_id = end_text_id.shape[-1]
        hallucination_span.append([start_id, end_id])
    return hallucination_span


def get_prompt_prefix_or_none(prompt, sep, n=1):
    #sep = ":\n"
    if sep not in prompt:
        return None
    
    if n == 1:
        return prompt.split(sep, 1)[0]
    else: 
        return sep.join(prompt.split(sep, n)[:n])


def cut_through_inst(prompt_text: str, model_name):
    if model_name == "llama2-7b" or model_name == "llama2-13b" or model_name == "mistral-7b":
        marker = "[/INST]"
    elif model_name == "llama3-8b":
        marker = "<|begin_of_text|>"
    i = prompt_text.rfind(marker)
    if i == -1:
        return None
    return prompt_text[:i-1]    # -1 for the front ' ' that added before [/INST]


def safe_mean_log_prob(values, fallback=-100.0):
    if len(values) == 0:
        return fallback
    t = torch.tensor(values, dtype=torch.float32)
    t = t[torch.isfinite(t)]
    if t.numel() == 0:
        return fallback
    return t.mean().item()


def generate_with_first_token(model, tokenizer, prefix_ids, max_new_tokens, first_token_id, device, logits_processor, first_token_log_prob):
    """
    designate the first token and generate the rest greedily (using model.generate)
    Returns: (generated_ids, log_prob_first_token, log_probs_rest)
    """
    # Prepend first token to prefix
    current_ids = torch.cat([prefix_ids, first_token_id.unsqueeze(0).unsqueeze(0)], dim=1)
    
    with torch.inference_mode():
        other_outputs = model.generate(
            input_ids=current_ids.to(device),
            max_new_tokens=max_new_tokens - 1,  # -1 because we already have first token
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=True,
            output_scores=True,
            logits_processor=logits_processor,
            use_cache=True,
        )
    
    # Extract log probabilities from scores (rest of tokens after first token)
    log_probs_rest = []
    for score_dist in other_outputs.scores:
        log_probs = F.log_softmax(score_dist.float(), dim=-1)
        log_probs_rest.append(log_probs.detach().cpu())
        
    other_outputs_sequences = other_outputs.sequences
    
    del other_outputs
    torch.cuda.empty_cache()
    
    return other_outputs_sequences, first_token_log_prob, log_probs_rest


def get_first_token_candidates(model, tokenizer, prefix_ids, device, logits_processor, num_candidates):
    """
    get the top-k candidates for the first token and their log probabilities
    """
    with torch.inference_mode():
        outputs = model(
            input_ids=prefix_ids.to(device),
            return_dict=True,
            use_cache=False,
        )
        logits = outputs.logits[:, -1:, :].cpu()
        logits = logits_processor(prefix_ids, logits[0])
        
        # Get top-k first tokens with probabilities
        log_probs = F.log_softmax(logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(log_probs, num_candidates, dim=-1)\
            
    del outputs
    torch.cuda.empty_cache()
        
    return top_k_indices[0], top_k_probs[0]


if args.model_name == "llama2-7b":
    data_type = "llama-2-7b-chat"
elif args.model_name == "llama2-13b":
    data_type = "llama-2-13b-chat"
elif args.model_name == "llama3-8b":
    data_type =  "llama-3-8b-instruct" 
elif args.model_name == "mistral-7b":
    data_type = "mistral-7B-instruct"
else:
    print("model name error")
    exit(-1) 
    
if args.model_name == "llama2-7b":
    if args.dataset == "ragtruth":
        base_save_path = f"../results/llama-2-7b-chat-hf/RAGTruth/{args.mode}/response_ARGUS_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
    elif args.dataset == "dolly":
        base_save_path = f"../results/llama-2-7b-chat-hf/Dolly/{args.mode}/response_v1_dolly_ARGUS_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
elif args.model_name == "llama2-13b":
    if args.dataset == "ragtruth":
        base_save_path = f"../results/llama-2-13b-chat-hf/RAGTruth/{args.mode}/response_v1_ARGUS_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
    elif args.dataset == "dolly":
        base_save_path = f"../results/llama-2-13b-chat-hf/Dolly/{args.mode}/response_v1_dolly_ARGUS_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
elif args.model_name == "llama3-8b":
    if args.dataset == "ragtruth":
        base_save_path = f"../results/llama-3-8b-instruct/RAGTruth/{args.mode}/response_v1_ARGUS_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
    elif args.dataset == "dolly":
        base_save_path = f"../results/llama-3-8b-instruct/Dolly/{args.mode}/response_v1_dolly_ARGUS_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
elif args.model_name == "mistral-7b":
    if args.dataset == "ragtruth":
        base_save_path = f"../results/mistral-7b-instruct/RAGTruth/{args.mode}/response_v1_ARGUS_v0.2_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
    elif args.dataset == "dolly":
        base_save_path = f"../results/mistral-7b-instruct/Dolly/{args.mode}/response_v1_dolly_ARGUS_gen{args.gen}_seed{args.seed}_ratio{args.ratio}_numk{args.numk}_layer{args.layer}"
else:
    print("model name error")
    exit(-1)
    
save_path = base_save_path + '.json'
os.makedirs(os.path.dirname(save_path), exist_ok=True)
open(save_path, "w").close()

for i in tqdm(range(len(response))):
    if response[i]['model'] == data_type and response[i]["split"] == args.mode:
        response_rag = response[i]['response']
        source_id = response[i]['source_id']
        prompt =  source_info_dict[source_id]['prompt']
        text = add_special_template(prompt[:12000])
        input_text = text + response_rag
        
        task_type = source_info_dict[source_id]['task_type']

        ##################################################################################################################################
        ### Split context and query
        if task_type == "Summary":
            query_text = get_prompt_prefix_or_none(input_text, ":\n")
            context_text = get_prompt_prefix_or_none(input_text, "\n\noutput:")
            if context_text is None:
                context_text = get_prompt_prefix_or_none(input_text, "\noutput:")
                if context_text is None:
                    context_text = cut_through_inst(input_text, args.model_name)
        elif task_type == "QA" and args.dataset == "ragtruth":
            query_text = get_prompt_prefix_or_none(input_text, ":\n", 2)
            context_text = get_prompt_prefix_or_none(input_text, "\n\nIn case")
            if context_text is None:
                context_text = cut_through_inst(input_text, args.model_name)
        elif task_type == "QA" and args.dataset == "dolly":
            query_text = get_prompt_prefix_or_none(input_text, ":", n=2)
            context_text = get_prompt_prefix_or_none(input_text, "\nIn case")
            if context_text is None:
                context_text = cut_through_inst(input_text, args.model_name)
        elif task_type == "Data2txt":
            query_text = get_prompt_prefix_or_none(input_text, " Structured data:\n") + " Structured data:\n"
            context_text = get_prompt_prefix_or_none(input_text, "\nOverview:")
            if context_text is None:
                context_text = cut_through_inst(input_text, args.model_name)
        
        if task_type == "Summary":
            ids_for_context_start = tokenizer([query_text+":\n"], return_tensors='pt').input_ids
        elif args.dataset == "ragtruth" and task_type == "QA":
            ids_for_context_start = tokenizer([query_text+":\n"], return_tensors='pt').input_ids
        elif args.dataset == "dolly" and task_type == "QA":
            ids_for_context_start = tokenizer([query_text+":"], return_tensors='pt').input_ids
        elif task_type == "Data2txt":
            ids_for_context_start = tokenizer([query_text], return_tensors='pt').input_ids
        ids_for_context_end = tokenizer([context_text], return_tensors='pt').input_ids
        
        ids_for_response_start = tokenizer([text], return_tensors='pt').input_ids
        ids_for_response_end = tokenizer([input_text], return_tensors='pt').input_ids

        input_ids = tokenizer([input_text], return_tensors="pt").input_ids  # prompt + response_rag
        prefix_ids = tokenizer([text], return_tensors="pt").input_ids       # prompt
        continue_ids = input_ids[0, prefix_ids.shape[-1]:]                  # only response_rag
        if "labels" in response[i].keys():
            if (len(response[i]["labels"]) == 0 and args.dataset == "dolly") or args.model_name == "llama3-8b":
                response[i]["labels"] = response[i]["label"]
            hallucination_spans = calculate_hallucination_spans(response[i]['labels'], text, response_rag, tokenizer, prefix_ids.shape[-1])
        else:
            hallucination_spans = []
        
        prefix_len = prefix_ids.shape[-1]           # length of prompt
        T = input_ids.shape[-1]                     # length of (prompt + response_rag)
        gen_token_indices = range(prefix_len, T)
        gen_max_length = len(gen_token_indices)
        
        ### range of prompt(query + context) and context
        prompt_range = []
        context_range = []
        
        prompt_start = 0
        prompt_end = prefix_len - 1
        prompt_range.append((prompt_start, prompt_end+1))
        
        context_start = ids_for_context_start.shape[-1]            
        context_end = ids_for_context_end.shape[-1] - 1
        context_range.append((context_start, context_end+1))
        
        ##################################################################################################################################
        
        numk = args.numk
        
        ### likelihood series method
        likelihood = []
        likelihood_token = []
        end_probs = []
        bi_directional_likelihood = []
        
        if args.dataset == 'ragtruth' and args.model_name != "llama3-8b":
            hallucination_label = []
            
        ### hidden state series method
        conflict_context, conflict_prompt, conflict_query, conflict_response, conflict_ffn = [], [], [], [], []
        
        ##################################################################################################################################

        start_t = prefix_len - 1
        end_t = T - 1

        # Hooks to capture input embedding and last decoder layer output without output_hidden_states=True
        _inpt_vec, _final_vec = [None], [None]
        def _hook_inpt(module, inp, out):
            _inpt_vec[0] = out[0, start_t:end_t, :].detach().cpu()
        def _hook_last(module, inp, out):
            _final_vec[0] = out[0, start_t:end_t, :].detach().cpu()
        h_inpt = model.model.embed_tokens.register_forward_hook(_hook_inpt)
        h_last = model.model.norm.register_forward_hook(_hook_last)

        def _force_attn_out(module, args, kwargs):
            return args, {**kwargs, 'output_attentions': True}
        _force_attn_handles = [
            layer.self_attn.register_forward_pre_hook(_force_attn_out, with_kwargs=True)
            for layer in model.model.layers
        ]

        attn_accum, prmt_accum, cxt_accum, ffn_accum, all_attn_accum, all_ffn_accum, handles = attach_llama_hooks_sum(model, prompt_range, context_range, layers)

        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids.to(device),
                return_dict=True,
                use_cache=True,
            )

        for h in handles:
            h.remove()
        h_inpt.remove()
        h_last.remove()
        for h in _force_attn_handles:
            h.remove()

        all_attn_vector = all_attn_accum.get_cat(gen_max_length=gen_max_length)     # (step, dim)
        all_ffn_vector = all_ffn_accum.get_cat(gen_max_length=gen_max_length)       # (step, dim)

        attn_vector = attn_accum.get_cat(gen_max_length=gen_max_length)             # (step, dim)
        prmt_vector = prmt_accum.get_cat(gen_max_length=gen_max_length)             # (step, dim)
        cxt_vector = cxt_accum.get_cat(gen_max_length=gen_max_length)               # (step, dim)
        qry_vector = prmt_vector - cxt_vector                                       # (step, dim)
        rsp_vector = attn_vector - prmt_vector                                      # (step, dim)
        ffn_vector = ffn_accum.get_cat(gen_max_length=gen_max_length)               # (step, dim)

        ##################################################################################################################################
        ### get vectors
        inpt_vector = _inpt_vec[0]                                                                                     # (step, dim)
        end_vector = inpt_vector + all_attn_vector + all_ffn_vector                                                    # (step, dim)
        final_vector = _final_vec[0]                                                                                   # (step, dim)

        ### extract logits slices and KV caches, then free outputs
        logits_processor = LogitsProcessorList([FP16StableLogitsProcessor(clamp=None)])
        logits_gen = outputs.logits[0, prefix_len-1:-1, :].float().cpu()                # (step, vocab) for likelihood
        logit_first = outputs.logits[0, prefix_len-1, :].unsqueeze(0).float().cpu()     # (1, vocab) for first token
        # full_past_kv: reused for reason generation (avoids re-processing prefix+response)
        # prefix_past_kv: views into full_past_kv, reused for alternative generation
        full_past_kv   = outputs.past_key_values                                        # covers all T tokens
        prefix_past_kv = tuple(
            (kv[0][:, :, :prefix_len, :], kv[1][:, :, :prefix_len, :])
            for kv in full_past_kv
        )
        del outputs

        ### final version
        eps = model.model.norm.variance_epsilon
        gamma = model.model.norm.weight.detach().cpu()                          # (dim,)
        rms = torch.rsqrt(end_vector.pow(2).mean(dim=-1, keepdim=True) + eps)   # (step, 1)

        ### final layer-wise vectors
        fiattn_vector = attn_vector * rms * gamma   # (step, dim)
        fiprmt_vector = prmt_vector * rms * gamma   # (step, dim)
        ficxt_vector = cxt_vector * rms * gamma     # (step, dim)
        fiqry_vector = qry_vector * rms * gamma     # (step, dim)
        firsp_vector = rsp_vector * rms * gamma     # (step, dim)
        fiffn_vector = ffn_vector * rms * gamma     # (step, dim)
        
        ##################################################################################################################################
        ### compute cosine similarity
        compute_gpu_name = "cuda" if torch.cuda.is_available() else "cpu"
        compute_gpu = torch.device(compute_gpu_name)
        
        ficxt_vector = ficxt_vector.to(compute_gpu)  # (step, dim)
        fiprmt_vector = fiprmt_vector.to(compute_gpu)  # (step, dim)
        fiqry_vector = fiqry_vector.to(compute_gpu)  # (step, dim)
        firsp_vector = firsp_vector.to(compute_gpu)  # (step, dim)
        fiffn_vector = fiffn_vector.to(compute_gpu)  # (step, dim)
        fiattn_vector = fiattn_vector.to(compute_gpu)  # (step, dim)
        final_vector = final_vector.to(compute_gpu)        # (step, dim)
            
        conflict_context += torch.nan_to_num(F.cosine_similarity(ficxt_vector, final_vector, dim=-1), nan=0.0).tolist()  # (step, dim) (step, dim) -> (step, )
        conflict_prompt += torch.nan_to_num(F.cosine_similarity(fiprmt_vector, final_vector, dim=-1), nan=0.0).tolist()  # (step, dim) (step, dim) -> (step, )
        conflict_query += torch.nan_to_num(F.cosine_similarity(fiqry_vector, final_vector, dim=-1), nan=0.0).tolist()  # (step, dim) (step, dim) -> (step, )
        conflict_response += torch.nan_to_num(F.cosine_similarity(firsp_vector, final_vector, dim=-1), nan=0.0).tolist()  # (step, dim) (step, dim) -> (step, )
        conflict_ffn += torch.nan_to_num(F.cosine_similarity(fiffn_vector, final_vector, dim=-1), nan=0.0).tolist()  # (step, dim) (step, dim) -> (step, )
    
        del cxt_vector, prmt_vector, qry_vector, rsp_vector, ffn_vector, attn_vector, end_vector
        del ficxt_vector, fiprmt_vector, fiqry_vector, firsp_vector, fiffn_vector, fiattn_vector, final_vector

        ##################################################################################################################################
        ### bi-directional likelihood
        ## Get prob of response span
        _step = logits_gen.shape[0]
        _target_ids = input_ids[0, prefix_len:prefix_len+_step]                         # (step,)
        _probs = F.softmax(logits_gen, dim=-1)                                          # (step, vocab)
        _target_probs = _probs[torch.arange(_step), _target_ids]                        # (step,)
        log_prob_list = torch.log(_target_probs + 1e-8).tolist()

        log_prob_answer = safe_mean_log_prob(log_prob_list)
        likelihood.append(torch.exp(torch.tensor(log_prob_answer)).item())

        if args.gen > 0:
            ## Extract first token candidates from existing outputs (avoid redundant forward pass)
            logit_first = logits_processor(prefix_ids, logit_first)                       # (1, vocab)
            log_prob_first = F.log_softmax(logit_first, dim=-1)                           # (1, vocab)
            first_token_probs, first_token_candidates = torch.topk(log_prob_first, args.numk, dim=-1)
            first_token_candidates = first_token_candidates[0]  # (numk,)
            first_token_probs = first_token_probs[0]            # (numk,)

            ## generate reason
            context_object = get_reason_prompt(args.dataset, prompt)
            reason_prompt = f'\nRefer to the given information and briefly state the reason behind your previous response.\nReason:'

            reason_text = add_special_template_multiturn(prompt, response_rag, reason_prompt)
            reason_input_ids = tokenizer([reason_text], return_tensors="pt").input_ids  # prompt + response_rag + reason_prompt

            # Reuse full KV cache if the first T tokens of reason_input_ids match input_ids.
            _reason_reuse = (
                reason_input_ids.shape[-1] > T and
                torch.equal(reason_input_ids[0, :T], input_ids[0])
            )

            with torch.inference_mode():
                reason_outputs = model.generate(
                    input_ids=reason_input_ids.to(device),
                    past_key_values=full_past_kv if _reason_reuse else None,
                    max_new_tokens=args.gen,
                    do_sample=False,
                    num_beams=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                    logits_processor=logits_processor,
                    use_cache=True,
                )
            reason_output_ids = reason_outputs.sequences[:, reason_input_ids.shape[-1]:]  # only generated tokens
            reason_only_text = tokenizer.decode(reason_output_ids[0], skip_special_tokens=True)

            # Vectorized: stack all score dists and gather in one shot
            _r_scores = torch.stack(reason_outputs.scores, dim=0).squeeze(1).float()       # (gen_len, vocab)
            _r_log_Z  = torch.logsumexp(_r_scores, dim=-1)                                 # (gen_len,)
            _r_target = _r_scores.gather(
                1, reason_output_ids[0].unsqueeze(1).to(_r_scores.device)
            ).squeeze(1)                                                                    # (gen_len,)
            log_prob_reason = safe_mean_log_prob((_r_target - _r_log_Z).tolist())

            ### Delete
            del reason_outputs

            ## Calculate the other num k chunk prob
            log_prob_other_answers = [log_prob_answer]
            log_prob_other_reasons = [log_prob_reason]

            # Pre-tokenize reason_only_ids once (shared across all k)
            reason_only_ids = reason_output_ids.cpu()

            other_reason_ids_list = []
            other_answer_lens_list = []

            ## Batched generation for all other answers — reuse prefix KV cache
            # Expand prefix KV cache to (numk-1) and feed prefix+forced_first_token as input_ids.
            batch_past_kv = tuple(
                (k.expand(args.numk-1, -1, -1, -1), v.expand(args.numk-1, -1, -1, -1))
                for k, v in prefix_past_kv
            )
            first_toks = first_token_candidates[:args.numk-1].unsqueeze(1)             # (numk-1, 1)
            batch_input_ids = torch.cat([
                prefix_ids.expand(args.numk-1, -1),                                    # (numk-1, prefix_len)
                first_toks.to(prefix_ids.device),
            ], dim=1).to(device)                                                        # (numk-1, prefix_len+1)

            with torch.inference_mode():
                batch_gen_outputs = model.generate(
                    input_ids=batch_input_ids,
                    past_key_values=batch_past_kv,
                    max_new_tokens=T-prefix_len-1,
                    do_sample=False,
                    num_beams=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                    logits_processor=logits_processor,
                    use_cache=True,
                )

            # Pre-compute log probs for all steps and all batch elements at once
            _gen_scores = torch.stack(batch_gen_outputs.scores, dim=0).float()         # (gen_len, numk-1, vocab)
            _gen_log_Z  = torch.logsumexp(_gen_scores, dim=-1)                         # (gen_len, numk-1)

            for k in range(args.numk-1):
                other_outputs_ids = batch_gen_outputs.sequences[k, prefix_len:]  # [first_token, gen_1, ...]

                other_answer = tokenizer.decode(other_outputs_ids, skip_special_tokens=True)

                # Vectorized log prob extraction (generated tokens after the forced first token)
                gen_ids = batch_gen_outputs.sequences[k, prefix_len+1:]               # (gen_len,)
                eos_pos = (gen_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                valid_len = eos_pos[0].item() if len(eos_pos) > 0 else len(gen_ids)
                if valid_len > 0:
                    t_ids   = gen_ids[:valid_len].to(_gen_scores.device)               # (valid_len,)
                    t_logit = _gen_scores[:valid_len, k].gather(1, t_ids.unsqueeze(1)).squeeze(1)
                    rest_lp = (t_logit - _gen_log_Z[:valid_len, k]).tolist()
                else:
                    rest_lp = []
                log_prob_other_answers.append(
                    safe_mean_log_prob([first_token_probs[k].item()] + rest_lp)
                )

                # Prepare other_reason_ids
                other_text = add_special_template_multiturn(prompt, other_answer, reason_prompt)
                other_answer_ids = tokenizer([other_text], return_tensors="pt").input_ids
                other_answer_len = other_answer_ids.shape[-1]
                other_reason_ids = torch.cat([other_answer_ids, reason_only_ids], dim=1)

                other_reason_ids_list.append(other_reason_ids)
                other_answer_lens_list.append(other_answer_len)

            del batch_gen_outputs, prefix_past_kv, full_past_kv

            ## Batched forward pass for all other reason log probs
            pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            max_len = max(ids.shape[1] for ids in other_reason_ids_list)

            batch_input_ids = torch.cat([
                F.pad(ids, (0, max_len - ids.shape[1]), value=pad_token_id)
                for ids in other_reason_ids_list
            ], dim=0).long()  # (numk-1, max_len)

            batch_attention_mask = torch.cat([
                F.pad(torch.ones(1, ids.shape[1], dtype=torch.long), (0, max_len - ids.shape[1]), value=0)
                for ids in other_reason_ids_list
            ], dim=0)  # (numk-1, max_len)

            with torch.inference_mode():
                batch_outputs = model(
                    input_ids=batch_input_ids.to(device),
                    attention_mask=batch_attention_mask.to(device),
                    return_dict=True,
                    use_cache=False,
                )

            # Vectorized: compute logsumexp once for all positions and batch elements
            _r_logits = batch_outputs.logits.float()                                        # (numk-1, max_len, vocab)
            _r_log_Z  = torch.logsumexp(_r_logits, dim=-1)                                  # (numk-1, max_len)
            for b_idx, (other_reason_ids, other_answer_len) in enumerate(zip(other_reason_ids_list, other_answer_lens_list)):
                reason_len = other_reason_ids.shape[1] - other_answer_len
                pos_s      = other_answer_len - 1
                token_ids  = other_reason_ids[0, other_answer_len:other_answer_len+reason_len].to(_r_logits.device)
                t_logit    = _r_logits[b_idx, pos_s:pos_s+reason_len].gather(1, token_ids.unsqueeze(1)).squeeze(1)
                log_prob_other_reasons.append(
                    safe_mean_log_prob((t_logit - _r_log_Z[b_idx, pos_s:pos_s+reason_len]).tolist())
                )

            del batch_outputs
                
            ## Marginalize
            joint_answer = torch.tensor(log_prob_other_answers, dtype=torch.float32)
            joint_reason = torch.tensor(log_prob_other_reasons, dtype=torch.float32)

            # Replace NaN/Inf before combining to avoid NaN propagation in softmax
            joint_answer = torch.nan_to_num(joint_answer, nan=-100.0, posinf=100.0, neginf=-100.0)
            joint_reason = torch.nan_to_num(joint_reason, nan=-100.0, posinf=100.0, neginf=-100.0)

            log_prob_joint_all = torch.clamp(joint_answer + joint_reason, min=-100.0, max=100.0)
            probs = torch.softmax(log_prob_joint_all, dim=0)
            bi_directional_likelihood.append(torch.nan_to_num(probs[0], nan=0.0).item())
        else:
            bi_directional_likelihood = [1.0]
            reason_only_text = ""
        
        ## Hallucination label
        for t in gen_token_indices:
            if args.dataset == 'ragtruth' and args.model_name != "llama3-8b":
                label = 1 if is_hallucination_token(t, hallucination_spans) else 0
                hallucination_label.append(label) 
                
                    
        response[i]["likelihood"] = likelihood
        response[i]["bi_directional_likelihood"] = bi_directional_likelihood
        response[i]["reason"] = reason_only_text
        
        if args.dataset == 'ragtruth' and args.model_name != "llama3-8b":
            response[i]["hallucination_label"] = hallucination_label
        elif args.dataset == 'dolly' or args.model_name == "llama3-8b":
            response[i]["hallucination_label"] = [0 if len(response[i]['labels']) == 0 else 1]   
        
        response[i]["conflict_context"] = conflict_context
        response[i]["conflict_prompt"] = conflict_prompt
        response[i]["conflict_query"] = conflict_query
        response[i]["conflict_response"] = conflict_response
        response[i]["conflict_ffn"] = conflict_ffn
        
        utils.append_json(save_path, response[i])

print("Finished")
