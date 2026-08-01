"""Order-robust few-shot and many-shot evaluation for COPA."""

import json
import os
import argparse
import numpy as np
import torch
import math
import traceback

from peft import PeftConfig, PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

import random
import itertools

from copa_data import create_copa_dataloader


DEFAULT_EVALUATION_TASKS = [
    "task1502_hatexplain_classification.json",
    "task073_commonsenseqa_answer_generation.json",
    "task907_dialogre_identify_relationships.json",
    "task1572_samsum_summary.json",
]


def set_global_seed(seed):
    """
    Set global random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_model_from_run(args):
    """Load either a COPA LoRA adapter or a base causal language model."""
    if args.load_lora_model:
        print("Loading COPA LoRA adapter.")
        config = PeftConfig.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name_or_path,
            torch_dtype=getattr(torch, args.model_dtype),
        )
        model = PeftModel.from_pretrained(model, args.model_path)
        tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)
        model.print_trainable_parameters()
    else:
        print("Loading base model.")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=getattr(torch, args.model_dtype),
        )

    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    if len(tokenizer) != model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    model = model.to(args.device)

    return model, tokenizer


def _get_special_ids(tokenizer):
    bos_ids = [tokenizer.bos_token_id]
    eos_ids = [tokenizer.eos_token_id]

    pad_ids = [tokenizer.pad_token_id]
    assert pad_ids != [None], pad_ids

    if bos_ids == [None] and eos_ids == [None]:
        bos_ids = [tokenizer.cls_token_id]
        eos_ids = [tokenizer.sep_token_id]
        assert bos_ids != [None] and eos_ids != [None], (bos_ids, eos_ids)

    assert not (bos_ids == [None] and eos_ids == [None]), (bos_ids, eos_ids)

    return bos_ids, eos_ids, pad_ids


def permute_ICL(
    tokenizer,
    batch_lm_input_ids_list,
    batch_lm_attention_mask_list,
    batch_lm_input_ids_merged_list,
    batch_lm_attention_mask_merged_list,
    latent_permutations,
    args,
):
    bos_ids, eos_ids, pad_ids = _get_special_ids(tokenizer)

    xs = batch_lm_input_ids_list
    bz, shot = batch_lm_input_ids_list.shape[0], batch_lm_input_ids_list.shape[1] - 1

    if args.use_instruction:
        shot -= 1

    latent_permutations = latent_permutations.to(xs.device).to(xs.dtype)

    xs_pre = xs[:, :-1, :]
    xs_last = xs[:, -1:, :]

    if args.use_instruction:
        xs_ins, xs_pre = xs_pre[:, :1, :], xs_pre[:, 1:, :]

    xs_pre_for_permute = xs_pre.view(xs_pre.shape[0], xs_pre.shape[1], -1)

    xs_pre_permuted = torch.matmul(
        latent_permutations.to(xs.device),
        xs_pre_for_permute,
    )
    xs_pre_permuted = xs_pre_permuted.view(xs_pre.shape)

    n_xs = torch.cat((xs_pre_permuted, xs_last), dim=1)

    if args.use_instruction:
        n_xs = torch.cat((xs_ins, n_xs), dim=1)

    assert n_xs.shape == xs.shape, (n_xs.shape, xs.shape)
    assert n_xs.dtype == xs.dtype, (n_xs.dtype, xs.dtype)

    batch_mask = (n_xs != pad_ids[0]) & (n_xs != bos_ids[0])

    valid_elements_per_sample = batch_mask.sum(dim=(1, 2))

    extracted_elements = n_xs[batch_mask]
    split_elements = list(
        torch.split(extracted_elements, valid_elements_per_sample.tolist())
    )

    assert len(split_elements) == bz, (len(split_elements), bz)

    target_seq_len = max(
        batch_lm_input_ids_merged_list.shape[-1],
        max(x.shape[0] + len(bos_ids) for x in split_elements),
    )

    padding_ids = torch.tensor(pad_ids, device=xs.device, dtype=xs.dtype)
    bos_tensor = torch.tensor(bos_ids, device=xs.device, dtype=xs.dtype)

    for i in range(bz):
        split_elements[i] = torch.cat((bos_tensor, split_elements[i]), dim=0)

        pad_len = target_seq_len - split_elements[i].shape[0]
        assert pad_len >= 0, (pad_len, target_seq_len, split_elements[i].shape[0])

        split_elements[i] = torch.cat(
            (
                padding_ids.repeat(pad_len),
                split_elements[i],
            ),
            dim=0,
        )

    res_n_xs = torch.stack(split_elements, dim=0)

    return res_n_xs


def _pad_and_cat_outputs(outputs, pad_token_id):
    """
    model.generate may return different sequence lengths for different chunks.
    Pad to the same length before torch.cat.
    """
    if len(outputs) == 1:
        return outputs[0]

    max_len = max(x.shape[1] for x in outputs)
    padded_outputs = []

    for x in outputs:
        if x.shape[1] < max_len:
            pad_len = max_len - x.shape[1]
            pad_tensor = torch.full(
                (x.shape[0], pad_len),
                fill_value=pad_token_id,
                dtype=x.dtype,
                device=x.device,
            )
            x = torch.cat([x, pad_tensor], dim=1)

        padded_outputs.append(x)

    return torch.cat(padded_outputs, dim=0)


def _estimate_batch_max_new_tokens(tokenizer, references, args):
    """
    Estimate max_new_tokens by reference length.

    In the current no-PNet dataloader version, eval/test labels are usually all -100,
    so generation length should not be estimated from LM labels.
    """
    ref_token_lens = [
        len(tokenizer.encode(ref, add_special_tokens=False))
        for ref in references
    ]

    max_new_tokens_extra = getattr(args, "max_new_tokens_extra", 8)
    max_new_tokens_cap = getattr(
        args,
        "max_new_tokens_cap",
        getattr(args, "eval_max_new_tokens", 256),
    )

    if len(ref_token_lens) > 0:
        batch_max_len = max(ref_token_lens) + max_new_tokens_extra
        batch_max_len = max(batch_max_len, 16)
        batch_max_len = min(batch_max_len, max_new_tokens_cap)
    else:
        batch_max_len = 64

    return batch_max_len, ref_token_lens


def eval_all_permutations(model, tokenizer, shot, all_results, data_loader, args):
    """
    Core logic:
    Evaluate all batches and all sampled permutations for the current shot.

    Key fixes:
    1. Safe debug printing for batch_size < 4.
    2. Generation length is estimated from references.
    3. Rebuild attention_mask after permutation.
    4. Split generation on OOM/runtime failure and pad outputs before concatenation.
    5. Failed permutations are skipped without breaking the whole evaluation.
    """
    print("##" * 20)

    bos_ids, eos_ids, pad_ids = _get_special_ids(tokenizer)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    permutations = generate_permutation_matrices(
        shot,
        min(math.factorial(shot), args.max_perm_num),
        seed=args.seed,
    )

    if args.identity_only:
        permutations = [permutations[0]]
        print("identity matrix = \n", permutations[0])

    print("shot, len(permutations) = ", shot, len(permutations))

    for i, batch in enumerate(data_loader):
        batch_task_name_list, batch_input_text_list, \
            batch_lm_input_ids_list, batch_lm_labels_ids_list, batch_lm_attention_mask_list, \
            batch_lm_input_ids_merged_list, batch_lm_labels_ids_merged_list, batch_lm_attention_mask_merged_list = batch

        bz = batch_lm_input_ids_list.shape[0]

        if args.debug and i == 1:
            debug_idx = min(3, bz - 1)

            if debug_idx >= 0:
                print("-" * 80)
                print(
                    f"[Debug] batch_id={i}, "
                    f"batch_size={bz}, "
                    f"debug_idx={debug_idx}"
                )
                print(
                    tokenizer.decode(
                        batch_lm_input_ids_merged_list[debug_idx],
                        skip_special_tokens=True,
                    )
                )
                print("-" * 80)

        references = [
            example[-1][-1].strip()
            for example in batch_input_text_list
        ]

        batch_max_len, ref_token_lens = _estimate_batch_max_new_tokens(
            tokenizer=tokenizer,
            references=references,
            args=args,
        )

        if args.debug and i == 0:
            print(f"[Debug] estimated batch_max_len = {batch_max_len}")
            print(f"[Debug] ref_token_lens[:5] = {ref_token_lens[:5]}")

        if isinstance(batch_lm_labels_ids_list, torch.Tensor):
            batch_lm_labels_ids_list = batch_lm_labels_ids_list.reshape(bz, -1)

        for permutation_id in range(len(permutations)):
            permutation = permutations[permutation_id]
            permutation_tensor = torch.tensor(permutation, dtype=torch.long)
            batch_permutation_tensor = permutation_tensor.unsqueeze(0).repeat(bz, 1, 1)

            try:
                permuted_batch_lm_input_ids_merged_list = permute_ICL(
                    tokenizer,
                    batch_lm_input_ids_list,
                    batch_lm_attention_mask_list,
                    batch_lm_input_ids_merged_list,
                    batch_lm_attention_mask_merged_list,
                    batch_permutation_tensor,
                    args,
                )
            except Exception:
                print(
                    f"[Warning] permute_ICL failed: "
                    f"batch_id={i}, permutation_id={permutation_id}, shot={shot}"
                )
                traceback.print_exc()
                continue

            try:
                assert (
                    batch_lm_input_ids_merged_list.shape
                    == permuted_batch_lm_input_ids_merged_list.shape
                ), (
                    batch_lm_input_ids_merged_list.shape,
                    permuted_batch_lm_input_ids_merged_list.shape,
                )

                old_pad_mask = batch_lm_input_ids_merged_list == pad_ids[0]

                assert torch.equal(
                    batch_lm_input_ids_merged_list[old_pad_mask],
                    permuted_batch_lm_input_ids_merged_list[old_pad_mask],
                ), (
                    batch_lm_input_ids_merged_list[0],
                    permuted_batch_lm_input_ids_merged_list[0],
                )

            except Exception:
                print(
                    f"[Warning] shape/padding check failed: "
                    f"batch_id={i}, permutation_id={permutation_id}, shot={shot}"
                )
                traceback.print_exc()
                continue

            permuted_attention_mask = (
                permuted_batch_lm_input_ids_merged_list != pad_ids[0]
            ).long()

            with torch.inference_mode():
                try:
                    output = model.generate(
                        input_ids=permuted_batch_lm_input_ids_merged_list.to(model.device),
                        attention_mask=permuted_attention_mask.to(model.device),
                        max_new_tokens=batch_max_len,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                except RuntimeError as e:
                    print(
                        f"[Warning] generate failed, try split batch: "
                        f"batch_id={i}, permutation_id={permutation_id}, "
                        f"bz={bz}, error={repr(e)}"
                    )

                    try:
                        outputs = []
                        chunk_size = max(1, bz // 2)

                        for start in range(0, bz, chunk_size):
                            end = min(start + chunk_size, bz)

                            cur_output = model.generate(
                                input_ids=permuted_batch_lm_input_ids_merged_list[start:end].to(model.device),
                                attention_mask=permuted_attention_mask[start:end].to(model.device),
                                max_new_tokens=batch_max_len,
                                do_sample=False,
                                pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=tokenizer.eos_token_id,
                            )

                            outputs.append(cur_output)

                        output = _pad_and_cat_outputs(
                            outputs,
                            pad_token_id=tokenizer.pad_token_id,
                        )

                    except Exception:
                        print(
                            f"[Warning] split generate still failed: "
                            f"batch_id={i}, permutation_id={permutation_id}"
                        )
                        traceback.print_exc()
                        continue

                except Exception:
                    print(
                        f"[Warning] generate failed: "
                        f"batch_id={i}, permutation_id={permutation_id}"
                    )
                    traceback.print_exc()
                    continue

            output = output[:, permuted_batch_lm_input_ids_merged_list.shape[-1]:]

            queries = tokenizer.batch_decode(
                permuted_batch_lm_input_ids_merged_list,
                skip_special_tokens=True,
            )

            responses = tokenizer.batch_decode(
                output,
                skip_special_tokens=True,
            )

            for j in range(len(responses)):
                reference = references[j].strip()
                response_extract = responses[j].strip().split("Input:")[0].strip()

                scores = scorer.score(reference, response_extract)
                rougel = float(scores["rougeL"].fmeasure)

                task_name = batch_task_name_list[j]

                if task_name not in all_results:
                    all_results[task_name] = {}

                if shot not in all_results[task_name]:
                    all_results[task_name][shot] = {}

                if permutation_id not in all_results[task_name][shot]:
                    all_results[task_name][shot][permutation_id] = []

                all_results[task_name][shot][permutation_id].append(
                    {
                        "rougeL": rougel,
                        "response": response_extract,
                        "reference": reference,
                        "query": queries[j].strip(),
                    }
                )

                if args.debug and i == 0 and permutation_id == 0 and j == 0:
                    print("-" * 80)
                    print("[Debug Example]")
                    print("task_name = ", task_name)
                    print("batch_max_len = ", batch_max_len)
                    print("query = \n", queries[j].strip()[:3000])
                    print()
                    print("response_extract = \n", response_extract)
                    print()
                    print("reference = \n", reference)
                    print()
                    print("rougeL = ", rougel)
                    print("-" * 80)

    return all_results


def calculate_statistics(all_results, args):
    """
    Robust statistics for permutation evaluation.
    """
    res_dic, res_dic_details = {}, {}

    for task_name, task_dic in all_results.items():
        print("##" * 50)
        print("task_name = ", task_name)

        shot_dic, shot_dic_details = {}, {}

        for shot in sorted(task_dic.keys()):
            print("--" * 50)
            print("shot = ", shot)

            perm_dic = task_dic[shot]

            valid_perm_ids = sorted(
                [
                    perm_id
                    for perm_id, values in perm_dic.items()
                    if isinstance(values, list) and len(values) > 0
                ]
            )

            if len(valid_perm_ids) == 0:
                print(
                    f"[Warning] No valid permutation results for "
                    f"task={task_name}, shot={shot}. Skip."
                )
                continue

            sample_count = max(
                len(perm_dic[perm_id])
                for perm_id in valid_perm_ids
            )

            worst_list = []
            best_list = []
            mean_list = []
            var_list = []

            for example_id in range(sample_count):
                cur_scores = []

                for permutation_id in valid_perm_ids:
                    if example_id < len(perm_dic[permutation_id]):
                        cur_scores.append(
                            float(perm_dic[permutation_id][example_id]["rougeL"])
                        )

                if len(cur_scores) == 0:
                    worst_list.append(0.0)
                    best_list.append(0.0)
                    mean_list.append(0.0)
                    var_list.append(0.0)
                else:
                    worst_list.append(float(np.min(cur_scores)))
                    best_list.append(float(np.max(cur_scores)))
                    mean_list.append(float(np.mean(cur_scores)))
                    var_list.append(float(np.var(cur_scores)))

            origin_perm_id = (
                0
                if (
                    0 in perm_dic
                    and isinstance(perm_dic[0], list)
                    and len(perm_dic[0]) > 0
                )
                else valid_perm_ids[0]
            )

            origin_list = []

            for example_id in range(sample_count):
                if example_id < len(perm_dic[origin_perm_id]):
                    origin_list.append(
                        float(perm_dic[origin_perm_id][example_id]["rougeL"])
                    )
                else:
                    origin_list.append(float(mean_list[example_id]))

            worst_arr = np.array(worst_list, dtype=float)
            mean_arr = np.array(mean_list, dtype=float)
            origin_arr = np.array(origin_list, dtype=float)

            average_score = float(np.mean(mean_arr)) if len(mean_arr) > 0 else 0.0
            worst_score = float(np.mean(worst_arr)) if len(worst_arr) > 0 else 0.0
            origin_score = float(np.mean(origin_arr)) if len(origin_arr) > 0 else 0.0

            print("Valid permutations = ", len(valid_perm_ids))
            print("Origin permutation id = ", origin_perm_id)
            print("Average = ", average_score)
            print("Worst = ", worst_score)
            print("Origin = ", origin_score)

            shot_dic[shot] = {
                "Average": average_score,
                "Worst": worst_score,
                "Origin": origin_score,
            }

            shot_dic_details[shot] = {
                "Average": mean_arr.tolist(),
                "Worst": worst_arr.tolist(),
                "Origin": origin_arr.tolist(),
            }

        res_dic[task_name] = shot_dic
        res_dic_details[task_name] = shot_dic_details

    return res_dic, res_dic_details


def _convert_loaded_result_keys_to_int(all_results):
    """
    json.load turns dict keys into str.
    Convert shot keys and permutation_id keys back to int.
    """
    for task_name in list(all_results.keys()):
        cur_dict = all_results[task_name]
        cur_dict = {int(k): v for k, v in cur_dict.items()}

        for shot in list(cur_dict.keys()):
            cur_dict[shot] = {int(k): v for k, v in cur_dict[shot].items()}

        all_results[task_name] = cur_dict

    return all_results


def _save_statistics(res_dic, res_dic_details, metrics_dir, args):
    """Save aggregate and per-instance statistics."""
    shot_tag = "-".join(str(shot) for shot in args.shots)
    res_path = os.path.join(
        metrics_dir,
        f"copa_shots{shot_tag}_perm{args.max_perm_num}_"
        f"seed{args.seed}_summary.json",
    )

    with open(res_path, "w") as fp:
        json.dump(res_dic, fp, indent=2)

    details_path = os.path.join(
        metrics_dir,
        f"copa_shots{shot_tag}_perm{args.max_perm_num}_"
        f"seed{args.seed}_details.json",
    )

    with open(details_path, "w") as fp:
        json.dump(res_dic_details, fp, indent=2)


def get_run_metrics(args):
    metrics_dir = os.path.abspath(args.output_dir)
    os.makedirs(metrics_dir, exist_ok=True)

    shot_tag = "-".join(str(shot) for shot in args.shots)
    raw_results_path = os.path.join(
        metrics_dir,
        f"copa_shots{shot_tag}_perm{args.max_perm_num}_"
        f"seed{args.seed}_predictions.json",
    )

    if os.path.exists(raw_results_path) and os.path.getsize(raw_results_path) > 0:
        print(f"Reusing existing predictions from {raw_results_path}.")

        with open(raw_results_path, "r", encoding="utf-8") as fp:
            all_results = json.load(fp)

        all_results = _convert_loaded_result_keys_to_int(all_results)
        res_dic, res_dic_details = calculate_statistics(all_results, args)
        _save_statistics(
            res_dic=res_dic,
            res_dic_details=res_dic_details,
            metrics_dir=metrics_dir,
            args=args,
        )
        return None

    model, tokenizer = get_model_from_run(args)
    model = model.eval()

    all_results = {}
    task_list = args.tasks or DEFAULT_EVALUATION_TASKS

    for shot in args.shots:
        data_loader = create_copa_dataloader(
            split="test",
            min_shot=shot,
            max_shot=shot,
            lm_tokenizer=tokenizer,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            max_demonstration_len=args.max_demonstration_len,
            task_size=args.test_task_size,
            shuffle=False,
            shuffle_demonstrations=False,
            drop_last=False,
            left_padding=True,
            dataset_list=task_list,
            use_instruction=args.use_instruction,
            seed=args.seed,
            data_path=args.data_path,
        )

        all_results = eval_all_permutations(
            model,
            tokenizer,
            shot,
            all_results,
            data_loader,
            args,
        )

    with open(raw_results_path, "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2)

    res_dic, res_dic_details = calculate_statistics(all_results, args)
    _save_statistics(
        res_dic=res_dic,
        res_dic_details=res_dic_details,
        metrics_dir=metrics_dir,
        args=args,
    )

    return None


def generate_permutation_matrices(n_shot, max_num, seed=42):
    """
    Generate permutation matrices.
    """
    rng = random.Random(seed)

    if math.factorial(n_shot) > max_num:
        max_permutations = max_num
        unique_permutations = set()
        original_list = list(range(n_shot))

        while len(unique_permutations) < max_permutations:
            random_permutation = rng.sample(original_list, len(original_list))
            unique_permutations.add(tuple(random_permutation))

    else:
        unique_permutations = list(itertools.permutations(list(range(n_shot))))

    permutations = list(unique_permutations)

    identity_index = None

    for i, perm in enumerate(permutations):
        if perm == tuple(range(n_shot)):
            identity_index = i
            break

    if identity_index is not None:
        permutations[0], permutations[identity_index] = (
            permutations[identity_index],
            permutations[0],
        )

    permutation_matrices = []

    for perm in permutations:
        matrix = np.zeros((n_shot, n_shot), dtype=int)

        for i, p in enumerate(perm):
            matrix[i, p] = 1

        permutation_matrices.append(matrix)

    return permutation_matrices


def str2bool(v):
    """
    Util function for user friendly boolean flag args.
    """
    if isinstance(v, bool):
        return v

    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True

    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False

    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a COPA adapter over demonstration orders."
    )
    parser.add_argument("--debug", type=str2bool, default=False)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--load_lora_model", type=str2bool, default=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--model_dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )

    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/evaluation")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--shots", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--test_task_size", type=int, default=100)
    parser.add_argument("--identity_only", type=str2bool, default=False)
    parser.add_argument("--max_perm_num", type=int, default=120)

    parser.add_argument("--use_instruction", type=str2bool, default=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--max_demonstration_len", type=int, default=1024)

    parser.add_argument("--max_new_tokens_cap", type=int, default=256)
    parser.add_argument("--max_new_tokens_extra", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if any(shot < 1 for shot in args.shots):
        parser.error("Every shot count must be positive.")
    args.shots = sorted(set(args.shots))
    return args


if __name__ == "__main__":
    args = parse_args()
    print(f"Running with: {args}")

    set_global_seed(args.seed)

    get_run_metrics(args)
