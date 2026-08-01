"""COPA training with high-risk order search and local LoRA smoothing."""

import os
import random
import uuid
import numpy as np

from tqdm import tqdm
import torch
import json
import argparse

from torch.nn.utils import clip_grad_norm_

from copa_modeling import build_copa_model
from copa_data import create_copa_dataloader
from torch.nn import CrossEntropyLoss

import wandb
import math

from scipy.optimize import linear_sum_assignment
import concurrent.futures

from transformers import get_cosine_schedule_with_warmup

from copa_evaluate import eval_all_permutations, calculate_statistics

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train COPA.")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument("--train_data_path", type=str, default=None)
    parser.add_argument("--validation_data_path", type=str, default=None)
    parser.add_argument("--train_task_size", type=int, default=2000)
    parser.add_argument("--eval_task_size", type=int, default=100)
    parser.add_argument("--shuffle_demonstrations", type=str2bool, default=False)
    parser.add_argument("--do_eval", type=str2bool, default=True)
    parser.add_argument("--debug", type=str2bool, default=False)
    parser.add_argument("--identity_only", type=str2bool, default=False)

    parser.add_argument('--use_gradient_clip', type=str2bool, default=True)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--skip_nonfinite_update', type=str2bool, default=True)
    parser.add_argument('--max_perm_num', type=int, default=120)
    parser.add_argument('--use_instruction', type=str2bool, default=True)

    parser.add_argument('--model_name_or_path', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument(
        '--model_dtype',
        choices=('bfloat16', 'float16', 'float32'),
        default='bfloat16',
    )
    parser.add_argument('--max_seq_len', type=int, default=1024)
    parser.add_argument('--max_demonstration_len', type=int, default=1024)
    parser.add_argument(
        '--lora_targets',
        default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj',
    )
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--lora_alpha', type=float, default=32.0)
    parser.add_argument('--lora_dropout', type=float, default=0.1)
    parser.add_argument('--additional_target', nargs='+', default=None)

    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    parser.add_argument('--eval_batch_size', type=int, default=16)
    parser.add_argument('--epoch', type=int, default=5)
    parser.add_argument('--min_shot', type=int, default=2)
    parser.add_argument('--max_shot', type=int, default=5)

    parser.add_argument('--adv_start_ratio', type=float, default=0.0)
    parser.add_argument('--adv_warmup_ratio', type=float, default=0.1)
    parser.add_argument('--perm_start_ratio', type=float, default=0.0)
    parser.add_argument('--perm_warmup_ratio', type=float, default=0.1)
    parser.add_argument('--awp_start_ratio', type=float, default=0.1)
    parser.add_argument('--awp_warmup_ratio', type=float, default=0.1)

    parser.add_argument('--perm_adv_steps', type=int, default=1)
    parser.add_argument('--perm_adv_lr', type=float, default=0.7)
    parser.add_argument('--perm_adv_tau', type=float, default=0.2)
    parser.add_argument('--perm_adv_sinkhorn_iters', type=int, default=30)
    parser.add_argument('--lambda_adv', type=float, default=0.5)
    parser.add_argument('--gamma_stab', type=float, default=0.5)
    parser.add_argument('--awp_eps', type=float, default=1e-4)
    parser.add_argument('--max_new_tokens_cap', type=int, default=256)
    parser.add_argument('--max_new_tokens_extra', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=3e-5)
    parser.add_argument('--save_every_step', type=int, default=50)
    parser.add_argument('--eval_every_step', type=int, default=50)
    parser.add_argument('--train_steps', type=int, default=100000000)
    parser.add_argument('--weight_decay', type=float, default=0.1)

    parser.add_argument('--wandb_project', type=str, default='copa')
    parser.add_argument(
        '--wandb_mode',
        choices=('online', 'offline', 'disabled'),
        default='disabled',
    )
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    if args.lambda_adv < 0 or args.gamma_stab < 0 or args.awp_eps < 0:
        parser.error('lambda_adv, gamma_stab, and awp_eps must be non-negative')
    if args.max_new_tokens_cap <= 0 or args.max_new_tokens_extra < 0:
        parser.error('max_new_tokens_cap must be positive and max_new_tokens_extra non-negative')
    if args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        parser.error('batch_size and gradient_accumulation_steps must be positive')
    if args.batch_size % args.gradient_accumulation_steps != 0:
        parser.error('batch_size must be divisible by gradient_accumulation_steps')
    args.micro_batch_size = args.batch_size // args.gradient_accumulation_steps
    return args


def find_closest_permutation(soft_perm_matrix):
    if np.isnan(soft_perm_matrix).any() or np.isinf(soft_perm_matrix).any():
        raise ValueError("Input matrix contains NaN or infinite values.")
    row_ind, col_ind = linear_sum_assignment(1 - soft_perm_matrix)
    perm_matrix = np.zeros_like(soft_perm_matrix)
    perm_matrix[row_ind, col_ind] = 1
    return perm_matrix


def find_closest_permutations_parallel(batch_soft_perm_matrices):
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results = executor.map(find_closest_permutation, batch_soft_perm_matrices)
    return np.array(list(results))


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


def causal_lm_loss(lm_logits, labels):
    shift_logits = lm_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
    assert shift_logits.shape[:2] == shift_labels.shape, (shift_logits.shape, shift_labels.shape)

    loss_fct = CrossEntropyLoss()
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    return loss


def _tensor_is_finite(x):
    return bool(torch.isfinite(x).all().item())


def _grad_list_is_finite(grads):
    for g in grads:
        if g is None:
            continue
        if not torch.isfinite(g).all():
            return False
    return True


def _param_grads_are_finite(params):
    for p in params:
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            return False
    return True


def build_identity_permutations(batch_size, shot, device, dtype=torch.float32):
    eye = torch.eye(shot, device=device, dtype=dtype)
    return eye.unsqueeze(0).repeat(batch_size, 1, 1)


def linear_warmup_ratio(step_idx, start_step, warmup_steps):
    if step_idx < start_step:
        return 0.0
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, float(step_idx - start_step + 1) / float(warmup_steps))


def build_attack_schedule(next_step, total_steps, args):
    total_steps = max(1, int(total_steps))

    adv_start_step = int(total_steps * args.adv_start_ratio)
    adv_warmup_steps = int(total_steps * args.adv_warmup_ratio)

    perm_start_step = int(total_steps * args.perm_start_ratio)
    perm_warmup_steps = int(total_steps * args.perm_warmup_ratio)

    awp_start_step = int(total_steps * args.awp_start_ratio)
    awp_warmup_steps = int(total_steps * args.awp_warmup_ratio)

    adv_ratio = linear_warmup_ratio(next_step, adv_start_step, adv_warmup_steps)
    perm_ratio = linear_warmup_ratio(next_step, perm_start_step, perm_warmup_steps)
    awp_ratio = linear_warmup_ratio(next_step, awp_start_step, awp_warmup_steps)

    perm_adv_steps_eff = 0
    if perm_ratio > 0:
        perm_adv_steps_eff = max(1, int(math.ceil(args.perm_adv_steps * perm_ratio)))

    sched = {
        'adv_ratio': adv_ratio,
        'perm_ratio': perm_ratio,
        'awp_ratio': awp_ratio,

        'lambda_adv_eff': args.lambda_adv * adv_ratio,
        'gamma_stab_eff': args.gamma_stab * adv_ratio,

        'perm_adv_lr_eff': args.perm_adv_lr * perm_ratio,
        'perm_adv_steps_eff': perm_adv_steps_eff,

        'awp_eps_eff': args.awp_eps * awp_ratio,
    }
    return sched


def _build_pack_keep_mask(seg_attention_mask: torch.Tensor) -> torch.Tensor:
    """
    seg_attention_mask: [bz, n_seg, seg_len], 1 means valid token in each segment.

    We want to pack all valid tokens from all segments, but remove exactly ONE token:
    the leading BOS that lives at the first valid position of the first segment.

    This is position-based, not token-id-based, so it is robust even if some token id
    elsewhere numerically equals bos_token_id.
    """
    keep_mask = seg_attention_mask.bool().clone()
    device = keep_mask.device
    bz = keep_mask.shape[0]

    first_seg_mask = keep_mask[:, 0, :]
    assert first_seg_mask.any(dim=-1).all(), "First segment must contain at least one valid token."

    first_valid_pos = first_seg_mask.float().argmax(dim=-1)
    keep_mask[torch.arange(bz, device=device), 0, first_valid_pos] = False
    return keep_mask


def reorder_demonstration_segments(
    model,
    tokenizer,
    batch_lm_input_ids_list,
    batch_lm_attention_mask_list,
    batch_lm_input_ids_merged_list,
    batch_lm_labels_ids_merged_list,
    batch_lm_attention_mask_merged_list,
    latent_permutations,
    hard_permutations,
    use_instruction=False
):
    bos_ids, eos_ids, pad_ids = _get_special_ids(tokenizer)
    embeddings = model.get_input_embeddings()

    latent_permutations = latent_permutations.to(model.device).to(model.dtype)
    hard_permutations = hard_permutations.to(model.device).to(model.dtype)

    batch_lm_input_ids_list = batch_lm_input_ids_list.to(model.device)
    batch_lm_attention_mask_list = batch_lm_attention_mask_list.to(model.device)
    batch_lm_input_ids_merged_list = batch_lm_input_ids_merged_list.to(model.device)
    batch_lm_labels_ids_merged_list = batch_lm_labels_ids_merged_list.to(model.device)
    batch_lm_attention_mask_merged_list = batch_lm_attention_mask_merged_list.to(model.device)

    embedding_shape = embeddings.weight.shape
    bz = batch_lm_input_ids_list.shape[0]
    shot = batch_lm_input_ids_list.shape[1] - 1
    demons_len = batch_lm_input_ids_list.shape[2]
    d = embedding_shape[1]
    if use_instruction:
        shot -= 1

    xs = embeddings(batch_lm_input_ids_list)
    xs_pre = xs[:, :-1, :]
    xs_last = xs[:, -1:, :]
    if use_instruction:
        xs_ins, xs_pre = xs_pre[:, :1, :], xs_pre[:, 1:, :]

    xs_pre_for_permutate = xs_pre.view(xs_pre.shape[0], xs_pre.shape[1], -1)
    assert xs_pre_for_permutate.shape == (bz, shot, demons_len * d), xs_pre_for_permutate.shape

    emb_weight = embeddings.weight
    padding_vector = emb_weight[pad_ids[0]]
    bos_vector = emb_weight[bos_ids[0]]

    xs_pre_ids, xs_last_ids = batch_lm_input_ids_list[:, :-1, :], batch_lm_input_ids_list[:, -1:, :]
    if use_instruction:
        xs_ins_ids, xs_pre_ids = xs_pre_ids[:, :1, :], xs_pre_ids[:, 1:, :]

    xs_pre_for_permutate_ids = xs_pre_ids.view(xs_pre_ids.shape[0], xs_pre_ids.shape[1], -1)
    assert xs_pre_for_permutate_ids.shape[:2] == xs_pre_for_permutate.shape[:2], (
        xs_pre_for_permutate_ids.shape, xs_pre_for_permutate.shape
    )

    perm_eff = (hard_permutations - latent_permutations).detach() + latent_permutations
    perm_ids = hard_permutations

    xs_pre_permuted = torch.matmul(perm_eff, xs_pre_for_permutate)
    xs_pre_permuted_ids = torch.matmul(
        perm_ids.float(),
        xs_pre_for_permutate_ids.float().to(latent_permutations.device)
    )

    assert xs_pre_permuted_ids.shape[:2] == xs_pre_permuted.shape[:2], (
        xs_pre_permuted_ids.shape, xs_pre_permuted.shape
    )

    xs_pre_permuted = xs_pre_permuted.view(xs_pre.shape)
    xs_pre_permuted_ids = xs_pre_permuted_ids.view(xs_pre_ids.shape)

    n_xs = torch.cat((xs_pre_permuted, xs_last), dim=1)
    n_xs_ids = torch.cat((xs_pre_permuted_ids.long().to(xs_last_ids.device), xs_last_ids), dim=1)

    if use_instruction:
        n_xs = torch.cat((xs_ins, n_xs), dim=1)
        n_xs_ids = torch.cat((xs_ins_ids, n_xs_ids), dim=1)

    keep_mask = _build_pack_keep_mask(batch_lm_attention_mask_list)

    valid_elements_per_sample = keep_mask.sum(dim=(1, 2)).tolist()

    extracted_embeds = n_xs[keep_mask]
    split_embeds = list(torch.split(extracted_embeds, valid_elements_per_sample, dim=0))

    extracted_ids = n_xs_ids[keep_mask]
    split_ids = list(torch.split(extracted_ids, valid_elements_per_sample, dim=0))

    assert len(split_embeds) == bz and len(split_ids) == bz, (len(split_embeds), len(split_ids), bz)

    target_seq_len = batch_lm_input_ids_merged_list.shape[-1]

    packed_list = []
    packed_attention_mask = torch.zeros_like(batch_lm_attention_mask_merged_list, device=model.device)

    for i in range(bz):
        seq_body_embed = split_embeds[i]
        seq_body_ids = split_ids[i]

        seq_embed = torch.cat((bos_vector.view(1, -1), seq_body_embed), dim=0)
        seq_ids = torch.cat((
            torch.tensor([bos_ids[0]], device=model.device, dtype=seq_body_ids.dtype),
            seq_body_ids
        ), dim=0)

        seq_len = seq_embed.shape[0]
        expected_len = int(batch_lm_attention_mask_merged_list[i].sum().item())

        assert seq_len == expected_len, (
            f"[reorder_demonstration_segments] seq_len mismatch: got {seq_len}, expected {expected_len}"
        )

        pad_len = target_seq_len - seq_len
        assert pad_len >= 0, (seq_len, target_seq_len)

        if pad_len > 0:
            seq_embed = torch.cat((seq_embed, padding_vector.repeat(pad_len, 1)), dim=0)

        packed_list.append(seq_embed)
        packed_attention_mask[i, :seq_len] = 1

    n_xs = torch.stack(packed_list, dim=0)

    assert n_xs.shape[:2] == batch_lm_attention_mask_merged_list.shape == batch_lm_input_ids_merged_list.shape, (
        n_xs.shape, batch_lm_attention_mask_merged_list.shape, batch_lm_input_ids_merged_list.shape
    )
    assert n_xs.shape[-1] == xs.shape[-1], (n_xs.shape, xs.shape)

    assert torch.equal(
        packed_attention_mask,
        batch_lm_attention_mask_merged_list
    ), (packed_attention_mask, batch_lm_attention_mask_merged_list)

    if os.environ.get("CHECK_ALIGN", "0") == "1":
        src = embeddings(batch_lm_input_ids_merged_list)
        mask = (batch_lm_labels_ids_merged_list != -100)
        if not torch.equal(n_xs[mask], src[mask]):
            raise RuntimeError("Alignment mismatch: reorder_demonstration_segments packing broke label positions.")

    return n_xs


def sinkhorn_log(log_alpha, n_iters=20):
    for _ in range(n_iters):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)
    return torch.exp(log_alpha)


def round_perm_batch(soft_perm):
    soft_cpu = soft_perm.detach().cpu().numpy()
    hard = find_closest_permutations_parallel(soft_cpu)
    hard = torch.tensor(hard, device=soft_perm.device, dtype=soft_perm.dtype)
    return hard


def search_high_risk_orders(model, lm_tokenizer, batch, shot, args, sched):
    (
        batch_task_name_list, batch_input_text_list,
        batch_lm_input_ids_list, batch_lm_labels_ids_list, batch_lm_attention_mask_list,
        batch_lm_input_ids_merged_list, batch_lm_labels_ids_merged_list, batch_lm_attention_mask_merged_list
    ) = batch

    device = model.device
    bz = batch_lm_input_ids_list.shape[0]

    if sched['perm_ratio'] <= 0 or sched['perm_adv_steps_eff'] <= 0:
        identity = build_identity_permutations(bz, shot, device, dtype=torch.float32)
        return identity, identity

    eff_steps = sched['perm_adv_steps_eff']
    eff_lr = sched['perm_adv_lr_eff']

    Z = torch.zeros((bz, shot, shot), device=device, dtype=torch.float32, requires_grad=True)
    Z.data = Z.data + 1e-3 * torch.randn_like(Z)

    was_training = model.training
    model.eval()

    for _ in range(eff_steps):
        S = sinkhorn_log(Z / args.perm_adv_tau, n_iters=args.perm_adv_sinkhorn_iters)
        P_hard = round_perm_batch(S)
        P_search = (P_hard - S).detach() + S

        n_xs = reorder_demonstration_segments(
            model, lm_tokenizer,
            batch_lm_input_ids_list, batch_lm_attention_mask_list,
            batch_lm_input_ids_merged_list, batch_lm_labels_ids_merged_list,
            batch_lm_attention_mask_merged_list,
            latent_permutations=P_search,
            hard_permutations=P_hard,
            use_instruction=args.use_instruction,
        )
        assert n_xs is not None, "reorder_demonstration_segments returned None"

        logits = model(
            inputs_embeds=n_xs.to(model.device).to(model.dtype),
            attention_mask=batch_lm_attention_mask_merged_list.to(model.device),
            return_dict=True
        ).logits

        loss = causal_lm_loss(logits, batch_lm_labels_ids_merged_list)
        (gZ,) = torch.autograd.grad(loss, Z, retain_graph=False, create_graph=False)

        if not torch.isfinite(gZ).all():
            break

        Z = (Z + eff_lr * gZ).detach().requires_grad_(True)

    S = sinkhorn_log(Z / args.perm_adv_tau, n_iters=args.perm_adv_sinkhorn_iters)
    P_hard = round_perm_batch(S)
    P_selected = P_hard

    if was_training:
        model.train()
    return P_selected, P_hard


def select_training_permutation(model, lm_tokenizer, batch, shot, args, sched):
    bz = batch[2].shape[0]
    if sched['perm_ratio'] <= 0:
        identity = build_identity_permutations(bz, shot, model.device, dtype=torch.float32)
        return identity, identity

    return search_high_risk_orders(model, lm_tokenizer, batch, shot, args, sched)


def predictive_alignment_loss(logits_clean, logits_adv, labels):
    lc = logits_clean[:, :-1, :]
    la = logits_adv[:, :-1, :]
    y = labels[:, 1:]
    mask = (y != -100)
    logp = torch.log_softmax(lc, dim=-1).detach()
    logq = torch.log_softmax(la, dim=-1)
    p = logp.exp()
    kl = (p * (logp - logq)).sum(dim=-1)
    return kl[mask].mean()


class LocalLoRASmoothing:
    def __init__(self, model, eps):
        self.model = model
        self.eps = eps
        self.backup = {}

    def perturb(self, grads):
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        assert len(trainable) == len(grads)

        valid_pairs = []
        for p, g in zip(trainable, grads):
            if g is None:
                continue
            if not torch.isfinite(g).all():
                continue
            valid_pairs.append((p, g))

        if len(valid_pairs) == 0:
            self.backup = {}
            return False

        norm_sq = torch.zeros((), device=valid_pairs[0][1].device, dtype=torch.float32)
        for _, g in valid_pairs:
            norm_sq = norm_sq + g.detach().float().pow(2).sum()
        norm = torch.sqrt(norm_sq + 1e-12)

        if (not torch.isfinite(norm).all()) or norm.item() < 1e-12:
            self.backup = {}
            return False

        raw_scale = self.eps / (norm.item() + 1e-12)
        scale = min(raw_scale, 1.0)

        self.backup = {}
        with torch.no_grad():
            for p, g in valid_pairs:
                self.backup[p] = p.data.clone()
                p.add_(scale * g.to(p.dtype))
        return True

    def restore(self):
        with torch.no_grad():
            for p, v in self.backup.items():
                p.data.copy_(v)
        self.backup = {}


def copa_train_step(model, lm_tokenizer, batch, args, sched):
    """
    Build the coupled COPA objective for one micro-batch.

    ``L_clean`` and predictive alignment are evaluated at the current
    parameters. The locally smoothed high-risk loss is evaluated and
    backpropagated separately by :func:`copa_optimizer_step`.
    """
    model.train()

    (
        batch_task_name_list, batch_input_text_list,
        batch_lm_input_ids_list, batch_lm_labels_ids_list, batch_lm_attention_mask_list,
        batch_lm_input_ids_merged_list, batch_lm_labels_ids_merged_list, batch_lm_attention_mask_merged_list
    ) = batch

    bz, shot = batch_lm_input_ids_list.shape[0], batch_lm_input_ids_list.shape[1] - 1
    if args.use_instruction:
        shot -= 1
    assert 2 <= shot <= 15, shot

    embeds_clean = model.get_input_embeddings()(batch_lm_input_ids_merged_list.to(model.device))
    logits_clean_theta = model(
        inputs_embeds=embeds_clean.to(model.dtype),
        attention_mask=batch_lm_attention_mask_merged_list.to(model.device),
        return_dict=True
    ).logits
    L_clean = causal_lm_loss(logits_clean_theta, batch_lm_labels_ids_merged_list)

    need_adv_branch = (
        sched['lambda_adv_eff'] > 0
        or sched['gamma_stab_eff'] > 0
        or sched['awp_eps_eff'] > 0
    )

    if not need_adv_branch:
        zero = L_clean.new_zeros(())
        P_identity = build_identity_permutations(bz, shot, model.device, dtype=torch.float32)
        return {
            'base_loss': L_clean,
            'awp_dir_loss': zero,
            'P_adv': P_identity,
            'P_adv_hard': P_identity,
            'lm_norm': -1,
            'L_clean': L_clean.detach(),
            'L_stab': zero.detach(),
        }

    P_adv, P_adv_hard = select_training_permutation(
        model, lm_tokenizer, batch, shot, args, sched
    )
    if not _tensor_is_finite(P_adv):
        raise RuntimeError("P_adv contains NaN/Inf.")
    if P_adv_hard is not None and not _tensor_is_finite(P_adv_hard):
        raise RuntimeError("P_adv_hard contains NaN/Inf.")

    n_xs_adv_theta = reorder_demonstration_segments(
        model, lm_tokenizer,
        batch_lm_input_ids_list, batch_lm_attention_mask_list,
        batch_lm_input_ids_merged_list, batch_lm_labels_ids_merged_list,
        batch_lm_attention_mask_merged_list,
        latent_permutations=P_adv,
        hard_permutations=P_adv_hard,
        use_instruction=args.use_instruction,
    )
    logits_adv_theta = model(
        inputs_embeds=n_xs_adv_theta.to(model.device).to(model.dtype),
        attention_mask=batch_lm_attention_mask_merged_list.to(model.device),
        return_dict=True
    ).logits

    L_stab = predictive_alignment_loss(
        logits_clean_theta,
        logits_adv_theta,
        batch_lm_labels_ids_merged_list
    )

    awp_dir_loss = causal_lm_loss(logits_adv_theta, batch_lm_labels_ids_merged_list)

    res = {
        'base_loss': L_clean + sched['gamma_stab_eff'] * L_stab,
        'awp_dir_loss': awp_dir_loss,
        'P_adv': P_adv,
        'P_adv_hard': P_adv_hard,
        'lm_norm': -1,
        'L_clean': L_clean.detach(),
        'L_stab': L_stab.detach(),
    }
    return res


def copa_optimizer_step(model, batch, lm_tokenizer, optimizer, scheduler, args, sched):
    (
        batch_task_name_list,
        batch_input_text_list,
        batch_lm_input_ids_list,
        batch_lm_labels_ids_list,
        batch_lm_attention_mask_list,
        batch_lm_input_ids_merged_list,
        batch_lm_labels_ids_merged_list,
        batch_lm_attention_mask_merged_list
    ) = batch

    micro_bz = args.micro_batch_size
    grad_accum = args.gradient_accumulation_steps
    total_bz = len(batch_lm_input_ids_merged_list)

    assert total_bz == micro_bz * grad_accum, (total_bz, micro_bz, grad_accum)

    optimizer.zero_grad(set_to_none=True)
    last_res_dict = None

    for j in range(grad_accum):
        cur_batch = [
            batch_task_name_list[j * micro_bz:(j + 1) * micro_bz],
            batch_input_text_list[j * micro_bz:(j + 1) * micro_bz],
            batch_lm_input_ids_list[j * micro_bz:(j + 1) * micro_bz],
            batch_lm_labels_ids_list[j * micro_bz:(j + 1) * micro_bz],
            batch_lm_attention_mask_list[j * micro_bz:(j + 1) * micro_bz],
            batch_lm_input_ids_merged_list[j * micro_bz:(j + 1) * micro_bz],
            batch_lm_labels_ids_merged_list[j * micro_bz:(j + 1) * micro_bz],
            batch_lm_attention_mask_merged_list[j * micro_bz:(j + 1) * micro_bz],
        ]

        try:
            lm_res_dict = copa_train_step(model, lm_tokenizer, cur_batch, args, sched)
        except Exception as e:
            optimizer.zero_grad(set_to_none=True)
            if args.skip_nonfinite_update:
                return {
                    'lm_loss': float('nan'),
                    'lm_norm': float('nan'),
                    'L_clean': float('nan'),
                    'L_adv': float('nan'),
                    'L_stab': float('nan'),
                    'skipped_update': True,
                    'skip_reason': f'exception in copa_train_step: {repr(e)}',
                }
            raise

        base_loss = lm_res_dict['base_loss']
        awp_dir_loss = lm_res_dict['awp_dir_loss']
        P_adv = lm_res_dict['P_adv']
        P_adv_hard = lm_res_dict['P_adv_hard']

        if (not _tensor_is_finite(base_loss)) or (not _tensor_is_finite(awp_dir_loss)):
            optimizer.zero_grad(set_to_none=True)
            if args.skip_nonfinite_update:
                return {
                    'lm_loss': float('nan'),
                    'lm_norm': float('nan'),
                    'L_clean': float(lm_res_dict['L_clean'].detach().cpu()),
                    'L_adv': float('nan'),
                    'L_stab': float(lm_res_dict['L_stab'].detach().cpu()),
                    'skipped_update': True,
                    'skip_reason': 'non-finite base_loss or awp_dir_loss',
                }
            raise RuntimeError("non-finite base_loss or awp_dir_loss")

        zero = lm_res_dict['L_clean'].new_zeros(())
        L_adv_detached = zero.detach()

        awp_active = (sched['awp_eps_eff'] > 0) and (sched['lambda_adv_eff'] > 0)

        if awp_active:
            trainable = [p for p in model.parameters() if p.requires_grad]
            grads = torch.autograd.grad(
                awp_dir_loss,
                trainable,
                retain_graph=True,
                create_graph=False,
                allow_unused=False
            )

            if not _grad_list_is_finite(grads):
                optimizer.zero_grad(set_to_none=True)
                if args.skip_nonfinite_update:
                    return {
                        'lm_loss': float('nan'),
                        'lm_norm': float('nan'),
                        'L_clean': float(lm_res_dict['L_clean'].detach().cpu()),
                        'L_adv': float('nan'),
                        'L_stab': float(lm_res_dict['L_stab'].detach().cpu()),
                        'skipped_update': True,
                        'skip_reason': 'non-finite grads from awp_dir_loss',
                    }
                raise RuntimeError("non-finite grads from awp_dir_loss")

            (base_loss / grad_accum).backward()

            awp_ctx = LocalLoRASmoothing(model, eps=sched['awp_eps_eff'])
            awp_applied = awp_ctx.perturb(grads)

            try:
                (
                    cur_batch_task_name_list, cur_batch_input_text_list,
                    cur_batch_lm_input_ids_list, cur_batch_lm_labels_ids_list, cur_batch_lm_attention_mask_list,
                    cur_batch_lm_input_ids_merged_list, cur_batch_lm_labels_ids_merged_list, cur_batch_lm_attention_mask_merged_list
                ) = cur_batch

                n_xs_adv_awp = reorder_demonstration_segments(
                    model, lm_tokenizer,
                    cur_batch_lm_input_ids_list, cur_batch_lm_attention_mask_list,
                    cur_batch_lm_input_ids_merged_list, cur_batch_lm_labels_ids_merged_list,
                    cur_batch_lm_attention_mask_merged_list,
                    latent_permutations=P_adv,
                    hard_permutations=P_adv_hard,
                    use_instruction=args.use_instruction,
                )
                logits_adv_awp = model(
                    inputs_embeds=n_xs_adv_awp.to(model.device).to(model.dtype),
                    attention_mask=cur_batch_lm_attention_mask_merged_list.to(model.device),
                    return_dict=True
                ).logits
                L_adv = causal_lm_loss(logits_adv_awp, cur_batch_lm_labels_ids_merged_list)

                if not _tensor_is_finite(L_adv):
                    optimizer.zero_grad(set_to_none=True)
                    if args.skip_nonfinite_update:
                        return {
                            'lm_loss': float('nan'),
                            'lm_norm': float('nan'),
                            'L_clean': float(lm_res_dict['L_clean'].detach().cpu()),
                            'L_adv': float('nan'),
                            'L_stab': float(lm_res_dict['L_stab'].detach().cpu()),
                            'skipped_update': True,
                            'skip_reason': 'non-finite L_adv under LocalLoRASmoothing',
                        }
                    raise RuntimeError("non-finite L_adv under LocalLoRASmoothing")

                (sched['lambda_adv_eff'] * L_adv / grad_accum).backward()
                L_adv_detached = L_adv.detach()
            finally:
                if awp_applied:
                    awp_ctx.restore()
        else:
            total_loss = base_loss

            if sched['lambda_adv_eff'] > 0:
                L_adv = awp_dir_loss
                total_loss = total_loss + sched['lambda_adv_eff'] * L_adv
                L_adv_detached = L_adv.detach()

            if not _tensor_is_finite(total_loss):
                optimizer.zero_grad(set_to_none=True)
                if args.skip_nonfinite_update:
                    return {
                        'lm_loss': float('nan'),
                        'lm_norm': float('nan'),
                        'L_clean': float(lm_res_dict['L_clean'].detach().cpu()),
                        'L_adv': float('nan'),
                        'L_stab': float(lm_res_dict['L_stab'].detach().cpu()),
                        'skipped_update': True,
                        'skip_reason': 'non-finite total_loss without LocalLoRASmoothing',
                    }
                raise RuntimeError("non-finite total_loss without LocalLoRASmoothing")

            (total_loss / grad_accum).backward()

        total_loss_for_log = (
            lm_res_dict['L_clean']
            + sched['lambda_adv_eff'] * L_adv_detached
            + sched['gamma_stab_eff'] * lm_res_dict['L_stab']
        )

        last_res_dict = {
            'lm_loss': total_loss_for_log,
            'lm_norm': -1,
            'L_clean': lm_res_dict['L_clean'],
            'L_adv': L_adv_detached,
            'L_stab': lm_res_dict['L_stab'],
        }

    trainable_with_grad = [p for p in model.parameters() if p.requires_grad and p.grad is not None]

    if len(trainable_with_grad) == 0:
        optimizer.zero_grad(set_to_none=True)
        return {
            'lm_loss': float('nan'),
            'lm_norm': float('nan'),
            'L_clean': float(last_res_dict['L_clean'].detach().cpu()) if last_res_dict is not None else float('nan'),
            'L_adv': float(last_res_dict['L_adv'].detach().cpu()) if last_res_dict is not None else float('nan'),
            'L_stab': float(last_res_dict['L_stab'].detach().cpu()) if last_res_dict is not None else float('nan'),
            'skipped_update': True,
            'skip_reason': 'no gradients found on trainable params',
        }

    if args.use_gradient_clip:
        clip_grad_norm_(
            trainable_with_grad,
            max_norm=args.max_grad_norm,
            error_if_nonfinite=False
        )

    if not _param_grads_are_finite(trainable_with_grad):
        optimizer.zero_grad(set_to_none=True)
        if args.skip_nonfinite_update:
            return {
                'lm_loss': float('nan'),
                'lm_norm': float('nan'),
                'L_clean': float(last_res_dict['L_clean'].detach().cpu()),
                'L_adv': float(last_res_dict['L_adv'].detach().cpu()),
                'L_stab': float(last_res_dict['L_stab'].detach().cpu()),
                'skipped_update': True,
                'skip_reason': 'non-finite gradients before optimizer.step',
            }
        raise RuntimeError("non-finite gradients before optimizer.step")

    grad_sq_sum = 0.0
    for p in trainable_with_grad:
        grad_sq_sum += p.grad.data.norm(2).item() ** 2
    lm_norm = grad_sq_sum ** 0.5

    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)

    out = {
        'lm_loss': float(last_res_dict['lm_loss'].detach().cpu()),
        'lm_norm': float(lm_norm),
        'L_clean': float(last_res_dict['L_clean'].detach().cpu()),
        'L_adv': float(last_res_dict['L_adv'].detach().cpu()),
        'L_stab': float(last_res_dict['L_stab'].detach().cpu()),
        'skipped_update': False,
        'skip_reason': '',
    }
    return out


def evaluate_permutations(split, cur_step, model, tokenizer, args):
    all_results = {}
    was_training = model.training
    model.eval()

    for shot in range(args.max_shot, args.min_shot - 1, -1):
        data_loader = create_copa_dataloader(
            split=split,
            min_shot=shot,
            max_shot=shot,
            lm_tokenizer=tokenizer,
            batch_size=args.eval_batch_size,
            max_seq_len=args.max_seq_len,
            max_demonstration_len=args.max_demonstration_len,
            task_size=args.eval_task_size,
            shuffle=False,
            shuffle_demonstrations=False,
            drop_last=False,
            left_padding=True,
            dataset_list=None,
            use_instruction=args.use_instruction,
            seed=args.seed,
            data_path=args.validation_data_path,
        )
        all_results = eval_all_permutations(model, tokenizer, shot, all_results, data_loader, args)

    metrics_dir = os.path.join(args.output_dir, 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)

    args.metrics_save_path = os.path.join(metrics_dir, f"eval_step{cur_step}_shot{args.min_shot}-{args.max_shot}.json")
    with open(args.metrics_save_path, "w") as fp:
        json.dump(all_results, fp, indent=2)

    res_dic, res_dic_details = calculate_statistics(all_results, args)

    args.metrics_save_path = os.path.join(metrics_dir, f"eval_step{cur_step}_shot{args.min_shot}-{args.max_shot}_res_dic.json")
    with open(args.metrics_save_path, "w") as fp:
        json.dump(res_dic, fp, indent=2)

    args.metrics_save_path = os.path.join(metrics_dir, f"eval_step{cur_step}_shot{args.min_shot}-{args.max_shot}_res_dic_details.json")
    with open(args.metrics_save_path, "w") as fp:
        json.dump(res_dic_details, fp, indent=2)

    avg, worst = 0.0, 0.0
    if len(res_dic) > 0:
        for task_name, task_data in res_dic.items():
            avg += sum([results['Average'] for _, results in task_data.items()]) / len(task_data)
            worst += sum([results['Worst'] for _, results in task_data.items()]) / len(task_data)

        avg /= len(res_dic)
        worst /= len(res_dic)

    if was_training:
        model.train()
    return avg, worst


def train(model, lm_tokenizer, args):
    split = 'train'
    shuffle = True
    task_size = args.train_task_size

    logical_bz = args.batch_size
    micro_bz = args.micro_batch_size

    preview_loader = create_copa_dataloader(
        split=split,
        min_shot=args.min_shot,
        max_shot=args.max_shot,
        lm_tokenizer=lm_tokenizer,
        batch_size=logical_bz,
        max_seq_len=args.max_seq_len,
        max_demonstration_len=args.max_demonstration_len,
        drop_last=False,
        shuffle=shuffle,
        task_size=task_size,
        use_instruction=args.use_instruction,
        shuffle_demonstrations=args.shuffle_demonstrations,
        seed=args.seed,
        data_path=args.train_data_path,
    )

    estimated_steps_per_epoch = len(preview_loader)
    args.train_steps = min(args.train_steps, estimated_steps_per_epoch * args.epoch)

    print('--' * 20)
    print(f'estimated training batches / epoch: {estimated_steps_per_epoch}')
    print(f'logical batch size: {logical_bz}')
    print(f'micro batch size: {micro_bz}')
    print(f'gradient accumulation: {args.gradient_accumulation_steps}')
    print(f'actual training steps: {args.train_steps}')

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(args.train_steps * 0.1)),
        num_training_steps=args.train_steps,
        num_cycles=0.5,
        last_epoch=-1
    )

    model_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(model_dir, exist_ok=True)

    pbar = tqdm(total=args.train_steps)
    global_step = 0

    best_avg, best_worst = 0.0, 0.0
    best_avg_step, best_worst_step = 0, 0

    for epoch_idx in range(args.epoch):
        if global_step >= args.train_steps:
            break

        print(f'\n{"#" * 20} Epoch {epoch_idx} {"#" * 20}')

        if epoch_idx == 0:
            data_loader = preview_loader
        else:
            data_loader = create_copa_dataloader(
                split=split,
                min_shot=args.min_shot,
                max_shot=args.max_shot,
                lm_tokenizer=lm_tokenizer,
                batch_size=logical_bz,
                max_seq_len=args.max_seq_len,
                max_demonstration_len=args.max_demonstration_len,
                drop_last=False,
                shuffle=shuffle,
                task_size=task_size,
                use_instruction=args.use_instruction,
                shuffle_demonstrations=args.shuffle_demonstrations,
                seed=args.seed,
                data_path=args.train_data_path,
            )
            if hasattr(data_loader, "reset"):
                data_loader.reset(epoch=epoch_idx)

        iterator = iter(data_loader)

        for batch in iterator:
            if global_step >= args.train_steps:
                break

            if len(batch[2]) < logical_bz:
                print(f"Skip undersized batch: {len(batch[2])} < logical_bz {logical_bz}")
                continue

            shot = len(batch[2][0]) - 1
            if args.use_instruction:
                shot -= 1

            next_step = global_step + 1
            sched = build_attack_schedule(next_step, args.train_steps, args)

            lm_res_dict = copa_optimizer_step(model, batch, lm_tokenizer, optimizer, scheduler, args, sched)

            if lm_res_dict.get('skipped_update', False):
                print(f"Skip optimizer step: {lm_res_dict.get('skip_reason', 'unknown reason')}")
                continue

            global_step += 1
            pbar.update(1)

            wandb_dic = {
                'lm_loss': lm_res_dict['lm_loss'],
                'lm_norm': lm_res_dict['lm_norm'],
                'L_clean': lm_res_dict['L_clean'],
                'L_adv': lm_res_dict['L_adv'],
                'L_stab': lm_res_dict['L_stab'],
                'shot': shot,

                'adv_ratio': sched['adv_ratio'],
                'perm_ratio': sched['perm_ratio'],
                'awp_ratio': sched['awp_ratio'],

                'lambda_adv_eff': sched['lambda_adv_eff'],
                'gamma_stab_eff': sched['gamma_stab_eff'],
                'perm_adv_lr_eff': sched['perm_adv_lr_eff'],
                'perm_adv_steps_eff': sched['perm_adv_steps_eff'],
                'awp_eps_eff': sched['awp_eps_eff'],
            }
            wandb.log(wandb_dic, step=global_step)

            print(
                f"step {global_step:04d} | "
                f"lloss: {wandb_dic['lm_loss']:.4f}, "
                f"lnorm: {wandb_dic['lm_norm']:.2f}, "
                f"L_clean: {wandb_dic['L_clean']:.4f}, "
                f"L_adv: {wandb_dic['L_adv']:.4f}, "
                f"L_stab: {wandb_dic['L_stab']:.4f}, "
                f"shot: {shot} | "
                f"adv_ratio: {wandb_dic['adv_ratio']:.3f}, "
                f"perm_ratio: {wandb_dic['perm_ratio']:.3f}, "
                f"awp_ratio: {wandb_dic['awp_ratio']:.3f}, "
                f"lambda_adv_eff: {wandb_dic['lambda_adv_eff']:.4f}, "
                f"gamma_stab_eff: {wandb_dic['gamma_stab_eff']:.4f}, "
                f"perm_adv_lr_eff: {wandb_dic['perm_adv_lr_eff']:.4f}, "
                f"awp_eps_eff: {wandb_dic['awp_eps_eff']:.6f}"
            )

            do_eval = args.do_eval and (
                global_step % args.eval_every_step == 0 or global_step == args.train_steps
            )
            do_save = (
                global_step % args.save_every_step == 0 or global_step == args.train_steps
            )

            # Save first so a non-critical evaluation failure cannot discard the
            # checkpoint that was just trained.
            if do_save:
                save_path = os.path.join(model_dir, f"{global_step}_step")
                model.save_pretrained(save_path)
                print(f"Saved model to {save_path}")

            if do_eval:
                split_eval = 'val'
                print(f'evaluating at global_step {global_step}...')

                with torch.inference_mode():
                    cur_avg, cur_worst = evaluate_permutations(split_eval, global_step, model, lm_tokenizer, args=args)

                if cur_avg > best_avg:
                    best_avg, best_avg_step = cur_avg, global_step
                if cur_worst > best_worst:
                    best_worst, best_worst_step = cur_worst, global_step

                print('==' * 20 + f' Evaluate Step {global_step} ' + '==' * 20)
                print('cur_avg, cur_step = ', cur_avg, global_step)
                print('best_avg, best_avg_step = ', best_avg, best_avg_step)
                print()
                print('cur_worst, cur_step = ', cur_worst, global_step)
                print('best_worst, best_worst_step = ', best_worst, best_worst_step)

                wandb.log({
                    'eval_avg': float(cur_avg),
                    'eval_worst': float(cur_worst),
                    'best_avg': float(best_avg),
                    'best_worst': float(best_worst),
                }, step=global_step)

    pbar.close()
    print('#' * 20)
    print('Training is done!')


def main(args):
    wandb.init(
        dir=args.output_dir,
        project=args.wandb_project,
        config=args.__dict__,
        name=args.run_name,
        mode=args.wandb_mode,
    )

    model, lm_tokenizer = build_copa_model(args)
    model.train()
    lm_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e9
    print(f"LM has {lm_trainable_params * 1000:.2f}M trainable parameters")

    train(model, lm_tokenizer, args)


if __name__ == "__main__":
    args = parse_args()
    set_global_seed(args.seed)
    print(f"Running with: {args}")

    run_id = args.run_name
    if run_id is None:
        run_id = str(uuid.uuid4())

    out_dir = os.path.join(args.output_dir, run_id)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    args.output_dir = out_dir

    with open(os.path.join(out_dir, "copa_config.json"), "w") as json_file:
        json.dump(args.__dict__, json_file, indent=4)

    main(args)
