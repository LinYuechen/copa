"""Dynamic NIv2 data preparation used by COPA."""

import json
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


IGNORE_INDEX = -100


def set_global_seed(seed: int) -> None:
    """
    Set global random seed for dataloader-side reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class COPADataset(Dataset):
    """
    Dynamic NIv2 dataset for COPA.

    Key design:
    Evaluation keeps only the query in the final prompt, while training keeps
    the answer for teacher forcing. Training examples are rebuilt at every
    epoch using the deterministic seed ``seed + epoch``.
    """

    def __init__(
        self,
        split,
        min_shot,
        max_shot,
        lm_tokenizer,
        batch_size=32,
        max_seq_len=512,
        max_demonstration_len=284,
        shuffle=True,
        shuffle_demonstrations=False,
        task_size=150,
        use_instruction=False,
        dataset_list=None,
        left_padding=False,
        seed=42,
        full_batch_only=False,
        data_path=None,
    ):
        self.split = split
        self.lm_tokenizer = lm_tokenizer

        self.max_seq_len = max_seq_len
        self.max_demonstration_len = max_demonstration_len
        self.batch_size = batch_size

        self.shuffle = shuffle
        self.shuffle_demonstrations = shuffle_demonstrations

        self.min_shot = min_shot
        self.max_shot = max_shot

        self.use_instruction = use_instruction
        self.left_padding = left_padding

        self.task_size = task_size
        self.dataset_list = dataset_list if dataset_list else None

        self.seed = seed
        self.full_batch_only = full_batch_only

        self.current_epoch_seed = seed

        self.lm_name = lm_tokenizer.name_or_path.split("/")[-1]

        default_files = {
            "train": "copa_train.json",
            "val": "copa_validation.json",
            "validation": "copa_validation.json",
            "test": "copa_test.json",
        }
        if data_path is None:
            if split not in default_files:
                raise ValueError(
                    f"No default data file for split {split!r}; pass data_path explicitly."
                )
            data_path = Path(__file__).resolve().parents[1] / "data" / default_files[split]

        self.raw_data_path = Path(data_path).expanduser().resolve()
        if not self.raw_data_path.is_file():
            raise FileNotFoundError(f"Data file not found: {self.raw_data_path}")

        self._build_batches_from_raw(epoch_seed=self.seed)

    def _set_seed(self, seed: int) -> None:
        """
        Set all relevant random seeds used by this dataset.
        """
        set_global_seed(seed)

    def _build_batches_from_raw(self, epoch_seed=42):
        """
        Build batches from raw NIV2 data.

        For train split:
            cur_shot can be sampled from [min_shot, max_shot].
        For eval/test split:
            cur_shot is fixed as min_shot.

        The function is seed-controlled by epoch_seed.
        """
        self.current_epoch_seed = int(epoch_seed)
        self._set_seed(self.current_epoch_seed)

        print(f"Processing batches from {self.raw_data_path} (seed={self.current_epoch_seed})")

        with open(self.raw_data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.dataset_size = len(self.data)

        input_text_list = []
        task_name_list = []

        lm_input_ids_list = []
        lm_labels_ids_list = []
        lm_input_ids_merged_list = []
        lm_labels_ids_merged_list = []

        for task_name in sorted(self.data.keys()):
            task_dic = self.data[task_name]
            task_instruction = task_dic["Definition"][0].strip()

            if self.dataset_list and task_name not in self.dataset_list:
                continue

            kept_for_task = 0

            for instance_dic in task_dic["Instances"]:
                if kept_for_task >= self.task_size:
                    break

                cur_shot = (
                    random.randint(self.min_shot, self.max_shot)
                    if self.split == "train"
                    else self.min_shot
                )

                try:
                    demons_pairs = [
                        (
                            instance_dic["demonstrations"][i]["input"].strip(),
                            instance_dic["demonstrations"][i]["output"].strip(),
                        )
                        for i in range(cur_shot)
                    ]
                except Exception:
                    print(task_name, len(instance_dic.get("demonstrations", [])), cur_shot)
                    continue

                predict_pairs = [
                    (
                        instance_dic["input"].strip(),
                        instance_dic["output"].strip(),
                    )
                ]

                if self.shuffle_demonstrations:
                    random.shuffle(demons_pairs)

                input_text_pairs = demons_pairs + predict_pairs

                assert len(input_text_pairs) - 1 == cur_shot, (
                    len(input_text_pairs) - 1,
                    cur_shot,
                )

                if self.use_instruction:
                    input_text_pairs = [(task_instruction, None)] + input_text_pairs

                (
                    truncated_input_text_pairs,
                    lm_input_ids,
                    lm_labels_ids,
                    lm_input_ids_merged,
                    lm_labels_ids_merged,
                ) = self.process_example(
                    input_text_pairs=input_text_pairs,
                    tokenizer=self.lm_tokenizer,
                    tokenizer_name=self.lm_name,
                    IGNORE_INDEX=IGNORE_INDEX,
                    is_inference=(self.split != "train"),
                )

                if len(lm_input_ids_merged) > self.max_seq_len:
                    print(
                        f"{task_name}: Skip a {cur_shot}-shot sample of "
                        f"length {len(lm_input_ids_merged)} > {self.max_seq_len}."
                    )
                    continue

                kept_for_task += 1

                task_name_list.append(
                    task_name[:-5] if task_name.endswith(".json") else task_name
                )
                input_text_list.append(truncated_input_text_pairs)

                lm_input_ids_list.append(lm_input_ids)
                lm_labels_ids_list.append(lm_labels_ids)
                lm_input_ids_merged_list.append(lm_input_ids_merged)
                lm_labels_ids_merged_list.append(lm_labels_ids_merged)

        if self.dataset_list:
            print("dataset_list = ", self.dataset_list)

        assert (
            len(input_text_list)
            == len(lm_input_ids_list)
            == len(lm_labels_ids_list)
            == len(lm_input_ids_merged_list)
            == len(lm_labels_ids_merged_list)
        ), "All lists should have the same length"

        if len(input_text_list) == 0 and self.split == "val":
            print(
                "WARNING: eval_task_list filtered out all tasks. "
                "Resetting dataset_list to None to evaluate on all val tasks."
            )

            self.dataset_list = None

            self._build_batches_from_raw(epoch_seed=epoch_seed)
            return

        self.dataset = [
            task_name_list,
            input_text_list,
            lm_input_ids_list,
            lm_labels_ids_list,
            lm_input_ids_merged_list,
            lm_labels_ids_merged_list,
        ]

        self.group_dataset_by_shot = {}

        print("len(input_text_list) = ", len(input_text_list))

        for i in range(len(lm_input_ids_list)):
            shot = len(lm_input_ids_list[i]) - 1

            if self.use_instruction:
                shot -= 1

            self.group_dataset_by_shot.setdefault(shot, []).append(
                [
                    task_name_list[i],
                    input_text_list[i],
                    lm_input_ids_list[i],
                    lm_labels_ids_list[i],
                    lm_input_ids_merged_list[i],
                    lm_labels_ids_merged_list[i],
                ]
            )

        print("Number of examples by shot count:")
        for key in sorted(self.group_dataset_by_shot.keys()):
            print(key, len(self.group_dataset_by_shot[key]))

        # Sort within each shot by merged length for more stable padding efficiency.
        for shot, shot_list in self.group_dataset_by_shot.items():
            if not shot_list:
                continue

            shot_list = sorted(shot_list, key=lambda x: len(x[4]))
            self.group_dataset_by_shot[shot] = list(zip(*shot_list))

        self.batches = self._create_batches()

    def _create_batches(self):
        """
        Create padded batches from grouped examples.
        """
        batches = []

        for shot, packed in self.group_dataset_by_shot.items():
            (
                task_name_list,
                input_text_list,
                lm_input_ids_list,
                lm_labels_ids_list,
                lm_input_ids_merged_list,
                lm_labels_ids_merged_list,
            ) = packed

            for i in range(0, len(input_text_list), self.batch_size):
                batch_task_name_list = list(task_name_list[i: i + self.batch_size])
                batch_input_text_list = list(input_text_list[i: i + self.batch_size])

                batch_lm_input_ids_list = list(lm_input_ids_list[i: i + self.batch_size])
                batch_lm_labels_ids_list = list(lm_labels_ids_list[i: i + self.batch_size])
                batch_lm_input_ids_merged_list = list(
                    lm_input_ids_merged_list[i: i + self.batch_size]
                )
                batch_lm_labels_ids_merged_list = list(
                    lm_labels_ids_merged_list[i: i + self.batch_size]
                )

                (
                    batch_lm_input_ids_list,
                    batch_lm_labels_ids_list,
                    batch_lm_attention_mask_list,
                    batch_lm_input_ids_merged_list,
                    batch_lm_labels_ids_merged_list,
                    batch_lm_attention_mask_merged_list,
                ) = self.process_batch_examples(
                    input_ids_batch=batch_lm_input_ids_list,
                    labels_batch=batch_lm_labels_ids_list,
                    input_ids_batch_merged=batch_lm_input_ids_merged_list,
                    labels_batch_merged=batch_lm_labels_ids_merged_list,
                )

                batch = [
                    batch_task_name_list,
                    batch_input_text_list,
                    batch_lm_input_ids_list,
                    batch_lm_labels_ids_list,
                    batch_lm_attention_mask_list,
                    batch_lm_input_ids_merged_list,
                    batch_lm_labels_ids_merged_list,
                    batch_lm_attention_mask_merged_list,
                ]

                if self.full_batch_only and len(batch[2]) < self.batch_size:
                    continue

                batches.append(batch)

        if self.shuffle:
            rng = random.Random(self.current_epoch_seed)
            rng.shuffle(batches)

        return batches

    def process_batch_examples(
        self,
        input_ids_batch,
        labels_batch,
        input_ids_batch_merged,
        labels_batch_merged,
    ):
        tokenizer = self.lm_tokenizer
        bos_ids, eos_ids, pad_ids = self._get_special_ids(tokenizer)

        assert len(input_ids_batch_merged) == len(labels_batch_merged)

        batch_max_length = 0
        demonstration_max_length = 0

        for i in range(len(input_ids_batch)):
            batch_max_length = max(batch_max_length, len(input_ids_batch_merged[i]))

            demonstration_max_length = max(
                demonstration_max_length,
                max(len(cur_input_ids) for cur_input_ids in input_ids_batch[i]),
            )

        attention_mask_batch = []
        attention_mask_batch_merged = []

        for i in range(len(input_ids_batch)):
            seq_pad_len = batch_max_length - len(input_ids_batch_merged[i])

            if not self.left_padding:
                attention_mask_batch_merged.append(
                    [1] * len(input_ids_batch_merged[i]) + [0] * seq_pad_len
                )

                input_ids_batch_merged[i] = (
                    input_ids_batch_merged[i] + pad_ids * seq_pad_len
                )
                labels_batch_merged[i] = (
                    labels_batch_merged[i] + [IGNORE_INDEX] * seq_pad_len
                )

                attention_mask_batch.append(
                    [
                        [1] * len(cur_input_ids)
                        + [0] * (demonstration_max_length - len(cur_input_ids))
                        for cur_input_ids in input_ids_batch[i]
                    ]
                )

                input_ids_batch[i] = [
                    cur_input_ids
                    + pad_ids * (demonstration_max_length - len(cur_input_ids))
                    for cur_input_ids in input_ids_batch[i]
                ]

                labels_batch[i] = [
                    cur_label
                    + [IGNORE_INDEX] * (demonstration_max_length - len(cur_label))
                    for cur_label in labels_batch[i]
                ]

            else:
                attention_mask_batch_merged.append(
                    [0] * seq_pad_len + [1] * len(input_ids_batch_merged[i])
                )

                input_ids_batch_merged[i] = (
                    pad_ids * seq_pad_len + input_ids_batch_merged[i]
                )
                labels_batch_merged[i] = (
                    [IGNORE_INDEX] * seq_pad_len + labels_batch_merged[i]
                )

                attention_mask_batch.append(
                    [
                        [0] * (demonstration_max_length - len(cur_input_ids))
                        + [1] * len(cur_input_ids)
                        for cur_input_ids in input_ids_batch[i]
                    ]
                )

                input_ids_batch[i] = [
                    pad_ids * (demonstration_max_length - len(cur_input_ids))
                    + cur_input_ids
                    for cur_input_ids in input_ids_batch[i]
                ]

                labels_batch[i] = [
                    [IGNORE_INDEX] * (demonstration_max_length - len(cur_label))
                    + cur_label
                    for cur_label in labels_batch[i]
                ]

            assert (
                len(input_ids_batch_merged[i])
                == len(labels_batch_merged[i])
                == batch_max_length
            )

            assert (
                len(input_ids_batch[i][0])
                == len(labels_batch[i][0])
                == demonstration_max_length
            )

        input_ids_batch_merged = torch.tensor(input_ids_batch_merged, dtype=torch.long)
        labels_batch_merged = torch.tensor(labels_batch_merged, dtype=torch.long)
        attention_mask_batch_merged = torch.tensor(
            attention_mask_batch_merged,
            dtype=torch.long,
        )

        input_ids_batch = torch.tensor(input_ids_batch, dtype=torch.long)
        labels_batch = torch.tensor(labels_batch, dtype=torch.long)
        attention_mask_batch = torch.tensor(attention_mask_batch, dtype=torch.long)

        assert (
            input_ids_batch_merged.shape
            == labels_batch_merged.shape
            == attention_mask_batch_merged.shape
        )

        assert input_ids_batch.shape == labels_batch.shape == attention_mask_batch.shape

        return (
            input_ids_batch,
            labels_batch,
            attention_mask_batch,
            input_ids_batch_merged,
            labels_batch_merged,
            attention_mask_batch_merged,
        )

    def _format_instruction(self, instruction: str) -> str:
        return "### Instruction ###\n" + instruction.strip() + "\n"

    def _format_example_prefix(self, query: str) -> str:
        return "\n\n### Example ###\nInput:\n" + query.strip() + "\nOutput:\n"

    def _truncate_ids(
        self,
        ids: List[int],
        max_len: Optional[int],
        keep="head",
    ) -> List[int]:
        if max_len is None or len(ids) <= max_len:
            return ids

        if keep == "head":
            return ids[:max_len]

        if keep == "tail":
            return ids[-max_len:]

        raise ValueError(f"Unknown keep mode: {keep}")

    def process_example(
        self,
        input_text_pairs,
        tokenizer,
        tokenizer_name,
        IGNORE_INDEX=-100,
        is_inference=False,
    ):
        bos_ids, eos_ids, pad_ids = self._get_special_ids(tokenizer)

        truncated_input_text_pairs = []
        input_ids_list = []
        labels_list = []
        input_ids_list_merged = []
        labels_list_merged = []

        for turn_idx, (query, resp) in enumerate(input_text_pairs):
            is_instruction = (
                turn_idx == 0
                and resp is None
                and self.use_instruction
            )
            is_final = turn_idx == len(input_text_pairs) - 1

            if is_instruction:
                source_text = self._format_instruction(query)
                target_text = None
            else:
                source_text = self._format_example_prefix(query)
                target_text = resp.strip() if resp is not None else None

            source_ids = tokenizer.encode(
                source_text,
                add_special_tokens=False,
            )

            target_ids = (
                tokenizer.encode(target_text, add_special_tokens=False)
                if target_text is not None
                else None
            )

            source_ids = self._truncate_ids(
                source_ids,
                self.max_demonstration_len,
                keep="head",
            )

            if target_ids is not None:
                target_ids = self._truncate_ids(
                    target_ids,
                    self.max_demonstration_len,
                    keep="head",
                )

            if turn_idx == 0 and len(bos_ids) > 0:
                source_ids = bos_ids + source_ids

            if is_instruction:
                input_ids = source_ids
                labels = [IGNORE_INDEX] * len(source_ids)

            elif not is_final:
                tgt = (target_ids if target_ids is not None else []) + eos_ids
                input_ids = source_ids + tgt
                labels = [IGNORE_INDEX] * len(input_ids)

            else:
                if is_inference:
                    input_ids = source_ids
                    labels = [IGNORE_INDEX] * len(source_ids)
                else:
                    tgt = (target_ids if target_ids is not None else []) + eos_ids
                    input_ids = source_ids + tgt
                    labels = [IGNORE_INDEX] * len(source_ids) + tgt

            if len(input_ids) != len(labels):
                raise ValueError(
                    f"len(input_ids)={len(input_ids)} != len(labels)={len(labels)}"
                )

            input_ids_list.append(input_ids)
            labels_list.append(labels)

            input_ids_list_merged.extend(input_ids)
            labels_list_merged.extend(labels)

            truncated_input_text_pairs.append((query, resp))

        return (
            truncated_input_text_pairs,
            input_ids_list,
            labels_list,
            input_ids_list_merged,
            labels_list_merged,
        )

    def _get_special_ids(self, tokenizer):
        bos_ids = (
            [tokenizer.bos_token_id]
            if tokenizer.bos_token_id is not None
            else []
        )

        eos_ids = (
            [tokenizer.eos_token_id]
            if tokenizer.eos_token_id is not None
            else []
        )

        pad_token_id = tokenizer.pad_token_id

        if pad_token_id is None:
            raise ValueError(
                "tokenizer.pad_token_id is None. "
                "Please set tokenizer.pad_token before building dataset."
            )

        pad_ids = [pad_token_id]

        if len(bos_ids) == 0 and len(eos_ids) == 0:
            if (
                getattr(tokenizer, "cls_token_id", None) is not None
                and getattr(tokenizer, "sep_token_id", None) is not None
            ):
                bos_ids = [tokenizer.cls_token_id]
                eos_ids = [tokenizer.sep_token_id]

        if len(bos_ids) == 0 and len(eos_ids) == 0:
            raise ValueError("Need at least one of bos/eos token ids.")

        return bos_ids, eos_ids, pad_ids

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, idx):
        return self.batches[idx]

    def reset(self, epoch=0):
        """
        Rebuild dynamic batches each epoch.

        Train:
            rebuild from raw with seed + epoch.

        Eval/test:
            do not rebuild examples; only reshuffle batches if shuffle=True,
            using a local deterministic RNG.
        """
        epoch_seed = self.seed + int(epoch)

        if self.split == "train":
            self._build_batches_from_raw(epoch_seed=epoch_seed)
        else:
            if self.shuffle:
                rng = random.Random(epoch_seed)
                rng.shuffle(self.batches)


def create_copa_dataloader(
    split,
    min_shot,
    max_shot,
    lm_tokenizer,
    batch_size=32,
    max_seq_len=512,
    max_demonstration_len=256,
    drop_last=False,
    shuffle=True,
    shuffle_demonstrations=False,
    dataset_list="",
    task_size=2000,
    left_padding=False,
    use_instruction=False,
    seed=42,
    full_batch_only=False,
    data_path=None,
):
    """
    Factory for the dynamic COPA dataset.

    Args:
        drop_last:
            Kept for API compatibility. If drop_last=True, it forces
            full_batch_only=True.

        full_batch_only:
            If True, incomplete final batches are dropped.
            For evaluation, keeping this False is usually better.
    """
    if drop_last:
        full_batch_only = True

    dataset = COPADataset(
        split=split,
        min_shot=min_shot,
        max_shot=max_shot,
        lm_tokenizer=lm_tokenizer,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        max_demonstration_len=max_demonstration_len,
        shuffle=shuffle,
        shuffle_demonstrations=shuffle_demonstrations,
        task_size=task_size,
        use_instruction=use_instruction,
        dataset_list=dataset_list if dataset_list else None,
        left_padding=left_padding,
        seed=seed,
        full_batch_only=full_batch_only,
        data_path=data_path,
    )

    return dataset
