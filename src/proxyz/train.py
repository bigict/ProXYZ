import os
import functools
import random
from typing import Any

import click
from datasets import Dataset
import torch
from transformers import PreTrainedTokenizerFast, Trainer, TrainingArguments

from proxyz.data import dataset, sampler
from proxyz.data.utils import lines, opener
from proxyz.models import XYZConfig, XYZForCausalLM, XYZProcessor
from proxyz.utils import data_utils, model_utils, dict2object


@click.command(context_settings={"show_default": True})
@click.argument("data_files", type=click.Path(), nargs=-1)
@click.option(
    "--eval_files", type=click.Path(), multiple=True, help="Evaluate data files"
)
@click.option(
    "--text_column",
    type=str,
    default="text",
    help="Column name containing the sequence text (default: 'text').",
)
@click.option(
    "--tokenizer_file",
    type=click.Path(),
    default="my_tokenizer.json",
    help="Path to the tokenizer json file.",
)
@click.option(
    "--tokenizer_bpe_dropout",
    type=float,
    default=0,
    help="Stochastic BPE, typically implemented as BPE-Dropout, is a subword "
    "regularization method that randomly drops valid subword merges during "
    "tokenization.",
)
@click.option(
    "--data_format",
    type=click.Choice(["line", "fasta", "foldcomp", "pdb"]),
    default="line",
    help="Input format: one sequence per line ('line'), FASTA ('fasta'), "
    "Foldcomp ('foldcomp') or PDB ('pdb/cif').",
)
@click.option("--model_hidden_size", type=int, default=2048, help="Model width.")
@click.option(
    "--model_intermediate_size",
    type=int,
    default=5632,
    help="Model SwiGLU hidden dimension (usually ~8/3 of hidden_size).",
)
@click.option("--model_num_hidden_layers", type=int, default=24, help="Model depth.")
@click.option(
    "--model_num_attention_heads", type=int, default=16, help="Model attention heads."
)
@click.option(
    "--model_num_key_value_heads",
    type=int,
    default=4,
    help="Model Grouped-Query Attention (GQA) for speed.",
)
@click.option(
    "--model_char_hidden_size",
    type=int,
    default=768,
    help="Character: Model width.",
)
@click.option(
    "--model_char_intermediate_size",
    type=int,
    default=2064,
    help="Character: Model SwiGLU hidden dimension (usually ~8/3 of hidden_size).",
)
@click.option(
    "--model_char_num_hidden_layers",
    type=int,
    default=2,
    help="Character: Model depth.",
)
@click.option(
    "--model_char_num_attention_heads",
    type=int,
    default=6,
    help="Character: Model attention heads.",
)
@click.option(
    "--model_use_char_position_ids",
    is_flag=True,
    help="Character: Model gather position_ids from char_position_ids",
)
@click.option(
    "--model_has_char_lm_head",
    is_flag=True,
    help="Character: Model has char_lm_head",
)
@click.option(
    "--model_has_cle_lm_head",
    is_flag=True,
    help="Character: Model has cle_lm_head",
)
@click.option(
    "--model_has_distogram_lm_head",
    is_flag=True,
    help="Character: Model has distogram_lm_head",
)
@click.option(
    "--model_use_char_fusion",
    is_flag=True,
    help="Character: Model fuse char encoder/decoder features.",
)
@click.option(
    "--model_char_refiner_num_hidden_layers",
    type=int,
    default=0,
    help="Character: Model char decoder refiner depth.",
)
@click.option(
    "--model_class_refiner_num_hidden_layers",
    type=int,
    default=0,
    help="Character: Model classification refiner depth.",
)
@click.option(
    "--model_class_refiner_is_causal",
    is_flag=True,
    help="Character: Whether the attention mask should be a uni-directional (causal) "
    "or bi-directional mask.",
)
@click.option(
    "--model_cle_vocab_size",
    type=int,
    default=dataset.cle_vocab_size,
    help="Character: CLE vocab size."
)
@click.option(
    "--model_distogram_cap",
    type=float,
    default=0,
    help="Character: if > 0, apply Tanh Soft-Cap to distoram logits."
)
@click.option(
    "--model_distogram_chunk_size",
    type=int,
    default=0,
    help="Character: if > 0, compute the distogram loss in chunks of the size along "
    "the batch dimension."
)
@click.option(
    "--max_position_embeddings", type=int, default=4096, help="Context window length."
)
@click.option(
    "--trainable_keys",
    type=str,
    multiple=True,
    default=None,
    help="Partial fine-tuning: keep only the parameters of these modules trainable and "
    "freeze everything else. Repeat for multiple patterns, e.g. "
    "'--trainable_keys distogram_head. --trainable_keys model.trunk'."
)
@click.option(
    "--attn_implementation",
    type=click.Choice(["flash_attention_2", "sdpa", "eager"]),
    default="flash_attention_2",
    help="Attention backend. flash_attention_2 is fastest on Ampere/Ada+ GPUs.",
)
@click.option(
    "--gradient_checkpointing", is_flag=True, help="Enable gradient checkpointing."
)
@click.option(
    "--torch_compile",
    is_flag=True,
    help="Compiles PyTorch code to fused kernels to make it run faster.",
)
@click.option(
    "--output_dir",
    type=click.Path(),
    default="./deepseek_style_model",
    help="Where checkpoints and the final model are saved.",
)
@click.option(
    "--per_device_train_batch_size", type=int, default=4, help="Per-device batch size."
)
@click.option(
    "--gradient_accumulation_steps",
    type=int,
    default=8,
    help="Grad accumulation steps."
)
@click.option("--learning_rate", type=float, default=3e-4, help="Peak learning rate.")
@click.option(
    "--warmup_steps",
    type=int,
    default=0,
    help="Number of steps for a linear warmup from 0 to `learning_rate`."
)
@click.option("--weight_decay", type=float, default=0.1, help="Weight decay.")
@click.option("--num_train_epochs", type=float, default=3.0, help="Training epochs.")
@click.option(
    "--max_steps",
    type=int,
    default=-1,
    help="If > 0, overrides num_train_epochs with a fixed step count.",
)
@click.option("--logging_steps", type=int, default=10, help="Log every N steps.")
@click.option("--save_steps", type=int, default=500, help="Checkpoint every N steps.")
@click.option(
    "--max_sequence_length",
    type=int,
    default=None,
    help="If set, randomly crop sequences longer than this to a subsequence of this "
    "length. Useful for controlling memory usage with variable-length inputs.",
)
@click.option(
    "--crop_min_length",
    type=int,
    default=None,
    help="Minimum sequence length to enable random prefix cropping. Sequences shorter "
    "than this value are kept intact.",
)
@click.option(
    "--crop_p",
    type=float,
    default=0,
    help="Probability of applying random prefix cropping to eligible sequences. "
    "Discards a random N-terminal fragment to improve robustness."
)
@click.option(
    "--coord_mask_file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="File of protein IDs (one per line, '#' comments and blank lines skipped) "
    "whose structure supervision is withheld during training, e.g. proteins with "
    "sequence identity >= 0.30 to the evaluation set. Sequence supervision is kept; "
    "coordinate, distogram and CLE/3di targets are masked out. "
    "Applied to the training split only.",
)
@click.option(
    "--fim_rate",
    type=float,
    default=0.0,
    help="Probability of applying Fill-in-the-Middle (FIM) transformation to each "
    "sequence. 0.0 disables FIM, 1.0 applies FIM to all sequences (DeepSeek-Coder "
    "style).",
)
@click.option(
    "--fim_spm_rate",
    type=float,
    default=0.5,
    help="Among FIM examples, fraction using SPM format (suffix-prefix-middle). "
    "Remaining use PSM format (prefix-suffix-middle).",
)
@click.option(
    "--fim_sft_style",
    is_flag=True,
    help="Only the tokens after <middle> has loss.",
)
@click.option(
    "--eval_strategy",
    type=click.Choice(["no", "steps", "epoch"]),
    default="steps",
    help="When to run validation: 'steps' (every eval_steps), 'epoch' (end of each "
    "epoch), or 'no'.",
)
@click.option(
    "--eval_steps", type=int, default=500, help="Run validation every N steps."
)
@click.option(
    "--dataloader_num_workers", type=int, default=4, help="Dataloader worker processes."
)
@click.option(
    "--dataloader_prefetch_factor",
    type=int,
    default=None,
    help="Number of batches loaded in advance by each worker."
)
@click.option(
    "--report_to",
    multiple=True,
    default=("swanlab", "tensorboard"),
    help="Logging integration(s). Repeat for multiple, e.g. "
    "--report_to swanlab --report_to tensorboard. Use 'none' to disable.",
)
@click.option(
    "--run_name",
    default="proxyz-pretrain",
    help="Run name shown in SwanLab / TensorBoard.",
)
@click.option(
    "--logging_dir",
    type=click.Path(),
    default=None,
    help="TensorBoard log directory (default: <output_dir>/runs).",
)
@click.option(
    "--resume_from_checkpoint",
    is_flag=True,
    help="Load the last checkpoint in args.output_dir as saved by a previous instance "
    "of Trainer. Restores model weights, optimizer state, and training step.",
)
@click.option(
    "--cluster_files",
    type=click.Path(),
    multiple=True,
    help="Clustering files for cluster-based sampling: a TSV of "
    "'cluster_id<TAB>data_row_id...' or an LMDB directory ending in '.db'. "
    "Per-cluster weight = (1 + log(n)) ** power, where n is the cluster size. "
    "Append '#W' to scale all weights from that file, e.g. 'clusters.tsv#2.0' "
    "(default W=1.0).",
)
@click.option(
    "--random_seed",
    type=int,
    default=42,
    help="Initializes the underlying pseudo-random number generator (PRNG).",
)
@click.option(
    "--ignore_data_skip",
    is_flag=True,
    help="When resuming training, skip fast-forwarding through the dataset to reach "
    "the previous state.",
)
@click.option("-v", "--verbose", is_flag=True, help="verbose output.")
def main(**args):
    args = dict2object(**args)

    random.seed(args.random_seed)

    features = [
        f"{lm_head_name}_labels" for has_lm_head, lm_head_name in (
            (args.model_has_char_lm_head, "char"),
            (args.model_has_cle_lm_head, "cle"),
            (args.model_has_distogram_lm_head, "distogram"),
        ) if has_lm_head
    ]

    # ==========================================
    # 0. CHECK DATA SOURCE IS PROVIDED
    # ==========================================
    if not args.data_files:
        raise click.UsageError(
            "No data source given. Pass one or more sequence files, e.g. "
            "`train.py data.txt --tokenizer_file uniref90_30000.json`. "
            "Use '-' to read from stdin."
        )

    # ==========================================
    # 1. LOAD YOUR CUSTOM BPE TOKENIZER
    # ==========================================
    # Wrap your standalone BPE json file into the Hugging Face ecosystem.
    # Add [BOS]/[EOS] as new special tokens (extends vocab by 2) so the model
    # can learn sequence start/end and stop generation on its own.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=args.tokenizer_file,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    processor = XYZProcessor(
        tokenizer=tokenizer, text_column=args.text_column, features=features
    )

    # Ensure the embedding layer matches this size exactly
    vocab_size = len(tokenizer)

    # ==========================================
    # 2. CONFIGURE DEEPSEEK-STYLE ARCHITECTURE
    # ==========================================
    use_cuda = torch.cuda.is_available()

    # Shared config parameters
    # pylint: disable=unexpected-keyword-arg
    config = XYZConfig(
        vocab_size=vocab_size,
        hidden_size=args.model_hidden_size,
        intermediate_size=args.model_intermediate_size,
        num_hidden_layers=args.model_num_hidden_layers,
        num_attention_heads=args.model_num_attention_heads,
        num_key_value_heads=args.model_num_key_value_heads,
        max_position_embeddings=args.max_position_embeddings,
        hidden_act="silu",
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        attn_implementation=args.attn_implementation,
        torch_dtype=torch.bfloat16,
        tie_word_embeddings=False,
        char_hidden_size=args.model_char_hidden_size,
        char_intermediate_size=args.model_char_intermediate_size,
        char_num_hidden_layers=args.model_char_num_hidden_layers,
        char_num_attention_heads=args.model_char_num_attention_heads,
        use_char_position_ids=args.model_use_char_position_ids,
        has_char_lm_head=args.model_has_char_lm_head,
        has_cle_lm_head=args.model_has_cle_lm_head,
        has_distogram_lm_head=args.model_has_distogram_lm_head,
        use_char_fusion=args.model_use_char_fusion,
        char_refiner_num_hidden_layers=args.model_char_refiner_num_hidden_layers,
        class_refiner_num_hidden_layers=args.model_class_refiner_num_hidden_layers,
        class_refiner_is_causal=args.model_class_refiner_is_causal,
        cle_vocab_size=args.model_cle_vocab_size,
        distogram_cap=args.model_distogram_cap,
        distogram_chunk_size=args.model_distogram_chunk_size,
    )
    # pylint: enable=unexpected-keyword-arg
    model = XYZForCausalLM(config)

    # Ensure all parameters are bf16 — FlashAttention requires fp16 or bf16
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        model = model.to(torch.bfloat16)

    if args.verbose:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"--- Dense DeepSeek-Style Model ---")  # pylint: disable=f-string-without-interpolation
        if config.has_characterization:
            print("Use U-net style XYZForCausalLM instead of standard Llama attention.")
        print(f"Attention backend:   {args.attn_implementation}")
        print(f"Total Parameters:    {total_params:,}")
        print(f"Trainable Parameters:{trainable_params:,}")

    if args.trainable_keys:
        n_total, n_trainable = model_utils.apply_trainable_keys(
            model, args.trainable_keys
        )
        if args.verbose:
            print(f"Applied trainable_keys:{args.trainable_keys}")
            print(f"    {n_trainable}/{n_total} parameters remain trainable.")

        # Reentrant checkpointing stops backward at inputs that do not require grad,
        # so trainable modules behind a frozen embedding would never be updated.
        if args.gradient_checkpointing:
            model.enable_input_require_grads()

    # ==========================================
    # 3. PREPARE YOUR DATASET
    # ==========================================
    max_sequence_length = args.max_sequence_length
    if max_sequence_length is None:
        max_sequence_length = args.max_position_embeddings

    # Load dataset from local files
    train_dataset = data_utils.create_dataset(args.data_files, args.data_format)
    eval_dataset = None
    if args.eval_files:
        eval_dataset = data_utils.create_dataset(args.eval_files, args.data_format)

    # Load cluster information and compute sampling weights if cluster files provided
    train_sampler = None
    if args.cluster_files:
        train_sampler = sampler.from_cluster_files(train_dataset, args.cluster_files)
        if args.verbose:
            print(f"--- Cluster-based sampling ---")  # pylint: disable=f-string-without-interpolation
            print(f"Clusters: {len(train_sampler):,}")

    # IDs whose structure must not be supervised (train split only).
    coord_mask_list = None
    if args.coord_mask_file:
        with opener(args.coord_mask_file) as f:
            coord_mask_list = frozenset(
                line for line in lines(f) if not line.startswith("#")
            )
        if args.verbose:
            print("--- Structure masking ---")
            print(f"IDs with structure withheld: {len(coord_mask_list):,}")

    # Apply tokenization
    tokenize_function = functools.partial(
        data_utils.tokenize_function,
        processor,
        args.data_format,
        bpe_dropout=args.tokenizer_bpe_dropout,
        char_apply=config.has_characterization,
        fim_rate=args.fim_rate,
        fim_spm_rate=args.fim_spm_rate,
        fim_sft_style=args.fim_sft_style,
        max_length=max_sequence_length,
    )
    train_dataset = train_dataset.with_transform(
        functools.partial(
            tokenize_function,
            crop_min_length=args.crop_min_length,
            crop_p=args.crop_p,
            coord_mask_list=coord_mask_list,
        )
    )
    if eval_dataset:
        eval_dataset = eval_dataset.with_transform(tokenize_function)

    if args.verbose:
        print(f"--- Train dataset ---")  # pylint: disable=f-string-without-interpolation
        print(f"Examples: {len(train_dataset):,}")
        if eval_dataset:
            print(f"--- Eval dataset ---")  # pylint: disable=f-string-without-interpolation
            print(f"Examples: {len(eval_dataset):,}")

    # ==========================================
    # 4. TRAINING ARGUMENTS & EXECUTION
    # ==========================================

    # Custom Trainer for FIM loss tracking: caches batch data only
    class FIMTrainer(Trainer):
        def __init__(self, train_sampler=None, **kwargs):
            super().__init__(**kwargs)

            self.train_sampler = train_sampler
            self._train_logs = {}
            self._eval_logs = {}

        def _get_train_sampler(self, train_dataset: Dataset = None):
            if self.train_sampler is not None:
                return self.train_sampler
            return super()._get_train_sampler(train_dataset)

        def _prepare_inputs(
            self, inputs: dict[str, torch.Tensor | Any]
        ) -> dict[str, torch.Tensor | Any]:
            inputs = super()._prepare_inputs(inputs)
            if self.processing_class is not None:
                inputs = data_utils.prepare_inputs(self.processing_class, inputs)
            return inputs

        def _local_mean_loss(self, loss: torch.Tensor, scale: int = 1) -> float:
            # Rank-local per-token mean contribution. The cross-rank sum is
            # deferred to log() so micro-batches stay collective-free: a
            # per-micro-batch all_reduce would defeat DDP no_sync pipelining
            # under gradient accumulation (straggler wait at every micro-batch).
            if self.args.n_gpu > 1:
                # nn.DataParallel: mean over gathered replicas cancels the n_gpu
                # scaling that compute_loss applies in-place; already global.
                return loss.detach().mean().item()
            # DDP / single process: undo exactly the scaling HF applied to `loss`
            # (see compute_loss). Summing this local contribution across ranks at
            # log time yields the global per-token mean.
            return (loss.detach() / scale).item()

        def _reduce_scalars(self, values: list[float]) -> list[float]:
            # One batched cross-rank SUM at log time; a no-op under single
            # process / nn.DataParallel (num_processes == 1). Key order must
            # match across ranks (same model config and accumulation path).
            if self.accelerator.num_processes <= 1 or not values:
                return values
            tensor = torch.tensor(values, device=self.accelerator.device)
            tensor = self.accelerator.reduce(tensor, reduction="sum")
            return tensor.tolist()

        def _track_fim_metrics(self, inputs, outputs, loss, loss_scale: int = 1):
            # All values are rank-local; cross-rank aggregation happens once in
            # log() (see _reduce_scalars), keeping micro-batches collective-free.
            n_fim, n_std = (
                inputs["is_fim"].sum().item(), (~inputs["is_fim"]).sum().item()
            )
            n_total = n_fim + n_std
            if n_total == 0:
                return

            mean_loss = self._local_mean_loss(loss, loss_scale)

            # Per-head losses, token and aux treated identically. Model outputs
            # are unscaled snapshots (token_loss is cloned in the model), so
            # direct reads stay correct even if the total loss is later
            # recombined (e.g. weighted aux heads).
            heads = {}
            for key, val in outputs.items():
                if key.endswith("_loss"):
                    if val is not None:
                        heads[key] = val.detach().mean().item()
                    else:
                        heads[key] = .0

            if self.model.training:
                def add(key, val):
                    self._train_logs[key] = self._train_logs.get(key, 0.0) + val

                for tag, n in [("fim", n_fim), ("std", n_std)]:
                    add(f"n_{tag}", n)
                    add(f"loss_{tag}", mean_loss * n / n_total)
                    for key, val in heads.items():
                        add(f"{key}_{tag}", val * n / n_total)
            else:
                # Sample-weighted eval average; keep the proportional split semantics.
                def accum(key, num, den):
                    cur = self._eval_logs.get(key, [0.0, 0.0])
                    self._eval_logs[key] = [p + q for p, q in zip(cur, [num, den])]

                for tag, n in [("fim", n_fim), ("std", n_std)]:
                    accum(f"n_{tag}", n, 0.0)
                    accum(f"loss_{tag}", mean_loss * n, n)
                    for key, val in heads.items():
                        accum(f"{key}_{tag}", val * n, n)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            # Call parent compute_loss (handles label smoothing, loss scaling, etc.)
            loss, outputs = super().compute_loss(
                model,
                inputs,
                return_outputs=True,
                num_items_in_batch=num_items_in_batch
            )

            # ONLY track training metrics if the model is actively training
            if not hasattr(self, "_last_logged"):
                self._last_logged = self._globalstep_last_logged

            # pylint: disable=line-too-long
            if (
                self.args.average_tokens_across_devices
                and (self.model_accepts_loss_kwargs or self.compute_loss_func)
                and num_items_in_batch is not None
            ):
                # TP and EP-as-TP ranks see replicated batches; `num_processes` over-counts
                # them by `tp_size`. Mirror the divisor used in `_get_num_items_in_batch`.
                loss_scale = self.accelerator.num_processes
                if (
                    pc := getattr(self.accelerator, "parallelism_config", None)
                ) is not None:
                    loss_scale //= pc.tp_size
                loss_scale = loss_scale if self.args.n_gpu <= 1 else self.args.n_gpu
            else:
                loss_scale = 1
            # pylint: enable=line-too-long

            if "is_fim" in inputs and loss is not None:
                self._track_fim_metrics(inputs, outputs, loss, loss_scale)

            return (loss, outputs) if return_outputs else loss

        def log(self, logs, start_time=None):
            # Emit training metrics only on training-log steps (those carrying the
            # standard `loss`), so they average over the same step window as `loss`
            # even when an eval-only log() call happens between training logs.
            if self._train_logs and "loss" in logs:
                keys = sorted(self._train_logs)
                reduced = self._reduce_scalars([self._train_logs[k] for k in keys])
                delta = max(self.state.global_step - self._last_logged, 1)
                for key, val in zip(keys, reduced):
                    logs[key] = val / delta
                self._train_logs.clear()
                self._last_logged = self._globalstep_last_logged

            if self._eval_logs:
                keys = sorted(self._eval_logs)
                flat = [v for k in keys for v in self._eval_logs[k]]
                reduced = self._reduce_scalars(flat)
                for i, key in enumerate(keys):
                    num, den = reduced[2 * i], reduced[2 * i + 1]
                    logs[f"eval_{key}"] = num / den if den > 0 else num
                self._eval_logs.clear()

            super().log(logs, start_time=start_time)

    report_to = list(args.report_to) if args.report_to else []
    if report_to in (["none"], ["all"]):
        report_to = "".join(report_to)

    # TensorBoard log directory (set via env var; `logging_dir` kwarg is deprecated)
    logging_dir = args.logging_dir or f"{args.output_dir}/runs"
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", logging_dir)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        adam_beta1=0.9,
        adam_beta2=0.95,                           # DeepSeek beta2 standard
        adam_epsilon=1e-6,
        logging_steps=args.logging_steps,
        include_num_input_tokens_seen="non_padding",  # track consumed non-pad tokens
        save_steps=args.save_steps,
        eval_strategy=args.eval_strategy if args.eval_files else "no",
        eval_steps=args.eval_steps if args.eval_strategy == "steps" else None,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        eval_accumulation_steps=args.gradient_accumulation_steps,
        eval_on_start=bool(args.eval_files),
        label_names=["labels"] + features,
        prediction_loss_only=True,
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=use_cuda,                            # bf16 is preferred on modern GPUs
        torch_compile=args.torch_compile,         # compiles PyTorch code
        ddp_find_unused_parameters=False,         # disabled warning
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_prefetch_factor=args.dataloader_prefetch_factor,
        dataloader_persistent_workers=args.dataloader_num_workers > 0,
        ignore_data_skip=args.ignore_data_skip,
        remove_unused_columns=False,
        report_to=report_to,                      # SwanLab + TensorBoard
        run_name=args.run_name,
    )

    trainer = FIMTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,               # transformers >=5 renamed `tokenizer`
        train_sampler=train_sampler,
    )

    # ==========================================
    # 5. INITIALIZE LOGGERS & START TRAINING
    # ==========================================
    # SwanLab >=0.8 requires an explicit init before the callback can get_run().
    # We init it ourselves so the SwanLabCallback's setup() finds an active run.
    swanlab_active = False
    if report_to != "none" and "swanlab" in report_to:
        try:
            import swanlab  # pylint: disable=import-outside-toplevel

            swanlab_mode = os.environ.get("SWANLAB_MODE", "cloud")
            swanlab.init(
                name=args.run_name,
                project=os.environ.get("SWANLAB_PROJECT", "proxyz"),
                mode=swanlab_mode,
            )
            swanlab_active = True
        except ImportError as e:
            print(f"[warn] SwanLab init failed ({e}), continuing without SwanLab.")

    # Start or resume pre-training
    if args.resume_from_checkpoint:
        print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Finish SwanLab run
    if swanlab_active:
        import swanlab  # pylint: disable=import-outside-toplevel
        swanlab.finish()

    # Save final weights and configuration
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    # Clean up distributed process group to avoid resource leaks
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
