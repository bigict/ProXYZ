import collections
import random
from typing import Sequence

from Bio import Align
from Bio.Data import IUPACData
import click
import pandas as pd
from loguru import logger
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece, WordLevel, Unigram
from tokenizers.trainers import (
    BpeTrainer, WordPieceTrainer, WordLevelTrainer, UnigramTrainer
)

from proxyz.data import dataset
from proxyz.data.utils import opener
from proxyz.utils import dict2object

"""Train and inspect subword tokenizers over protein sequences.

Commands: train / evaluate / viz / vocab.

Algorithms
----------
--algorithm selects a matched (model, trainer) pair from `tokenizers`:

    BPE        BPE       + BpeTrainer        frequency-based pair merging
    WordPiece  WordPiece + WordPieceTrainer  likelihood-based pair merging
    Unigram    Unigram   + UnigramTrainer    EM pruning of a piece seed set
                                           (Kudo 2018, subword regularization)
    WordLevel  WordLevel + WordLevelTrainer  whole-word lookup, no subwords

Pre-tokenization
----------------
Deliberately none: the whole sequence is treated as a single word. Subword
candidates are only ever formed *inside* a pre-tokenized word, so splitting per
residue (e.g. Split(Regex("."), behavior="isolated")) would cap every piece at
one character and collapse the vocabulary to the alphabet, never reaching
--vocab_size. Keeping the sequence intact is what allows multi-residue pieces.

Consequences:
  - WordPiece applies max_input_chars_per_word to the *whole sequence*; see
    --max_token_length.
  - WordLevel has no subwords, so its vocabulary becomes a lookup of entire
    sequences. Exposed for completeness, not useful for proteins.

UNK
---
Every model is constructed with unk_token="[UNK]" so out-of-vocabulary input
maps to a real token. Without it, `evaluate` would report a misleading 0% UNK
rate.

Metrics
-------
Proteins have no word boundaries, so `evaluate`'s tokens_per_word is really
tokens per residue: 1.0 is character-level, below 1.0 is subword compression.
"""


@click.group()
def main():
    pass


@main.command("train", context_settings={"show_default": True})
@click.argument("files", type=click.Path(), nargs=-1)
@click.option(
    "--data_format",
    type=click.Choice(["line", "fasta", "foldcomp", "pdb"]),
    default="line",
    help="Input format of the sequence files."
)
@click.option(
    "-o", "--out",
    type=click.Path(),
    default="tokens.json",
    help="Path to the output directory, where the files will be saved"
)
@click.option(
    "--algorithm",
    type=click.Choice(["BPE", "WordPiece", "WordLevel", "Unigram"]),
    default="BPE",
    help="Subword algorithm; selects a matched model/trainer pair. WordLevel has "
    "no subwords: with no pre-tokenizer its vocabulary is whole sequences, so it "
    "is not useful for proteins."
)
@click.option("--vocab_size", type=int, default=30000, help="Vocabulary size.")
@click.option(
    "--min_frequency",
    type=int,
    default=0,
    help="Minimum frequency for a merge (BPE/WordPiece) or a word (WordLevel) to "
    "enter the vocabulary. Ignored by Unigram, whose trainer has no such "
    "parameter."
)
@click.option(
    "--max_token_length",
    type=int,
    default=None,
    help="Meaning depends on --algorithm. "
    "BPE: longest merged token learned during training (unset = unlimited). "
    "Unigram: max_piece_length, the longest candidate piece in the seed set "
    "(unset = library default 16). "
    "WordPiece: max_input_chars_per_word, an INFERENCE-time limit -- any word "
    "longer than this becomes a single [UNK]. There is no pre-tokenizer here, so "
    "the whole sequence is one word: this must exceed the longest sequence or "
    "every input collapses to [UNK] (unset = 1000). "
    "WordLevel: ignored."
)
@click.option(
    "--pretty", is_flag=True, help="Whether the JSON file should be pretty formatted."
)
@click.option("--batch_size", type=int, default=5000, help="The batch size.")
@click.option("-v", "--verbose", is_flag=True, help="verbose output.")
def train(**args):
    args = dict2object(**args)

    algorithms = {
        "BPE": {
            "model_class": BPE,
            "model_args": _opt(unk_token="[UNK]"),
            "trainer_class": BpeTrainer,
            "trainer_args": {
                "min_frequency": args.min_frequency,
                "max_token_length": args.max_token_length,
            },
        },
        "WordPiece": {
            "model_class": WordPiece,
            "model_args": _opt(
                unk_token="[UNK]", max_input_chars_per_word=args.max_token_length
            ),
            "trainer_class": WordPieceTrainer,
            "trainer_args": {"min_frequency": args.min_frequency},
        },
        "WordLevel": {
            "model_class": WordLevel,
            "model_args": _opt(unk_token="[UNK]"),
            "trainer_class": WordLevelTrainer,
            "trainer_args": {"min_frequency": args.min_frequency},
        },
        "Unigram": {
            "model_class": Unigram,
            "model_args": {},
            "trainer_class": UnigramTrainer,
            "trainer_args": _opt(
                unk_token="[UNK]", max_piece_length=args.max_token_length
            ),
        },
    }
    algorithm = dict2object(**algorithms[args.algorithm])

    # Initialize an empty tokenizer
    tokenizer = Tokenizer(algorithm.model_class(**algorithm.model_args))

    # Setup trainer
    trainer = algorithm.trainer_class(
        vocab_size=args.vocab_size,
        show_progress=True,
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]", "[BOS]", "[EOS]"],
        **algorithm.trainer_args,
    )

    tokenizer.train_from_iterator(
        line_iterator(args.files, args.data_format, batch_size=args.batch_size), trainer
    )

    # Save the files
    tokenizer.save(args.out, pretty=args.pretty)

    # Restoring model from learned vocab/merges
    tokenizer = Tokenizer.from_file(args.out)

    # Test encoding
    logger.info(
        "Tokens and their ids from SentencePiece with GFP protein sequence:\n >4EUL_1|Chain A|Green fluorescent protein|Aequorea victoria (6100)\n MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
    )
    encoded = tokenizer.encode(
        "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
    )
    logger.info(encoded.tokens)
    logger.info(encoded.ids)
    logger.info('done!')


@main.command("evaluate", context_settings={"show_default": True})
@click.argument("files", type=click.Path(), nargs=-1)
@click.option(
    "--data_format",
    type=click.Choice(["line", "fasta", "foldcomp", "pdb"]),
    default="line",
    help="Input format of the sequence files."
)
@click.option(
    "-m",
    "--model",
    type=click.Path(),
    default="tokens.json",
    help="Path to the tokenizer.json"
)
@click.option("--batch_size", type=int, default=5000, help="The batch size.")
@click.option(
    "--renyi_alpha", type=float, default=2.5, help="The order of Rényi Entropy."
)
@click.option(
    "--mutation_stability_n_trials",
    type=int,
    default=3,
    help="Number of trials to do to evaluate mutation stability."
)
@click.option(
    "--mutation_stability_cascade_threshold",
    type=int,
    default=2,
    help="Score above which will be mask cascade"
)
@click.option(
    "-o", "--output",
    type=click.Path(),
    default=None,
    help="Write per-sequence metrics to this CSV (supports .gz; '-' for stdout). "
    "Columns: id, length, num_tokens, unk_count, tokens_per_word, unk_rate. "
    "If omitted, only the aggregate summary is printed."
)
@click.option(
    "--output_summary_file",
    type=click.Path(),
    default="-",
    help="Write summaries to this file."
)
@click.option("--seed", type=int, default=42, help="Random seed for reproducibility.")
@click.option("-v", "--verbose", is_flag=True, help="verbose output.")
def evaluate(**args):
    args = dict2object(**args)

    random.seed(args.seed)

    # Restoring model from learned vocab/merges
    tokenizer = Tokenizer.from_file(args.model)

    total_tokens = 0
    total_words = 0
    unk_count = 0
    token_counts = collections.Counter()
    mutation_stabilities = []

    # To calculate standard Levenshtein edit distance
    aligner = Align.PairwiseAligner()
    aligner.match_score = 0.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -1.0

    unk_id = tokenizer.token_to_id("[UNK]")

    rows = []
    data_iterator = dataset.data_iterator(args.data_format)
    for batch in data_iterator(args.files, batch_size=args.batch_size):
        for record in batch:
            encoded = tokenizer.encode(record["text"])

            n_tokens = len(encoded.ids)
            n_chars = len(record["text"])
            n_unk = encoded.ids.count(unk_id)
            token_counts.update(encoded.ids)

            total_tokens += n_tokens
            total_words += n_chars
            unk_count += n_unk

            edit_distances = None
            if args.mutation_stability_n_trials > 0 and n_chars > 0:
                # Introduces single random amino acid point mutations and measures:
                # - Mean Token Edit Distance: Ideal is ~1.0 (only 1 token changes per 1
                #   residue mutation).
                # - Cascade Rate: % of mutations that alter >1 token (destabilizing
                #   U-Net skip connections).
                edit_distances = np.zeros(
                    args.mutation_stability_n_trials, dtype=np.float64
                )
                for i in range(args.mutation_stability_n_trials):
                    pos = random.randrange(n_chars)
                    mut_aa = random.choice(
                        [
                            aa for aa in IUPACData.protein_letters
                            if aa != record["text"][pos]
                        ]
                    )
                    mut_seq = record["text"][:pos] + mut_aa + record["text"][pos + 1:]
                    edit_distances[i] = -aligner.score(
                        encoded.ids, tokenizer.encode(mut_seq).ids
                    )
                mutation_stabilities.append(edit_distances)

            if args.output is not None:
                # Per-sequence tokens per residue (char) and UNK rate (%).
                tpw = n_tokens / n_chars if n_chars > 0 else 0
                ur = (n_unk / n_tokens) * 100 if n_tokens > 0 else 0
                row = {
                    "id": record["id"],
                    "length": n_chars,
                    "num_tokens": n_tokens,
                    "unk_count": n_unk,
                    "tokens_per_word": tpw,
                    "unk_rate": ur,
                }
                if edit_distances is not None:
                    row["mean_token_edit_dist"] = float(np.mean(edit_distances))
                    row["cascade_rate_pct"] = float(
                        np.mean(
                            edit_distances > args.mutation_stability_cascade_threshold
                        ) * 100
                    )
                rows.append(row)

    if rows and args.output is not None:
        df = pd.DataFrame(rows)
        with opener(args.output, "w") as f:
            df.to_csv(f, index=False, float_format="%.4f")
        if args.verbose:
            print("Evaluation Summary:")
            print(df.describe())

    # 1. Tokens per residue (proteins have no word boundaries). 1.0 = character
    # level, below 1.0 = subword compression. The 1.1-1.4 heuristic from natural
    # language does not apply here.
    tokens_per_word = total_tokens / total_words if total_words > 0 else 0

    # 2. UNK Rate (Should be as close to 0% as possible)
    unk_rate = (unk_count / total_tokens) * 100 if total_tokens > 0 else 0

    with opener(args.output_summary_file, "w") as f:
        f.write(f"Tokens per Word: {tokens_per_word:.3f}\n")
        f.write(f"UNK Token Rate:  {unk_rate:.3f}%\n")
        if token_counts:
            # 3 Probability distribution over active vocabulary
            counts = np.array(list(token_counts.values()), dtype=np.float64)
            probs = counts / counts.sum()
            vocab_size = tokenizer.get_vocab_size(with_added_tokens=False)
            # Shannon Entropy (bits)
            shannon_h = -np.sum(probs * np.log2(probs))
            # Rényi Entropy & Normalized Efficiency (0 to 1)
            if args.renyi_alpha == 1.0:
                renyi_h = shannon_h
            else:
                renyi_h = np.log2(
                    np.sum(probs ** args.renyi_alpha)
                ) / (1.0 - args.renyi_alpha)
            renyi_efficiency = renyi_h / np.log2(vocab_size)
            active_vocab_ratio = len(token_counts) / vocab_size

            f.write(f"Shannon Entropy: {shannon_h:.3f}\n")
            f.write(f"Bit per Word: {shannon_h * tokens_per_word}\n")
            f.write(
                f"Rényi Efficiency (Higher = balanced vocab usage, fewer dead token): "
                f"{renyi_efficiency:.3f}\n"
            )
            f.write(f"Active Vocab Rate: {active_vocab_ratio:.3f}\n")
        if mutation_stabilities:
            mutation_stabilities = np.concatenate(mutation_stabilities)
            mean_token_edit_dist = float(np.mean(mutation_stabilities))
            cascade_rate_pct = float(np.mean(mutation_stabilities > 1) * 100)
            f.write(f"Mean Token Edit Distance: {mean_token_edit_dist:.3f}\n")
            f.write(f"Cascade Rate: {cascade_rate_pct:.3f}%")


@main.command("viz", context_settings={"show_default": True})
@click.argument("files", type=click.Path(), nargs=-1)
@click.option(
    "--data_format",
    type=click.Choice(["line", "fasta", "foldcomp", "pdb"]),
    default="line",
    help="Input format of the sequence files."
)
@click.option(
    "-m", "--model",
    type=click.Path(),
    default="tokens.json",
    help="Path to the tokenizer.json"
)
@click.option("--batch_size", type=int, default=5000, help="The batch size.")
@click.option("-v", "--verbose", is_flag=True, help="verbose output.")
def viz(**args):
    args = dict2object(**args)

    # Restoring model from learned vocab/merges
    tokenizer = Tokenizer.from_file(args.model)

    for batch in line_iterator(
        args.files, args.data_format, batch_size=args.batch_size
    ):
        for line in batch:
            encoded = tokenizer.encode(line)
            decoded = tokenizer.decode(encoded.ids)

            print(f"Original: {line}")
            print(f"Decoded:  {decoded}")


@main.command("vocab", context_settings={"show_default": True})
@click.option(
    "-m", "--model",
    type=click.Path(),
    default="tokens.json",
    help="Path to the tokenizer.json"
)
@click.option("-v", "--verbose", is_flag=True, help="verbose output.")
def vocab(**args):
    args = dict2object(**args)

    # Restoring model from learned vocab/merges
    tokenizer = Tokenizer.from_file(args.model)

    if args.verbose:
        print(f"{args.model}: vocab_size={tokenizer.get_vocab_size()}")

    vocab = tokenizer.get_vocab(with_added_tokens=False)
    for token, tid in vocab.items():
        print(f"{token}\t{tid}")


def line_iterator(data_files: Sequence[str], data_format: str, batch_size: int = 64):
    iterator = dataset.data_iterator(data_format)
    for batch in iterator(data_files, batch_size=batch_size):
        yield [record["text"] for record in batch]


def _opt(**kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if v is not None}


if __name__ == "__main__":
    main()
