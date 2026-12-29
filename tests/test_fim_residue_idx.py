"""FIM residue_idx rearrangement checks (PR #148).

`apply_fim` must permute `residue_idx` with the same segment order as text /
`feat_fim`, keeping one slot per FIM tag (length n + 3). Regression guard for
the empty-suffix edge case (`cut2 == n`), where `ridx[cut2:cut2 + 1]` is an
empty slice and used to silently drop the <fim_suffix> slot. Run with:

    PYTHONPATH=src TOKENIZERS_PARALLELISM=false \
        python tests/test_fim_residue_idx.py
"""
import random
from unittest import mock

import torch

from proxyz.models.processing_xyz import XYZProcessor as GeneratedProcessor

IGNORE_INDEX = -100


def make_processor(cls, features=None):
    # Skip __init__ (no tokenizer needed): apply_fim only touches these attrs.
    proc = cls.__new__(cls)
    proc.text_column = "text"
    proc.features = features
    proc.ignore_index = IGNORE_INDEX
    return proc


def make_examples(n):
    return {
        "text": ["".join(chr(ord("A") + i % 26) for i in range(n))],
        # Non-zero-based, non-unit-step indices to catch offset assumptions.
        "residue_idx": [torch.arange(n) * 3 + 7],
    }


def expected_residue_idx(ridx, cut1, cut2, is_spm):
    """Spec-level oracle, independent of the tensor implementation.

    Tag slots inherit the first residue index of the segment they introduce;
    an empty suffix falls back to the last residue index (current convention).
    """
    r = ridx.tolist()
    n = len(r)
    prefix, middle, suffix = r[:cut1], r[cut1:cut2], r[cut2:]
    prefix_tag, middle_tag = r[0], r[cut1]
    suffix_tag = r[cut2] if cut2 < n else r[n - 1] + 1
    if is_spm:
        return [suffix_tag] + suffix + [prefix_tag] + prefix + [middle_tag] + middle
    return [prefix_tag] + prefix + [suffix_tag] + suffix + [middle_tag] + middle


def run_fim(proc, examples, cut1, cut2, is_spm):
    with mock.patch("random.randint", side_effect=[cut1, cut2]), mock.patch(
        "random.random", return_value=0.0 if is_spm else 1.0
    ):
        return proc.apply_fim(examples, spm_rate=0.5)


def check_exhaustive(cls):
    proc = make_processor(cls)
    for n in range(1, 9):
        for cut1 in range(n):
            for cut2 in range(cut1 + 1, n + 1):
                for is_spm in (False, True):
                    examples = make_examples(n)
                    text, ridx = examples["text"][0], examples["residue_idx"][0]
                    out = run_fim(proc, examples, cut1, cut2, is_spm)
                    got = out["residue_idx"][0]
                    assert got.numel() == n + 3, (n, cut1, cut2, is_spm)
                    assert got.tolist() == expected_residue_idx(ridx, cut1, cut2, is_spm)
                    # Pin the text layout the oracle assumes.
                    p, m, s = text[:cut1], text[cut1:cut2], text[cut2:]
                    tp, ts, tm = proc.FIM_PREFIX, proc.FIM_SUFFIX, proc.FIM_MIDDLE
                    want = (ts + s + tp + p + tm + m) if is_spm else (tp + p + ts + s + tm + m)
                    assert out["text"][0] == want


def check_empty_suffix_regression(cls):
    proc = make_processor(cls)
    # SPM, cut2 == n: the <fim_suffix> slot must survive (dropped before the fix).
    out = run_fim(proc, {"text": ["MKTAYIAKQR"], "residue_idx": [torch.arange(10) + 5]}, 3, 10, True)
    assert out["residue_idx"][0].tolist() == [15, 5, 5, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14]
    # PSM, empty prefix and suffix.
    out = run_fim(proc, {"text": ["MKTAYIAKQR"], "residue_idx": [torch.arange(10) + 5]}, 0, 10, False)
    assert out["residue_idx"][0].tolist() == [5, 15, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    # n == 1: only <middle> is non-empty.
    out = run_fim(proc, {"text": ["M"], "residue_idx": [torch.tensor([5])]}, 0, 1, True)
    assert out["residue_idx"][0].tolist() == [6, 5, 5, 5]
    out = run_fim(proc, {"text": ["M"], "residue_idx": [torch.tensor([5])]}, 0, 1, False)
    assert out["residue_idx"][0].tolist() == [5, 6, 5, 5]


def check_feature_alignment(cls):
    proc = make_processor(cls, features=["dummy_labels"])
    for n, cut1, cut2, is_spm in [(10, 3, 7, True), (10, 3, 10, True), (10, 0, 10, False), (64, 17, 64, False)]:
        examples = make_examples(n)
        # Feature value encodes its original position: 10 * (pos + 1).
        examples["dummy_labels"] = [(torch.arange(n) + 1) * 10]
        ridx = examples["residue_idx"][0]
        out = run_fim(proc, examples, cut1, cut2, is_spm)
        r_out, f_out = out["residue_idx"][0], out["dummy_labels"][0]
        assert r_out.numel() == f_out.numel() == n + 3
        exp = expected_residue_idx(ridx, cut1, cut2, is_spm)
        for pos, (rv, fv) in enumerate(zip(r_out.tolist(), f_out.tolist())):
            if fv == IGNORE_INDEX:  # tag slot
                assert rv == exp[pos]
            else:  # real residue slot: must point at the same original residue
                assert rv == ridx[fv // 10 - 1].item()


def check_tuple_features(cls):
    proc = make_processor(cls, features=["distogram_labels"])
    examples = make_examples(10)
    examples["distogram_labels"] = ([torch.randn(10, 3)], [torch.ones(10)])
    ridx = examples["residue_idx"][0]
    out = run_fim(proc, examples, 3, 10, True)
    assert out["residue_idx"][0].tolist() == expected_residue_idx(ridx, 3, 10, True)
    for part in out["distogram_labels"]:
        assert part[0].shape[0] == 13


def check_batch_and_absent(cls):
    proc = make_processor(cls)
    texts, cuts = ["MKTAYIAKQR", "ACDEFGHIK", "M"], [(3, 7, True), (0, 9, False), (0, 1, True)]
    examples = {"text": list(texts), "residue_idx": [torch.arange(len(t)) + 7 for t in texts]}
    ridxs = [r.clone() for r in examples["residue_idx"]]
    with mock.patch("random.randint", side_effect=[c for c1, c2, _ in cuts for c in (c1, c2)]), \
         mock.patch("random.random", side_effect=[0.0 if s else 1.0 for _, _, s in cuts]):
        out = proc.apply_fim(examples, spm_rate=0.5)
    for i, (c1, c2, s) in enumerate(cuts):
        assert out["residue_idx"][i].tolist() == expected_residue_idx(ridxs[i], c1, c2, s)
    # No residue_idx / no features: apply_fim must not require them.
    out = run_fim(proc, {"text": ["MKTAYIAKQR"]}, 3, 7, True)
    assert "residue_idx" not in out


def check_random_stress(cls):
    proc = make_processor(cls)
    random.seed(0)
    real_randint, real_random = random.randint, random.random
    calls = []

    def rec_randint(a, b):
        v = real_randint(a, b); calls.append(v); return v

    def rec_random():
        v = real_random(); calls.append(v); return v

    for _ in range(200):
        n = random.randint(1, 512)
        examples = make_examples(n)
        ridx = examples["residue_idx"][0].clone()
        calls.clear()
        with mock.patch("random.randint", side_effect=rec_randint), \
             mock.patch("random.random", side_effect=rec_random):
            out = proc.apply_fim(examples, spm_rate=0.5)
        cut1, cut2, is_spm = calls[0], calls[1], calls[2] < 0.5
        got = out["residue_idx"][0]
        assert got.numel() == n + 3
        assert got.tolist() == expected_residue_idx(ridx, cut1, cut2, is_spm)


def main():
    for cls in (GeneratedProcessor, ):
        name = cls.__module__
        check_exhaustive(cls)
        print(f"PASS [{name}]: exhaustive cuts n=1..8, PSM/SPM, length n+3, spec oracle")
        check_empty_suffix_regression(cls)
        print(f"PASS [{name}]: empty-suffix regression (cut2==n), empty prefix, n==1")
        check_feature_alignment(cls)
        print(f"PASS [{name}]: residue_idx aligns with feat_fim slots")
        check_tuple_features(cls)
        print(f"PASS [{name}]: tuple-feature path")
        check_batch_and_absent(cls)
        print(f"PASS [{name}]: per-sample batch cuts; absent residue_idx tolerated")
        check_random_stress(cls)
        print(f"PASS [{name}]: seeded random stress up to n=512")
    print("All FIM residue_idx checks passed.")


if __name__ == "__main__":
    main()
