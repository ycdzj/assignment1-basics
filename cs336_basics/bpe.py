import os
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from typing import BinaryIO

import regex

from cs336_basics.pretokenization_example import find_chunk_boundaries


@dataclass
class Text:
    tokens: list[bytes]
    count: int

    def __init__(self, text: bytes, count: int):
        self.tokens = [bytes([b]) for b in text]
        self.count = count


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    PRE_TOKEN_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    pre_token_counts: dict[bytes, int] = {}
    if len(special_tokens) > 0:
        special_token_pat = "|".join([regex.escape(v) for v in special_tokens])
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(
                f, 1000, special_tokens[0].encode()
            )
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                f.seek(start)
                input_text = f.read(end - start).decode(
                    "utf-8", errors="ignore"
                )
                for split in regex.splititer(special_token_pat, input_text):
                    for pre_token in regex.finditer(PRE_TOKEN_PAT, split):
                        pre_token = pre_token.group().encode()
                        pre_token_counts[pre_token] = (
                            pre_token_counts.get(pre_token, 0) + 1
                        )
    else:
        with open(input_path) as f:
            input_text = f.read()
        for pre_token in regex.finditer(PRE_TOKEN_PAT, input_text):
            pre_token = pre_token.group().encode()
            pre_token_counts[pre_token] = pre_token_counts.get(pre_token, 0) + 1
        del input_text
    texts = [
        Text(pre_token, count) for pre_token, count in pre_token_counts.items()
    ]
    del pre_token_counts
    vocab = [v.encode() for v in special_tokens] + [
        bytes([i]) for i in range(256)
    ]
    merges: list[tuple[bytes, bytes]] = []
    while len(vocab) < vocab_size:
        counts: dict[tuple[bytes, bytes], int] = {}
        max_count = 0
        max_pair = None
        for text in texts:
            for pair in pairwise(text.tokens):
                count = counts.get(pair, 0) + text.count
                counts[pair] = count
                if (count, pair) > (max_count, max_pair):
                    max_count = count
                    max_pair = pair
        if max_pair is None:
            break
        left, right = max_pair
        new_token = left + right
        merges.append((left, right))
        vocab.append(new_token)
        for text in texts:
            tokens = []
            i = 0
            while i < len(text.tokens):
                if i + 1 < len(text.tokens):
                    if text.tokens[i] == left and text.tokens[i + 1] == right:
                        tokens.append(new_token)
                        i += 2
                        continue
                tokens.append(text.tokens[i])
                i += 1
            text.tokens = tokens

    return {idx: token for idx, token in enumerate(vocab)}, merges


class BPETokenizer:
    def __init__(self, vocab):
        pass
