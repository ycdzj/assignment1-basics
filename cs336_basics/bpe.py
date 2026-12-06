import os
from collections.abc import Iterable, Iterator

import regex
from cs336_bpe_rs import bpe_merge

from cs336_basics.pretokenization_example import find_chunk_boundaries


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
    sections = [
        (pre_token, count) for pre_token, count in pre_token_counts.items()
    ]
    del pre_token_counts

    initial_vocab = [v.encode() for v in special_tokens]
    initial_vocab += [bytes([i]) for i in range(256)]

    vocab, merges = bpe_merge(sections, initial_vocab, vocab_size)
    return {idx: token for idx, token in enumerate(vocab)}, merges


class BPETokenizer:
    vocab: dict[int, bytes]
    merges: list[tuple[bytes, bytes]]
    special_tokens: list[str]

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str],
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        return b"".join([self.vocab[id] for id in ids]).decode(errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        raise NotImplementedError
