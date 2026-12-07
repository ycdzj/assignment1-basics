import os
from collections.abc import Iterable, Iterator
from itertools import pairwise

import regex
from cs336_bpe_rs import bpe_merge

from cs336_basics.pretokenization_example import find_chunk_boundaries

PRE_TOKEN_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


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

    vocab, merges = bpe_merge(sections, vocab_size - len(special_tokens))
    vocab.extend([v.encode() for v in special_tokens])
    return {idx: token for idx, token in enumerate(vocab)}, merges


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str],
    ):
        self.vocab = vocab
        self.merges = {pair: idx for idx, pair in enumerate(merges)}
        special_tokens = sorted(set(special_tokens), key=lambda s: (-len(s), s))
        self.special_token_pat = "|".join(
            [regex.escape(v) for v in special_tokens]
        )
        self.rev_vocab = {v: k for k, v in vocab.items()}

    def encode(self, text: str) -> list[int]:
        idx = 0
        tokens = []
        if self.special_token_pat != "":
            for match in regex.finditer(self.special_token_pat, text):
                tokens.extend(self.encode_chunk(text[idx : match.start()]))
                tokens.append(self.rev_vocab[match.group().encode()])
                idx = match.end()
        tokens.extend(self.encode_chunk(text[idx:]))
        return tokens

    def encode_chunk(self, chunk: str) -> list[int]:
        if len(chunk) == 0:
            return []
        results: list[int] = []
        for pre_token in regex.finditer(PRE_TOKEN_PAT, chunk):
            pre_token = pre_token.group().encode()
            tokens = [bytes([b]) for b in pre_token]
            while True:
                min_idx = None
                min_pair = None
                for pair in pairwise(tokens):
                    if pair not in self.merges:
                        continue
                    idx = self.merges[pair]
                    if min_idx is None or idx < min_idx:
                        min_idx = idx
                        min_pair = pair
                if min_idx is None:
                    break
                next_tokens = []
                i = 0
                while i < len(tokens):
                    if i + 1 < len(tokens):
                        if (tokens[i], tokens[i + 1]) == min_pair:
                            next_tokens.append(tokens[i] + tokens[i + 1])
                            i += 2
                            continue
                    next_tokens.append(tokens[i])
                    i += 1
                tokens = next_tokens
            results.extend([self.rev_vocab[token] for token in tokens])
        return results

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        return iter(self.encode("".join(iterable)))

    def decode(self, ids: list[int]) -> str:
        return b"".join([self.vocab[id] for id in ids]).decode(errors="replace")
