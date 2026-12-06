# cs336-bpe-rs

Rust/PyO3 extension for the BPE tokenizer.

## Build and install

From the repository root:

```bash
uv run maturin develop --release --manifest-path rust-bpe/Cargo.toml
```

Or, if the package is installed as an editable path dependency:

```bash
uv sync
```

## Smoke test

```bash
uv run python -c "from cs336_bpe_rs import add, Counter; print(add(2, 3)); c = Counter(); c.increment(); print(c.value)"
```

Expected:

```text
5
1
```

## Rust tests

```bash
cargo test --manifest-path rust-bpe/Cargo.toml
```

If the `extension-module` feature causes linker issues for Rust-only tests, disable it
for those tests or run them through maturin.
