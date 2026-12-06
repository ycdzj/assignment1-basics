mod bpe;

use pyo3::{
    Bound, PyResult, pyfunction, pymodule,
    types::{PyModule, PyModuleMethods},
    wrap_pyfunction,
};
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

#[pymodule]
fn _bpe_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bpe_merge, m)?)?;
    Ok(())
}

#[gen_stub_pyfunction(
    module = "cs336_bpe_rs._bpe_rs",
    python = r#"
def bpe_merge(
    sections: list[tuple[bytes, int]],
    initial_vocab: list[bytes],
    vocab_size: int,
) -> tuple[list[bytes], list[tuple[bytes, bytes]]]: ...
"#
)]
#[pyfunction]
fn bpe_merge(
    sections: Vec<(Vec<u8>, u64)>,
    initial_vocab: Vec<Vec<u8>>,
    vocab_size: usize,
) -> PyResult<(Vec<Vec<u8>>, Vec<(Vec<u8>, Vec<u8>)>)> {
    Ok(bpe::bpe_merge(sections, initial_vocab, vocab_size)?)
}

define_stub_info_gatherer!(stub_info);
