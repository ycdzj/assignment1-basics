use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

#[gen_stub_pyclass]
#[pyclass(module = "cs336_bpe_rs._bpe_rs")]
pub struct BpeTokenizer {
    vocab: Vec<Vec<u8>>,
    token_to_id: HashMap<Vec<u8>, u32>,
    merge_ranks: HashMap<(u32, u32), u32>,
    special_tokens: Vec<String>,
}

#[gen_stub_pymethods]
#[pymethods]
impl BpeTokenizer {
    #[new]
    #[pyo3(signature = (vocab, merges, special_tokens=None))]
    fn new(
        vocab: HashMap<usize, Vec<u8>>,
        merges: Vec<(Vec<u8>, Vec<u8>)>,
        special_tokens: Option<Vec<String>>,
    ) -> PyResult<Self> {
        todo!()
    }

    fn encode(&self, text: &str) -> PyResult<Vec<u32>> {
        todo!()
    }

    fn decode(&self, ids: Vec<u32>) -> PyResult<String> {
        todo!()
    }

    fn encode_iterable(
        &self,
        py: Python<'_>,
        iterable: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        todo!()
    }
}
