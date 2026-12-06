use anyhow::Result;

pub fn bpe_merge(
    sections: Vec<(Vec<u8>, u64)>,
    initial_vocab: Vec<Vec<u8>>,
    vocab_size: usize,
) -> Result<(Vec<Vec<u8>>, Vec<(Vec<u8>, Vec<u8>)>)> {
    todo!()
}
