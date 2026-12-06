use std::collections::{BTreeSet, HashMap};

use anyhow::Result;

struct Section {
    bytes: Vec<u8>,
    splits: Vec<bool>,
    count: usize,
}

impl Section {
    fn new(bytes: Vec<u8>, count: usize) -> Self {
        let splits = vec![true; bytes.len() - 1];
        Self {
            bytes,
            splits,
            count,
        }
    }

    fn find_boundary(&self, idx: usize) -> (usize, usize) {
        let mut left_idx = idx;
        while left_idx > 0 && !self.splits[left_idx - 1] {
            left_idx -= 1;
        }
        let mut right_idx = idx;
        while right_idx < self.splits.len() && !self.splits[right_idx] {
            right_idx += 1;
        }
        (left_idx, right_idx + 1)
    }

    fn is_valid(&self, left_idx: usize, right_idx: usize) -> bool {
        if left_idx > 0 && !self.splits[left_idx - 1] {
            return false;
        }
        if right_idx - 1 < self.splits.len() && !self.splits[right_idx - 1] {
            return false;
        }
        return true;
    }
}

struct PairSet {
    pairs: BTreeSet<(usize, Vec<u8>, Vec<u8>)>,
    indicies: HashMap<(Vec<u8>, Vec<u8>), (usize, BTreeSet<(usize, usize)>)>,
}

impl PairSet {
    fn new() -> Self {
        Self {
            pairs: BTreeSet::new(),
            indicies: HashMap::new(),
        }
    }

    fn insert(
        &mut self,
        left: Vec<u8>,
        right: Vec<u8>,
        section_idx: usize,
        byte_idx: usize,
        weight: usize,
    ) {
        let total_weight = self
            .indicies
            .entry((left.clone(), right.clone()))
            .and_modify(|(total_weight, indicies)| {
                *total_weight += weight;
                indicies.insert((section_idx, byte_idx));
            })
            .or_insert_with(|| {
                let mut indicies = BTreeSet::new();
                indicies.insert((section_idx, byte_idx));
                (weight, indicies)
            })
            .0;
        self.pairs.remove(&(
            total_weight - weight,
            left.clone(),
            right.clone(),
        ));
        self.pairs.insert((total_weight, left, right));
    }

    fn remove(
        &mut self,
        left: Vec<u8>,
        right: Vec<u8>,
        section_idx: usize,
        byte_idx: usize,
        weight: usize,
    ) {
        let (total_weight, indicies) =
            match self.indicies.get_mut(&(left.clone(), right.clone())) {
                Some(v) => v,
                None => return,
            };
        self.pairs
            .remove(&(*total_weight, left.clone(), right.clone()));
        *total_weight -= weight;
        self.pairs
            .insert((*total_weight, left.clone(), right.clone()));
        indicies.remove(&(section_idx, byte_idx));
    }

    fn pop(&mut self) -> Option<(Vec<u8>, Vec<u8>, BTreeSet<(usize, usize)>)> {
        let (_, left, right) = self.pairs.pop_last()?;
        let (_, indicies) = self
            .indicies
            .remove(&(left.clone(), right.clone()))
            .unwrap();
        Some((left, right, indicies))
    }
}

pub fn merge(
    sections: Vec<(Vec<u8>, u64)>,
    vocab_size: usize,
) -> Result<(Vec<Vec<u8>>, Vec<(Vec<u8>, Vec<u8>)>)> {
    let mut sections: Vec<Section> = sections
        .into_iter()
        .map(|(bytes, count)| Section::new(bytes, count as usize))
        .collect();

    let mut pairs = PairSet::new();
    for (section_idx, section) in sections.iter().enumerate() {
        for byte_idx in 1..section.bytes.len() {
            pairs.insert(
                vec![section.bytes[byte_idx - 1]],
                vec![section.bytes[byte_idx]],
                section_idx,
                byte_idx - 1,
                section.count,
            );
        }
    }

    let mut vocabs: Vec<Vec<u8>> = (0..256).map(|v| vec![v as u8]).collect();
    let mut merges: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    while vocabs.len() < vocab_size {
        let (left, right, indicies) = match pairs.pop() {
            Some(v) => v,
            None => break,
        };
        let merged: Vec<u8> =
            left.iter().chain(right.iter()).cloned().collect();
        vocabs.push(merged.clone());
        merges.push((left.clone(), right.clone()));
        for (section_idx, byte_idx) in indicies {
            let section = &mut sections[section_idx];
            let mid_idx = byte_idx + left.len();
            if !section.is_valid(byte_idx, mid_idx) {
                continue;
            }
            if !section.is_valid(mid_idx, mid_idx + right.len()) {
                continue;
            }
            if byte_idx > 0 {
                let (left_idx, right_idx) = section.find_boundary(byte_idx - 1);
                let pre = section.bytes[left_idx..right_idx].to_vec();
                pairs.remove(
                    pre.clone(),
                    left.clone(),
                    section_idx,
                    left_idx,
                    section.count,
                );
                pairs.insert(
                    pre,
                    merged.clone(),
                    section_idx,
                    left_idx,
                    section.count,
                );
            }
            if mid_idx + right.len() < section.bytes.len() {
                let (left_idx, right_idx) =
                    section.find_boundary(mid_idx + right.len());
                let after = section.bytes[left_idx..right_idx].to_vec();
                pairs.remove(
                    right.clone(),
                    after.clone(),
                    section_idx,
                    mid_idx,
                    section.count,
                );
                pairs.insert(
                    merged.clone(),
                    after,
                    section_idx,
                    byte_idx,
                    section.count,
                );
            }
            section.splits[mid_idx - 1] = false;
        }
    }
    Ok((vocabs, merges))
}
