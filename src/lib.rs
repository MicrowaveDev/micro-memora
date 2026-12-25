//! Exact cosine retrieval over one local multilingual E5 collection.

use ort::{session::Session, value::Tensor};
use std::{collections::HashSet, path::Path};
use tokenizers::Tokenizer;

const DIM: usize = 384;
type Vector = [f64; DIM];
pub const MAX_K: usize = 100;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("blank document ID at position {0}")]
    BlankId(usize),
    #[error("duplicate document ID: {0}")]
    Duplicate(String),
    #[error("blank text for document {0}")]
    BlankText(String),
    #[error("blank query")]
    BlankQuery,
    #[error("k must be in 1..={MAX_K}")]
    InvalidLimit,
    #[error("E5 input has {0} tokens including prefix and special tokens, maximum is 512")]
    TooLong(usize),
    #[error("model error: {0}")]
    Model(String),
    #[error("indexing document {id}: {source}")]
    Indexing { id: String, source: Box<Error> },
}

fn model(e: impl std::fmt::Display) -> Error {
    Error::Model(e.to_string())
}

pub struct E5 {
    tokenizer: Tokenizer,
    session: Session,
}

impl E5 {
    /// Use a trusted local runtime library and the pinned model directory.
    /// ONNX Runtime is process-global. The first loaded runtime remains active.
    pub fn load(runtime: &Path, directory: &Path) -> Result<Self, Error> {
        let runtime = runtime.canonicalize().map_err(model)?;
        let mut tokenizer =
            Tokenizer::from_file(directory.join("tokenizer.json")).map_err(model)?;
        tokenizer.with_truncation(None).map_err(model)?;
        ort::init_from(runtime).map_err(model)?.commit();
        let session = Session::builder()
            .map_err(model)?
            .with_intra_threads(2)
            .map_err(model)?
            .commit_from_file(directory.join("onnx/model_quantized.onnx"))
            .map_err(model)?;
        Ok(Self { tokenizer, session })
    }

    fn encode(&mut self, input: String) -> Result<Vector, Error> {
        let tokens = self.tokenizer.encode(input, true).map_err(model)?;
        let n = tokens.len();
        if n == 0 {
            return Err(model("empty token sequence"));
        }
        if n > 512 {
            return Err(Error::TooLong(n));
        }
        let tensor = |values: &[u32]| {
            Tensor::from_array((
                [1, n],
                values.iter().copied().map(i64::from).collect::<Vec<_>>(),
            ))
            .map_err(model)
        };
        let mask = tokens.get_attention_mask();
        let output = self
            .session
            .run(ort::inputs![
                "input_ids" => tensor(tokens.get_ids())?,
                "attention_mask" => tensor(mask)?,
                "token_type_ids" => tensor(tokens.get_type_ids())?
            ])
            .map_err(model)?;
        let (shape, data) = output
            .get("last_hidden_state")
            .ok_or_else(|| model("missing last_hidden_state"))?
            .try_extract_tensor::<f32>()
            .map_err(model)?;
        if **shape != [1, n as i64, DIM as i64] {
            return Err(model(format!("unexpected output shape {shape:?}")));
        }
        pool(data, mask)
    }
}

fn pool(data: &[f32], mask: &[u32]) -> Result<Vector, Error> {
    let mut v = [0.; DIM];
    let mut count = 0;
    for (row, &active) in data.as_chunks::<DIM>().0.iter().zip(mask) {
        if active == 0 {
            continue;
        }
        count += 1;
        for (sum, &x) in v.iter_mut().zip(row) {
            *sum += f64::from(x);
        }
    }
    if count == 0 {
        return Err(model("empty attention mask"));
    }
    for x in &mut v {
        *x /= f64::from(count);
    }
    let norm = dot(&v, &v).sqrt();
    if !norm.is_finite() || norm == 0. {
        return Err(model("invalid embedding norm"));
    }
    for x in &mut v {
        *x /= norm;
    }
    Ok(v)
}

fn dot(a: &Vector, b: &Vector) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Debug)]
pub struct Hit<'a> {
    pub id: &'a str,
    pub score: f64,
}

pub struct Index {
    encoder: E5,
    entries: Vec<(String, Vector)>,
}

impl Index {
    /// Encode each (opaque ID, searchable text) once. No original text is retained.
    pub fn build(mut encoder: E5, documents: &[(&str, &str)]) -> Result<Self, Error> {
        let entries = build_entries(documents, |s| encoder.encode(s))?;
        Ok(Self { encoder, entries })
    }

    /// Return up to k hits by descending similarity, breaking ties by ascending ID.
    pub fn search(&mut self, query: &str, k: usize) -> Result<Vec<Hit<'_>>, Error> {
        search(&self.entries, query, k, |s| self.encoder.encode(s))
    }
}

fn build_entries(
    documents: &[(&str, &str)],
    mut encode: impl FnMut(String) -> Result<Vector, Error>,
) -> Result<Vec<(String, Vector)>, Error> {
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    for (i, &(id, text)) in documents.iter().enumerate() {
        if id.trim().is_empty() {
            return Err(Error::BlankId(i));
        }
        if !seen.insert(id) {
            return Err(Error::Duplicate(id.into()));
        }
        if text.trim().is_empty() {
            return Err(Error::BlankText(id.into()));
        }
        let vector = encode(format!("passage: {text}")).map_err(|source| Error::Indexing {
            id: id.into(),
            source: Box::new(source),
        })?;
        entries.push((id.into(), vector));
    }
    Ok(entries)
}

fn search<'a>(
    entries: &'a [(String, Vector)],
    query: &str,
    k: usize,
    encode: impl FnOnce(String) -> Result<Vector, Error>,
) -> Result<Vec<Hit<'a>>, Error> {
    if query.trim().is_empty() {
        return Err(Error::BlankQuery);
    }
    if !(1..=MAX_K).contains(&k) {
        return Err(Error::InvalidLimit);
    }
    if entries.is_empty() {
        return Ok(vec![]);
    }
    let q = encode(format!("query: {query}"))?;
    let mut hits: Vec<_> = entries
        .iter()
        .map(|(id, v)| Hit {
            id,
            score: dot(&q, v),
        })
        .collect();
    hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(b.id)));
    hits.truncate(k);
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(_: String) -> Result<Vector, Error> {
        let mut v = [0.; DIM];
        v[0] = 1.;
        Ok(v)
    }

    #[test]
    fn rejects_invalid_documents() {
        assert!(matches!(
            build_entries(&[(" ", "text")], unit),
            Err(Error::BlankId(0))
        ));
        assert!(matches!(
            build_entries(&[("a", "\n")], unit),
            Err(Error::BlankText(_))
        ));
        assert!(matches!(
            build_entries(&[("a", "1"), ("a", "2")], unit),
            Err(Error::Duplicate(_))
        ));
    }

    #[test]
    fn validates_even_on_empty_collection() {
        let empty = build_entries(&[], unit).unwrap();
        assert!(search(&empty, "q", 3, |_| panic!()).unwrap().is_empty());
        assert!(matches!(
            search(&empty, "\t", 1, unit),
            Err(Error::BlankQuery)
        ));
        for k in [0, MAX_K + 1] {
            assert!(matches!(
                search(&empty, "q", k, unit),
                Err(Error::InvalidLimit)
            ))
        }
    }

    #[test]
    fn breaks_ties_by_id_and_reuses_entries() {
        let mut calls = 0;
        let entries = build_entries(&[("z", "same"), ("a", "other"), ("b", "same")], |s| {
            calls += 1;
            let mut v = unit(String::new())?;
            match s.as_str() {
                "passage: other" => v[0] = -1.,
                "passage: same" => (),
                _ => panic!(),
            }
            Ok(v)
        })
        .unwrap();
        assert_eq!(calls, 3);
        let all = search(&entries, "вопрос", MAX_K, |s| {
            assert_eq!(s, "query: вопрос");
            unit(s)
        })
        .unwrap();
        assert_eq!(
            all.iter().map(|h| (h.id, h.score)).collect::<Vec<_>>(),
            [("b", 1.), ("z", 1.), ("a", -1.)]
        );
        let first = search(&entries, "q", 1, unit).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].id, "b");
    }

    #[test]
    fn propagates_failures() {
        assert!(matches!(
            E5::load(Path::new(""), Path::new("")),
            Err(Error::Model(_))
        ));
        assert!(
            matches!(build_entries(&[("a","x")],|_|Err(model("fail"))),Err(Error::Indexing{id,..}) if id=="a")
        );
        let entries = build_entries(&[("a", "x")], unit).unwrap();
        assert!(matches!(
            search(&entries, "q", 1, |_| Err(model("fail"))),
            Err(Error::Model(_))
        ));
    }

    #[test]
    fn masked_mean_is_normalized_and_checked() {
        let mut data = [0.; DIM * 3];
        data[0] = 3.;
        data[DIM] = 99.;
        data[DIM * 2 + 1] = 4.;
        let v = pool(&data, &[1, 0, 1]).unwrap();
        assert_eq!(&v[..2], &[0.6, 0.8]);
        assert!(pool(&data, &[0, 0, 0]).is_err());
        for x in [0., f32::NAN, f32::INFINITY] {
            assert!(pool(&[x; DIM], &[1]).is_err())
        }
    }
}
