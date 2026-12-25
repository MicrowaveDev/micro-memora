//! Replay the pinned synthetic Micro Trainer probe, without its display cutoff.
use micro_memora::{E5, Index};
use std::{env, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: probe RUNTIME_LIBRARY MODEL_DIRECTORY".into());
    }
    let encoder = E5::load(Path::new(&args[1]), Path::new(&args[2]))?;
    let cards: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../fixtures/cards.json"))?;
    assert_eq!(cards.len(), 52);
    let mut docs = vec![];
    for card in &cards {
        let field = |key: &str| card[key].as_str().expect("missing card field");
        if !field("answer").trim().is_empty() {
            docs.push((
                format!("{}/{}", field("documentKey"), field("blockKey")),
                format!("{} {}", field("question"), field("answer")),
            ));
        }
    }
    assert_eq!(docs.len(), 51);
    let inputs: Vec<_> = docs
        .iter()
        .map(|(id, text)| (id.as_str(), text.as_str()))
        .collect();
    let mut index = Index::build(encoder, &inputs)?;
    let mut drift = false;
    println!("split\tgroup\tquery\tgold\tids\tvectorRaw\tscore\tvectorMax\tabsDelta");
    for (split, cases, count) in [
        ("dev", include_str!("../fixtures/dev.tsv"), 20),
        ("test", include_str!("../fixtures/test.tsv"), 36),
    ] {
        let reference: Vec<_> = include_str!("../fixtures/results.txt")
            .lines()
            .filter(|l| l.split('\t').next() == Some(split))
            .collect();
        assert_eq!(reference.len(), count);
        assert_eq!(cases.lines().count(), count);
        let (mut top1, mut top3, mut negatives, mut changed, mut max_delta) = (0, 0, 0, 0, 0_f64);
        for (case, row) in cases.lines().zip(reference) {
            let fields: Vec<_> = row.split('\t').collect();
            let (group, query, gold) = (fields[1], fields[2], fields[3]);
            assert_eq!(case, format!("{group}\t{gold}\t{query}"));
            let hits = index.search(query, 3)?;
            let ids: Vec<_> = hits.iter().map(|h| h.id).collect();
            let score = hits[0].score;
            let expected = fields[7].parse::<f64>()?;
            let delta = (score - expected).abs();
            let raw = fields[9];
            let ranked = ids.join(",");
            println!(
                "{split}\t{group}\t{query}\t{gold}\t{ranked}\t{raw}\t{score:.9}\t{expected:.5}\t{delta:.9}"
            );
            changed += usize::from(ranked != raw);
            max_delta = max_delta.max(delta);
            negatives += usize::from(gold == "-" && !ids.is_empty());
            top1 += usize::from(ids[0] == gold);
            top3 += usize::from(ids.contains(&gold));
        }
        eprintln!(
            "{split} n={count} top1={top1} top3={top3} negative_hits={negatives} changed_lists={changed} max_delta={max_delta:.9}"
        );
        drift |= changed != 0 || max_delta > 1e-5;
    }
    if drift {
        return Err("ranking or score drift vs pinned probe".into());
    }
    Ok(())
}
