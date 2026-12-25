//! Offline M2 and M2b experiments. All host policy stays in this example.
use micro_memora::{E5, Index};
use std::{collections::HashSet, env, path::Path, time::Instant};

#[derive(Clone, Debug)]
struct Card {
    id: String,
    question: &'static str,
    answer: &'static str,
    tag: &'static str,
}

fn cards(source: &'static str) -> Vec<Card> {
    source
        .lines()
        .filter_map(|line| {
            let mut f = line.split('\t');
            let (_, doc, question, answer) = (f.next()?, f.next()?, f.next()?, f.next()?);
            if answer.trim().is_empty() {
                return None;
            }
            // All blocks deliberately share a name.
            let id = format!("{doc}/q");
            Some(Card {
                id,
                question,
                answer,
                tag: "",
            })
        })
        .collect()
}

// Micro Trainer memora-client e2f9206, terms and rank (gate applied separately).
fn terms(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| {
            !matches!(
                *s,
                "" | "a"
                    | "an"
                    | "the"
                    | "is"
                    | "do"
                    | "does"
                    | "how"
                    | "what"
                    | "you"
                    | "would"
                    | "to"
                    | "me"
                    | "in"
                    | "on"
                    | "of"
                    | "and"
                    | "through"
                    | "walk"
                    | "for"
                    | "did"
                    | "why"
                    | "can"
                    | "i"
                    | "are"
                    | "with"
                    | "please"
                    | "explain"
                    | "describe"
            )
        })
        .map(|w| w.chars().take(4).collect())
        .collect()
}

#[derive(Clone, Debug)]
struct Hit<'a> {
    id: &'a str,
    score: f64,
    exact: bool,
    tagged: bool,
}

fn lexical<'a>(query: &str, tag: &str, docs: &'a [Card]) -> Vec<Hit<'a>> {
    let words = terms(query);
    let mut hits: Vec<_> = docs
        .iter()
        .map(|card| {
            let title = terms(card.question);
            let matches = words.intersection(&title).count();
            let overlap = 200 * matches / (words.len() + title.len()).max(1);
            Hit {
                id: &card.id,
                score: overlap as f64,
                exact: query.trim().eq_ignore_ascii_case(card.question.trim()),
                tagged: !tag.is_empty() && card.tag.eq_ignore_ascii_case(tag),
            }
        })
        .collect();
    hits.sort_by_key(|h| std::cmp::Reverse((h.exact, h.score as usize, h.tagged)));
    hits
}

fn ranked(hits: &mut [Hit]) {
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(b.id)));
}

fn display<'a>(hits: &[Hit<'a>], cut: f64) -> Vec<&'a str> {
    hits.iter()
        .take(3)
        .filter(|h| h.exact || h.score >= cut)
        .map(|h| h.id)
        .collect()
}

fn resolve<'a>(ids: &[&str], docs: &'a [Card]) -> Result<Vec<&'a Card>, &'static str> {
    let mut out = Vec::new();
    for id in ids {
        let card = docs.iter().find(|c| c.id == *id).ok_or("stale snapshot")?;
        if !out.iter().any(|c: &&Card| c.id == card.id) {
            out.push(card)
        }
    }
    Ok(out)
}

fn center(hits: &mut [Hit]) {
    let mean = hits.iter().map(|h| h.score).sum::<f64>() / hits.len() as f64;
    for hit in hits {
        hit.score -= mean;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let args: Vec<_> = env::args().collect();
    if args.len() != 4 {
        return Err("usage: evaluate RUNTIME MODEL dev|test|m2b-dev|m2b-test".into());
    }
    let mut methods = vec![("lex", 36.), ("vector", 0.80), ("hybrid", 0.80)];
    let source = if args[3].starts_with("m2b-") {
        methods.push(("centered", 0.09));
        include_str!("../evaluation/m2b/cards.tsv")
    } else {
        include_str!("../evaluation/cards.tsv")
    };
    let rows = match args[3].as_str() {
        "dev" => include_str!("../evaluation/dev.tsv"),
        "test" => include_str!("../evaluation/test.tsv"),
        "m2b-dev" => include_str!("../evaluation/m2b/dev.tsv"),
        "m2b-test" => include_str!("../evaluation/m2b/test.tsv"),
        _ => return Err("unknown split".into()),
    };
    let model = E5::load(Path::new(&args[1]), Path::new(&args[2]))?;
    eprintln!("load_ms={:.3}", start.elapsed().as_secs_f64() * 1000.);
    let build = Instant::now();
    let docs = cards(source);
    let texts: Vec<_> = docs
        .iter()
        .map(|c| format!("{} {}", c.question, c.answer))
        .collect();
    let inputs: Vec<_> = docs
        .iter()
        .zip(&texts)
        .map(|(c, t)| (c.id.as_str(), t.as_str()))
        .collect();
    let mut index = Index::build(model, &inputs)?;
    eprintln!("index_ms={:.3}", build.elapsed().as_secs_f64() * 1000.);
    println!("lang\tgroup\tgold\tquery\tmethod\traw\tscores\tshown\tsearch_us\tanswer_us");
    for line in std::iter::once("-\twarm\twarm up\tпрогрев").chain(rows.lines()) {
        let fields: Vec<_> = line.split('\t').collect();
        let group = fields[1];
        let gold = match group {
            "unrelated" | "missing" | "warm" => "-".to_string(),
            _ => format!("{}/q", fields[0]),
        };
        for (lang, q) in [("en", fields[2]), ("ru", fields[3])] {
            for &(method, cut) in &methods {
                let timer = Instant::now();
                let hits = if method == "lex" {
                    let mut hits = lexical(q, "", &docs);
                    hits.retain(|h| h.exact || h.score > 0.);
                    hits
                } else {
                    let mut hits: Vec<_> = index
                        .search(q, docs.len())?
                        .into_iter()
                        .map(|h| {
                            let id = h.id;
                            Hit {
                                id,
                                score: h.score,
                                exact: false,
                                tagged: false,
                            }
                        })
                        .collect();
                    if method == "hybrid" {
                        let titles = lexical(q, "", &docs);
                        for h in &mut hits {
                            h.score += 0.001 * titles.iter().find(|x| x.id == h.id).unwrap().score;
                        }
                        ranked(&mut hits);
                    } else if method == "centered" {
                        center(&mut hits);
                    }
                    hits
                };
                let shown = display(&hits, cut);
                let search = timer.elapsed().as_micros();
                let resolved = resolve(&shown, &docs)?;
                let first = std::hint::black_box(resolved.first().map(|c| c.answer));
                let elapsed = timer.elapsed().as_micros();
                if group == "warm" {
                    continue;
                }
                let raw = hits
                    .iter()
                    .take(3)
                    .map(|h| h.id)
                    .collect::<Vec<_>>()
                    .join(",");
                let scores = hits
                    .iter()
                    .take(3)
                    .map(|h| h.score.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let answer = if first.is_some() {
                    elapsed.to_string()
                } else {
                    "-".to_string()
                };
                println!(
                    "{lang}\t{group}\t{gold}\t{q}\t{method}\t{raw}\t{scores}\t{}\t{search}\t{answer}",
                    shown.join(",")
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relative_scores_use_even_the_tail() {
        let docs = cards(include_str!("../evaluation/m2b/cards.tsv"));
        assert_eq!(docs.len(), 19);
        let mut hits = lexical("", "", &docs);
        hits.truncate(4);
        for (h, score) in hits.iter_mut().zip([0.875, 0.75, 0.625, 0.25]) {
            h.score = score;
        }
        center(&mut hits);
        assert_eq!(
            hits.iter().map(|h| h.score).collect::<Vec<_>>(),
            [0.25, 0.125, 0., -0.375]
        );
        assert_eq!(display(&hits, 0.125), ["stack/q", "deque/q"]);
    }

    #[test]
    fn host() {
        let mut docs = cards(include_str!("../evaluation/cards.tsv"));
        assert_eq!(docs.len(), 19);
        assert!(!docs.iter().any(|c| c.id == "blank/q"));
        assert!(resolve(&["stale/q"], &docs).is_err());
        let ids: Vec<_> = docs.iter().take(3).map(|c| c.id.as_str()).collect();
        assert_eq!(resolve(&ids, &docs).unwrap().len(), 3);
        assert_eq!(resolve(&[ids[0], ids[0]], &docs).unwrap().len(), 1);
        docs[1].tag = "team";
        let hits = lexical("Why use a connection pool?", "team", &docs);
        assert_eq!(hits[0].id, "pool/q");
        assert!(hits[1].tagged);
        docs[0].question = "Connection pool";
        assert_eq!(display(&lexical("pool", "", &docs), 36.)[0], "pool/q");
        assert_eq!(display(&lexical("pool", "team", &docs), 36.)[0], "thread/q");
        assert_eq!(
            display(&lexical("covering index", "", &docs), 36.),
            ["size/q"]
        );
        assert!(display(&lexical("zebra", "", &docs), 36.).is_empty());
    }
}
