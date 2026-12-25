use micro_memora::{E5, Error, Index};
use std::path::PathBuf;

#[test]
#[ignore = "requires local E5 files and a trusted ONNX Runtime"]
fn rejects_long_documents_and_queries_without_truncating() {
    let runtime = PathBuf::from(std::env::var_os("ORT_LIBRARY").expect("set ORT_LIBRARY"));
    let model = PathBuf::from(std::env::var_os("E5_DIR").expect("set E5_DIR"));
    let load = || E5::load(&runtime, &model).unwrap();
    let long = "word ".repeat(2000);
    let Err(Error::Indexing { id, source }) = Index::build(load(), &[("long", &long)]) else {
        panic!("expected an indexing error");
    };
    assert_eq!(id, "long");
    assert!(matches!(*source, Error::TooLong(n) if n > 512));

    let mut index = Index::build(load(), &[("short", "A short document.")]).unwrap();
    assert!(matches!(index.search(&long, 1), Err(Error::TooLong(n)) if n > 512));
    assert_eq!(index.search("short", 1).unwrap()[0].id, "short");
}
