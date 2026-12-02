//! Dump `xy_cut`'s leaves for one page (left, top, width, height), in reading
//! order. Diagnosis only.
//!
//! ```text
//! cargo run --release -p tesseract-ocr --example xy_leaf_dump -- page.pgm
//! ```
use tesseract_ocr::xy_cut::{xy_cut, XyCutParams};

fn main() {
    let path = std::env::args().nth(1).expect("PGM path");
    let (grey, w, h) = tesseract_ocr::parse_pgm(&std::fs::read(path).unwrap()).expect("P5 PGM");
    let leaves = xy_cut(&grey, w, h, &XyCutParams::default());
    println!("page {w}x{h}: {} leaves", leaves.len());
    match tesseract_ocr::grid_raster::detect_column_raster(&leaves) {
        Some(r) => {
            let split = tesseract_ocr::grid_raster::split_nonconforming(&leaves, &r);
            println!(
                "column raster detected: {r:?}; after split: {} blocks",
                split.len()
            );
        }
        None => println!("no column raster"),
    }
    for r in &leaves {
        println!("{:5} {:5} {:5}x{:<5}", r.left, r.top, r.width(), r.height());
    }
}
