//! The PaddleOCR line model on our runner, against ONNX Runtime 1.32.

use std::path::Path;

use tesseract_recognizer::onnx::{OnnxError, OnnxModel, Tensor};

fn model_bytes() -> Vec<u8> {
    let model = "../../corpus/model/latin_ppocrv5_rec.onnx";
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(model)).expect("the committed model")
}

/// Strokes and bars, 64 pixels wide.
fn strokes() -> Tensor {
    let ink = |i: usize| {
        let (x, y) = (i % 64 % 16, i / 64 % 48);
        ((8..40).contains(&y) && (4..7).contains(&x)) || ((22..26).contains(&y) && x < 12)
    };
    Tensor {
        shape: vec![1, 3, 48, 64],
        data: (0..3 * 48 * 64)
            .map(|i| if ink(i) { -1.0 } else { 1.0 })
            .collect(),
    }
}

/// Class and certainty per step, as ONNX Runtime gives them. Disable: leave
/// out the mean in the normalization.
#[test]
fn the_model_answers_as_in_onnx_runtime() {
    let model = OnnxModel::from_bytes(&model_bytes()).expect("loads");
    let out = model.run(strokes()).expect("runs");
    assert_eq!(out.shape, [1, 8, 838]);
    let want = [
        (56, 0.32035),
        (0, 0.98587),
        (0, 0.39711),
        (0, 0.99019),
        (0, 0.85242),
        (0, 0.83406),
        (0, 0.98709),
        (473, 0.37957),
    ];
    for (row, (class, p)) in out.data.as_chunks::<838>().0.iter().zip(want) {
        let best = (0..838).max_by(|&a, &b| row[a].total_cmp(&row[b]));
        assert_eq!(best, Some(class));
        assert!((row[class] - p).abs() < 1e-3, "{} for {p}", row[class]);
    }
}

/// A damaged file or an input of another shape is an error, not a panic.
#[test]
fn a_damaged_file_is_refused() {
    let bytes = model_bytes();
    for cut in [0, 1, 2, 100, 5_000, bytes.len() / 2, bytes.len() - 1] {
        let part = OnnxModel::from_bytes(&bytes[..cut]);
        assert!(part.is_err(), "cut at {cut}");
    }
    let model = OnnxModel::from_bytes(&bytes).expect("loads");
    let run = |shape: Vec<usize>, n| {
        let data = vec![0.0; n];
        model.run(Tensor { shape, data })
    };
    let short = run(vec![1, 3, 48, 64], 7);
    assert!(matches!(short, Err(OnnxError::Shape(_))));
    assert!(run(vec![1, 1, 48, 64], 48 * 64).is_err());
    assert!(run(vec![1, 3, 48, 0], 0).is_err());
}

/// An operation the runner lacks is named when the model is loaded.
#[test]
fn an_unknown_operation_is_named() {
    let mut bytes = model_bytes();
    let places: Vec<usize> = (0..bytes.len() - 7)
        .filter(|&i| bytes[i..].starts_with(b"Softmax"))
        .collect();
    for at in places {
        bytes[at..at + 7].copy_from_slice(b"Softest");
    }
    let error = OnnxModel::from_bytes(&bytes).expect_err("unknown");
    assert!(error.to_string().contains("Softest"), "{error}");
}
