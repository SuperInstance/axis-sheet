use axis_sheet::{certify_tensor, draw_sheet, SheetError, SheetInput, COLOR_MAP, MISSING_RGB};

fn ramp(rows: usize, cols: usize) -> Vec<f64> {
    (0..rows * cols).map(|i| i as f64).collect()
}

fn ppm_header_len(ppm: &[u8]) -> usize {
    // Header is ASCII through the third newline.
    let mut seen = 0;
    for (i, b) in ppm.iter().enumerate() {
        if *b == b'\n' {
            seen += 1;
            if seen == 3 {
                return i + 1;
            }
        }
    }
    panic!("PPM header missing");
}

fn pixel(ppm: &[u8], rows: usize, cols: usize, row: usize, col: usize) -> [u8; 3] {
    assert!(row < rows && col < cols);
    let start = ppm_header_len(ppm) + (row * cols + col) * 3;
    [ppm[start], ppm[start + 1], ppm[start + 2]]
}

#[test]
fn rank100_example_depth_range_is_eight_by_eight() {
    let input = SheetInput::new("depth", "range", vec![8, 8], ramp(8, 8));
    let view = draw_sheet(&input).expect("depth x range");
    assert_eq!(view.row_axis, "depth");
    assert_eq!(view.col_axis, "range");
    assert_eq!(view.shape, [8, 8]);
    assert!(!view.dense_rank100_materialized);
    assert_eq!(view.color_map, COLOR_MAP);
    assert_eq!(view.vmin, 0.0);
    assert_eq!(view.vmax, 63.0);
    let header = std::str::from_utf8(&view.ppm[..ppm_header_len(&view.ppm)]).unwrap();
    assert_eq!(header, "P6\n8 8\n255\n");
    assert_eq!(pixel(&view.ppm, 8, 8, 0, 0), [0, 0, 255]);
    assert_eq!(pixel(&view.ppm, 8, 8, 7, 7), [255, 0, 0]);
}

#[test]
fn rank100_example_heading_speed_is_eight_by_ten() {
    let input = SheetInput::new("heading", "speed", vec![8, 10], ramp(8, 10));
    let view = draw_sheet(&input).expect("heading x speed");
    assert_eq!(view.shape, [8, 10]);
    assert_eq!(view.vmax, 79.0);
    assert!(!view.dense_rank100_materialized);
    let header = std::str::from_utf8(&view.ppm[..ppm_header_len(&view.ppm)]).unwrap();
    assert_eq!(header, "P6\n10 8\n255\n");
    assert!(view.csv.starts_with("heading/speed,0,1,2,3,4,5,6,7,8,9\n"));
    let lines: Vec<&str> = view.csv.lines().collect();
    assert_eq!(lines.len(), 9);
    assert_eq!(lines[1].split(',').count(), 11);
}

#[test]
fn caller_may_swap_which_axis_is_rows() {
    let cells = ramp(8, 10);
    let heading_rows = SheetInput::new("heading", "speed", vec![8, 10], cells.clone());
    let speed_rows = SheetInput::new("speed", "heading", vec![10, 8], {
        // Transpose the same 8x10 field so the picture follows the new assignment.
        let mut out = vec![0.0; 80];
        for r in 0..8 {
            for c in 0..10 {
                out[c * 8 + r] = cells[r * 10 + c];
            }
        }
        out
    });
    let a = draw_sheet(&heading_rows).unwrap();
    let b = draw_sheet(&speed_rows).unwrap();
    assert_eq!(a.shape, [8, 10]);
    assert_eq!(b.shape, [10, 8]);
    assert_eq!(a.row_axis, "heading");
    assert_eq!(b.row_axis, "speed");
    assert_eq!(pixel(&a.ppm, 8, 10, 0, 1), pixel(&b.ppm, 10, 8, 1, 0));
    assert_eq!(a.vmin, b.vmin);
    assert_eq!(a.vmax, b.vmax);
}

#[test]
fn rank_one_slice_is_refused() {
    let input = SheetInput::new("depth", "range", vec![64], ramp(8, 8));
    assert_eq!(draw_sheet(&input), Err(SheetError::WrongRank { rank: 1 }));
}

#[test]
fn rank_three_slice_is_refused() {
    let input = SheetInput::new("depth", "range", vec![8, 8, 8], ramp(8, 8));
    assert_eq!(draw_sheet(&input), Err(SheetError::WrongRank { rank: 3 }));
}

#[test]
fn rank_one_hundred_shape_is_refused() {
    let input = SheetInput::new("depth", "range", vec![8; 100], vec![1.0]);
    assert_eq!(draw_sheet(&input), Err(SheetError::WrongRank { rank: 100 }));
}

#[test]
fn duplicate_heading_heading_is_refused() {
    let input = SheetInput::new("heading", "heading", vec![8, 8], ramp(8, 8));
    assert_eq!(
        draw_sheet(&input),
        Err(SheetError::DuplicateAxis {
            name: "heading".to_string()
        })
    );
}

#[test]
fn empty_zero_by_ten_is_refused() {
    let input = SheetInput::new("heading", "speed", vec![0, 10], vec![]);
    assert_eq!(
        draw_sheet(&input),
        Err(SheetError::EmptyShape { rows: 0, cols: 10 })
    );
}

#[test]
fn missing_one_cell_is_refused() {
    let mut cells = ramp(8, 8);
    cells.pop();
    let input = SheetInput::new("depth", "range", vec![8, 8], cells);
    assert_eq!(
        draw_sheet(&input),
        Err(SheetError::CellCountMismatch {
            expected: 64,
            actual: 63
        })
    );
}

#[test]
fn csv_header_uses_column_labels_when_present() {
    let input = SheetInput::new("heading", "speed", vec![2, 3], ramp(2, 3)).with_labels(
        vec!["h0".into(), "h1".into()],
        vec!["slow".into(), "mid".into(), "fast".into()],
    );
    let view = draw_sheet(&input).unwrap();
    assert_eq!(
        view.csv,
        "heading/speed,slow,mid,fast\nh0,0,1,2\nh1,3,4,5\n"
    );
}

#[test]
fn comma_in_a_label_is_quoted() {
    let input = SheetInput::new("depth", "range", vec![1, 2], vec![1.0, 2.0])
        .with_labels(vec!["near,shore".into()], vec!["a".into(), "b,c".into()]);
    let view = draw_sheet(&input).unwrap();
    assert_eq!(view.csv, "depth/range,a,\"b,c\"\n\"near,shore\",1,2\n");
}

#[test]
fn nan_cell_is_gray_and_skipped_for_range() {
    let input = SheetInput::new("depth", "range", vec![1, 3], vec![0.0, f64::NAN, 10.0]);
    let view = draw_sheet(&input).unwrap();
    assert_eq!(view.vmin, 0.0);
    assert_eq!(view.vmax, 10.0);
    assert_eq!(pixel(&view.ppm, 1, 3, 0, 1), MISSING_RGB);
    assert!(view.csv.contains(",nan,"));
}

#[test]
fn negative_values_set_vmin() {
    let input = SheetInput::new("depth", "range", vec![1, 2], vec![-5.0, 5.0]);
    let view = draw_sheet(&input).unwrap();
    assert_eq!(view.vmin, -5.0);
    assert_eq!(view.vmax, 5.0);
    assert_eq!(pixel(&view.ppm, 1, 2, 0, 0), [0, 0, 255]);
    assert_eq!(pixel(&view.ppm, 1, 2, 0, 1), [255, 0, 0]);
}

#[test]
fn one_by_one_sheet_draws() {
    let input = SheetInput::new("depth", "range", vec![1, 1], vec![42.0]);
    let view = draw_sheet(&input).unwrap();
    assert_eq!(view.shape, [1, 1]);
    assert_eq!(view.vmin, 42.0);
    assert_eq!(view.vmax, 42.0);
    assert_eq!(pixel(&view.ppm, 1, 1, 0, 0), [255, 255, 255]);
    assert_eq!(view.csv, "depth/range,0\n0,42\n");
}

#[test]
fn pretty_sheet_is_not_a_proof() {
    let input = SheetInput::new("depth", "range", vec![8, 8], ramp(8, 8));
    let view = draw_sheet(&input).unwrap();
    assert!(!view.dense_rank100_materialized);
    assert_eq!(certify_tensor(&view), Err(SheetError::PrettyViewAsProof));
}

#[test]
fn refused_call_returns_no_view() {
    let input = SheetInput::new("depth", "depth", vec![2, 2], ramp(2, 2));
    match draw_sheet(&input) {
        Ok(_) => panic!("duplicate axes must refuse"),
        Err(SheetError::DuplicateAxis { name }) => assert_eq!(name, "depth"),
        Err(other) => panic!("unexpected {other:?}"),
    }
}
