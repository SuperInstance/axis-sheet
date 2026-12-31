use crate::error::SheetError;

/// Already-materialized 2-axis slice. This crate owns the record.
///
/// `shape` must be rank 2: `[rows, cols]`. `cells` are row-major `f64`
/// values. The last axis, columns, varies fastest.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetInput {
    pub row_axis: String,
    pub col_axis: String,
    pub shape: Vec<usize>,
    pub cells: Vec<f64>,
    pub row_labels: Option<Vec<String>>,
    pub col_labels: Option<Vec<String>>,
}

impl SheetInput {
    pub fn new(
        row_axis: impl Into<String>,
        col_axis: impl Into<String>,
        shape: Vec<usize>,
        cells: Vec<f64>,
    ) -> Self {
        Self {
            row_axis: row_axis.into(),
            col_axis: col_axis.into(),
            shape,
            cells,
            row_labels: None,
            col_labels: None,
        }
    }

    pub fn with_labels(mut self, row_labels: Vec<String>, col_labels: Vec<String>) -> Self {
        self.row_labels = Some(row_labels);
        self.col_labels = Some(col_labels);
        self
    }
}

/// Success record. This is a picture of one slice, not a proof of the tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetView {
    pub row_axis: String,
    pub col_axis: String,
    pub shape: [usize; 2],
    pub vmin: f64,
    pub vmax: f64,
    pub dense_rank100_materialized: bool,
    pub color_map: &'static str,
    pub ppm: Vec<u8>,
    pub csv: String,
}

/// Color map name written into the view record.
pub const COLOR_MAP: &str = "blue-white-red";

/// Missing or non-finite cells are drawn gray. Finite cells use the color map.
pub const MISSING_RGB: [u8; 3] = [128, 128, 128];

/// Draw a spreadsheet CSV and a PPM heatmap from an already materialized slice.
///
/// The caller names which axis is rows and which axis is columns. This crate
/// does not pick axes, does not materialize a rank-100 tensor, and does not
/// prove the tensor. `dense_rank100_materialized` is always `false`.
pub fn draw_sheet(input: &SheetInput) -> Result<SheetView, SheetError> {
    let (rows, cols) = validate(input)?;
    let (vmin, vmax) = finite_range(&input.cells);
    let csv = emit_csv(input, rows, cols);
    let ppm = emit_ppm(&input.cells, rows, cols, vmin, vmax);
    Ok(SheetView {
        row_axis: input.row_axis.clone(),
        col_axis: input.col_axis.clone(),
        shape: [rows, cols],
        vmin,
        vmax,
        dense_rank100_materialized: false,
        color_map: COLOR_MAP,
        ppm,
        csv,
    })
}

/// A sheet is a picture of one slice. It is not a proof of the tensor.
pub fn certify_tensor(_view: &SheetView) -> Result<(), SheetError> {
    Err(SheetError::PrettyViewAsProof)
}

fn validate(input: &SheetInput) -> Result<(usize, usize), SheetError> {
    if input.row_axis.is_empty() {
        return Err(SheetError::EmptyAxisName { which: "row" });
    }
    if input.col_axis.is_empty() {
        return Err(SheetError::EmptyAxisName { which: "column" });
    }
    if input.row_axis == input.col_axis {
        return Err(SheetError::DuplicateAxis {
            name: input.row_axis.clone(),
        });
    }
    if input.shape.len() != 2 {
        return Err(SheetError::WrongRank {
            rank: input.shape.len(),
        });
    }
    let rows = input.shape[0];
    let cols = input.shape[1];
    if rows == 0 || cols == 0 {
        return Err(SheetError::EmptyShape { rows, cols });
    }
    let expected = (rows as u64)
        .checked_mul(cols as u64)
        .ok_or(SheetError::ShapeOverflow)?;
    if expected != input.cells.len() as u64 {
        return Err(SheetError::CellCountMismatch {
            expected,
            actual: input.cells.len(),
        });
    }
    check_labels(&input.row_axis, input.row_labels.as_deref(), rows)?;
    check_labels(&input.col_axis, input.col_labels.as_deref(), cols)?;
    Ok((rows, cols))
}

fn check_labels(axis: &str, labels: Option<&[String]>, extent: usize) -> Result<(), SheetError> {
    if let Some(labels) = labels {
        if labels.len() != extent {
            return Err(SheetError::LabelCountMismatch {
                axis: axis.to_string(),
                labels: labels.len(),
                extent,
            });
        }
    }
    Ok(())
}

fn finite_range(cells: &[f64]) -> (f64, f64) {
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in cells {
        if v.is_finite() {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
    }
    if vmin.is_finite() && vmax.is_finite() {
        (vmin, vmax)
    } else {
        (0.0, 0.0)
    }
}

fn row_label(input: &SheetInput, row: usize) -> String {
    match &input.row_labels {
        Some(labels) => labels[row].clone(),
        None => row.to_string(),
    }
}

fn col_label(input: &SheetInput, col: usize) -> String {
    match &input.col_labels {
        Some(labels) => labels[col].clone(),
        None => col.to_string(),
    }
}

fn emit_csv(input: &SheetInput, rows: usize, cols: usize) -> String {
    let mut out = String::new();
    out.push_str(&csv_escape(&input.row_axis));
    out.push('/');
    out.push_str(&csv_escape(&input.col_axis));
    for col in 0..cols {
        out.push(',');
        out.push_str(&csv_escape(&col_label(input, col)));
    }
    out.push('\n');
    for row in 0..rows {
        out.push_str(&csv_escape(&row_label(input, row)));
        for col in 0..cols {
            out.push(',');
            let v = input.cells[row * cols + col];
            out.push_str(&format_cell(v));
        }
        out.push('\n');
    }
    out
}

fn format_cell(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else {
        v.to_string()
    }
}

fn csv_escape(field: &str) -> String {
    let needs_quote =
        field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r');
    if !needs_quote {
        return field.to_string();
    }
    let mut out = String::from("\"");
    for ch in field.chars() {
        if ch == '"' {
            out.push('"');
        }
        out.push(ch);
    }
    out.push('"');
    out
}

fn emit_ppm(cells: &[f64], rows: usize, cols: usize, vmin: f64, vmax: f64) -> Vec<u8> {
    let header = format!("P6\n{cols} {rows}\n255\n");
    let mut out = Vec::with_capacity(header.len() + rows * cols * 3);
    out.extend_from_slice(header.as_bytes());
    for &v in cells {
        let rgb = color_for(v, vmin, vmax);
        out.extend_from_slice(&rgb);
    }
    out
}

fn color_for(v: f64, vmin: f64, vmax: f64) -> [u8; 3] {
    if !v.is_finite() {
        return MISSING_RGB;
    }
    let t = if vmax > vmin {
        ((v - vmin) / (vmax - vmin)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    if t <= 0.5 {
        let u = t * 2.0;
        let c = (u * 255.0).round() as u8;
        [c, c, 255]
    } else {
        let u = (t - 0.5) * 2.0;
        let c = ((1.0 - u) * 255.0).round() as u8;
        [255, c, c]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(rows: usize, cols: usize) -> Vec<f64> {
        (0..rows * cols).map(|i| i as f64).collect()
    }

    #[test]
    fn depth_range_shape_is_eight_by_eight() {
        let input = SheetInput::new("depth", "range", vec![8, 8], grid(8, 8));
        let view = draw_sheet(&input).unwrap();
        assert_eq!(view.row_axis, "depth");
        assert_eq!(view.col_axis, "range");
        assert_eq!(view.shape, [8, 8]);
        assert!(!view.dense_rank100_materialized);
        assert_eq!(view.vmin, 0.0);
        assert_eq!(view.vmax, 63.0);
        assert_eq!(view.color_map, COLOR_MAP);
        assert!(view.csv.starts_with("depth/range,0,1,2,3,4,5,6,7\n"));
        assert!(view.ppm.starts_with(b"P6\n8 8\n255\n"));
        assert_eq!(view.ppm.len(), "P6\n8 8\n255\n".len() + 8 * 8 * 3);
    }

    #[test]
    fn heading_speed_shape_is_eight_by_ten() {
        let input = SheetInput::new("heading", "speed", vec![8, 10], grid(8, 10));
        let view = draw_sheet(&input).unwrap();
        assert_eq!(view.shape, [8, 10]);
        assert_eq!(view.vmax, 79.0);
        assert!(view.csv.starts_with("heading/speed,0,1,2,3,4,5,6,7,8,9\n"));
        assert!(view.ppm.starts_with(b"P6\n10 8\n255\n"));
    }

    #[test]
    fn wrong_rank_is_refused() {
        let one = SheetInput::new("depth", "range", vec![8], grid(8, 1));
        assert_eq!(draw_sheet(&one), Err(SheetError::WrongRank { rank: 1 }));
        let three = SheetInput::new("depth", "range", vec![8, 8, 8], grid(8, 8));
        assert_eq!(draw_sheet(&three), Err(SheetError::WrongRank { rank: 3 }));
        let empty = SheetInput::new("depth", "range", vec![], vec![]);
        assert_eq!(draw_sheet(&empty), Err(SheetError::WrongRank { rank: 0 }));
    }

    #[test]
    fn duplicate_axis_names_are_refused() {
        let input = SheetInput::new("depth", "depth", vec![8, 8], grid(8, 8));
        assert_eq!(
            draw_sheet(&input),
            Err(SheetError::DuplicateAxis {
                name: "depth".to_string()
            })
        );
    }

    #[test]
    fn empty_shape_is_refused() {
        let rows = SheetInput::new("depth", "range", vec![0, 8], vec![]);
        assert_eq!(
            draw_sheet(&rows),
            Err(SheetError::EmptyShape { rows: 0, cols: 8 })
        );
        let cols = SheetInput::new("depth", "range", vec![8, 0], vec![]);
        assert_eq!(
            draw_sheet(&cols),
            Err(SheetError::EmptyShape { rows: 8, cols: 0 })
        );
    }

    #[test]
    fn cell_count_mismatch_is_refused() {
        let short = SheetInput::new("depth", "range", vec![8, 8], grid(8, 7));
        assert_eq!(
            draw_sheet(&short),
            Err(SheetError::CellCountMismatch {
                expected: 64,
                actual: 56
            })
        );
        let mut extra = grid(8, 8);
        extra.push(99.0);
        let long = SheetInput::new("depth", "range", vec![8, 8], extra);
        assert_eq!(
            draw_sheet(&long),
            Err(SheetError::CellCountMismatch {
                expected: 64,
                actual: 65
            })
        );
    }

    #[test]
    fn row_major_csv_keeps_column_as_fast_axis() {
        let input = SheetInput::new(
            "depth",
            "range",
            vec![2, 3],
            vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
        );
        let view = draw_sheet(&input).unwrap();
        assert_eq!(view.csv, "depth/range,0,1,2\n0,10,11,12\n1,20,21,22\n");
    }

    #[test]
    fn labels_replace_indices_in_the_header() {
        let input = SheetInput::new("depth", "range", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .with_labels(
                vec!["d0".into(), "d1".into()],
                vec!["near".into(), "far".into()],
            );
        let view = draw_sheet(&input).unwrap();
        assert_eq!(view.csv, "depth/range,near,far\nd0,1,2\nd1,3,4\n");
    }

    #[test]
    fn min_is_blue_and_max_is_red() {
        let input = SheetInput::new("depth", "range", vec![1, 2], vec![0.0, 10.0]);
        let view = draw_sheet(&input).unwrap();
        let pixels = &view.ppm["P6\n2 1\n255\n".len()..];
        assert_eq!(&pixels[0..3], &[0, 0, 255]);
        assert_eq!(&pixels[3..6], &[255, 0, 0]);
    }

    #[test]
    fn constant_field_is_white() {
        let input = SheetInput::new("depth", "range", vec![1, 2], vec![4.0, 4.0]);
        let view = draw_sheet(&input).unwrap();
        assert_eq!(view.vmin, 4.0);
        assert_eq!(view.vmax, 4.0);
        let pixels = &view.ppm["P6\n2 1\n255\n".len()..];
        assert_eq!(&pixels[0..3], &[255, 255, 255]);
        assert_eq!(&pixels[3..6], &[255, 255, 255]);
    }

    #[test]
    fn certify_tensor_refuses_a_pretty_view() {
        let input = SheetInput::new("depth", "range", vec![1, 1], vec![1.0]);
        let view = draw_sheet(&input).unwrap();
        assert_eq!(certify_tensor(&view), Err(SheetError::PrettyViewAsProof));
    }

    #[test]
    fn empty_axis_name_is_refused() {
        let input = SheetInput::new("", "range", vec![1, 1], vec![1.0]);
        assert_eq!(
            draw_sheet(&input),
            Err(SheetError::EmptyAxisName { which: "row" })
        );
    }

    #[test]
    fn label_count_mismatch_is_refused() {
        let input = SheetInput::new("depth", "range", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .with_labels(vec!["only-one".into()], vec!["a".into(), "b".into()]);
        assert_eq!(
            draw_sheet(&input),
            Err(SheetError::LabelCountMismatch {
                axis: "depth".to_string(),
                labels: 1,
                extent: 2
            })
        );
    }
}
