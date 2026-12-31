//! Draw a 2-axis spreadsheet and PPM heatmap from an already materialized slice.
//!
//! Any two named axes may be the rows and columns. This crate owns a small
//! input record: two axis names, shape `[rows, cols]`, and row-major `f64`
//! cells. It does not pick axes from a rank-100 tensor, does not materialize
//! that tensor, and does not prove the tensor.
//!
//! ```
//! use axis_sheet::{draw_sheet, SheetInput};
//!
//! let cells: Vec<f64> = (0..64).map(|i| i as f64).collect();
//! let input = SheetInput::new("depth", "range", vec![8, 8], cells);
//! let view = draw_sheet(&input).unwrap();
//! assert_eq!(view.shape, [8, 8]);
//! assert_eq!(view.vmin, 0.0);
//! assert_eq!(view.vmax, 63.0);
//! assert!(!view.dense_rank100_materialized);
//! assert!(view.ppm.starts_with(b"P6\n8 8\n255\n"));
//! assert!(view.csv.starts_with("depth/range,0,1,2,3,4,5,6,7\n"));
//! ```

#![forbid(unsafe_code)]

mod error;
mod sheet;

pub use error::SheetError;
pub use sheet::{certify_tensor, draw_sheet, SheetInput, SheetView, COLOR_MAP, MISSING_RGB};
