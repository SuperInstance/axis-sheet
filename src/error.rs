use std::fmt;

/// Named refusal. A refused call returns one reason and no view record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SheetError {
    /// Shape rank is not 2.
    WrongRank { rank: usize },
    /// An axis name is empty.
    EmptyAxisName { which: &'static str },
    /// The two axis names are the same.
    DuplicateAxis { name: String },
    /// A rank-2 shape has a zero extent.
    EmptyShape { rows: usize, cols: usize },
    /// `rows * cols` does not fit in `u64`, or the product is too large to draw.
    ShapeOverflow,
    /// Cell count does not equal `rows * cols`.
    CellCountMismatch { expected: u64, actual: usize },
    /// Optional labels do not match the axis extent.
    LabelCountMismatch {
        axis: String,
        labels: usize,
        extent: usize,
    },
    /// The caller asked the crate to certify the tensor because a sheet exists.
    PrettyViewAsProof,
}

impl fmt::Display for SheetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongRank { rank } => {
                write!(f, "sheet rank {rank} is not 2")
            }
            Self::EmptyAxisName { which } => {
                write!(f, "{which} axis name is empty")
            }
            Self::DuplicateAxis { name } => {
                write!(f, "duplicate axis name: {name}")
            }
            Self::EmptyShape { rows, cols } => {
                write!(f, "empty sheet shape [{rows}, {cols}]")
            }
            Self::ShapeOverflow => write!(f, "sheet shape product overflows"),
            Self::CellCountMismatch { expected, actual } => {
                write!(
                    f,
                    "cell count {actual} does not match shape product {expected}"
                )
            }
            Self::LabelCountMismatch {
                axis,
                labels,
                extent,
            } => {
                write!(f, "axis {axis} has {labels} labels for extent {extent}")
            }
            Self::PrettyViewAsProof => {
                write!(f, "a sheet is not a proof of the tensor")
            }
        }
    }
}

impl std::error::Error for SheetError {}
