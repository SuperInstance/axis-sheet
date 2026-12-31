# axis-sheet agent contract

## Call

```rust
draw_sheet(input: &SheetInput) -> Result<SheetView, SheetError>
certify_tensor(view: &SheetView) -> Result<(), SheetError>
```

Build `SheetInput` with:

- `row_axis`: name of the axis used as rows
- `col_axis`: name of the axis used as columns
- `shape`: rank-2 extents `[rows, cols]`
- `cells`: row-major `f64` values, length `rows * cols`
- `row_labels` / `col_labels`: optional; omit them to use decimal indices

`SheetInput::new(row_axis, col_axis, shape, cells)` leaves labels absent. `with_labels(row_labels, col_labels)` adds labels.

The caller materializes the slice first. Pass cells this crate can draw. Do not ask this crate to pick axes, load a rank-100 tensor, or allocate a dense rank-100 array.

Rank-100 example shapes the caller may pass after materialization: `depth` × `range` is `[8, 8]`; `heading` × `speed` is `[8, 10]`.

## Success

`SheetView` names:

- `row_axis`, `col_axis`: the names from the input
- `shape`: `[rows, cols]`
- `vmin`, `vmax`: finite cell range. Non-finite cells are skipped. If every cell is non-finite, both are `0.0`
- `dense_rank100_materialized`: always `false`
- `color_map`: `"blue-white-red"`
- `ppm`: `P6` bytes. Header is `P6\n{cols} {rows}\n255\n`, then one RGB pixel per cell, row-major
- `csv`: header of column indices or labels, then one row per sheet row

CSV first header cell is `row_axis/col_axis`. Remaining header cells are column indices `0 .. cols-1`, or `col_labels` when present. Each data row starts with the row index or `row_labels` entry.

Heatmap: finite minimum is blue, finite maximum is red, a constant field is white, a non-finite cell is gray `[128, 128, 128]`.

## Failure

A refused call returns one `SheetError` and no view record.

| Reason | When |
|---|---|
| `WrongRank` | `shape.len()` is not 2. |
| `DuplicateAxis` | `row_axis` equals `col_axis`. |
| `EmptyShape` | Rank is 2 and `rows == 0` or `cols == 0`. |
| `CellCountMismatch` | `cells.len()` is not `rows * cols`. |
| `EmptyAxisName` | `row_axis` or `col_axis` is empty. |
| `LabelCountMismatch` | Optional labels do not match the axis extent. |
| `ShapeOverflow` | `rows * cols` does not fit in `u64`. |
| `PrettyViewAsProof` | `certify_tensor` was called. |

No silent repair. No default axis names. No fill of a short cell buffer.

## Invariants

- Success requires rank 2, two distinct non-empty axis names, both extents `>= 1`, and `cells.len() == rows * cols`.
- Cells stay row-major. Column varies fastest.
- `shape` in the view is `[rows, cols]` from the input.
- `dense_rank100_materialized` is `false` on every success path.
- PPM width is `cols`. PPM height is `rows`. Pixel count equals the cell count.
- CSV header length is `1 + cols` fields.
- `vmin` and `vmax` come from finite cells only.
- A sheet record is a picture of one already materialized slice.

## Out of scope

Axis pick from a rank-100 tensor, unused-axis fixing, slice materialization, dense rank-100 allocation, echogram drawing, spatial drawing, animation, matplotlib, GPU, network, PNG, HTML, formula evaluation, and proof. Those jobs belong to `axis-slice`, to later view crates, or to the caller.

## does-not-prove

A successful sheet record does not prove:

- that the source tensor is complete, dense, or correctly loaded
- that a non-finite cell is missing in the source, or that a finite cell was measured
- that unused axes were held at the scientifically right index
- that another slice, with different fixed indices, agrees with this slice
- that the `blue-white-red` map is calibrated to a physical unit
- that two sheets with different axis picks describe the same structure
- that a pretty, symmetric, or smooth heatmap is evidence the tensor is correct
- that a later viewer PNG is a measurement certificate
- that this crate materialized a rank-100 tensor

`dense_rank100_materialized: false` records that this crate did not allocate that tensor. It does not prove the caller's slice source.

`certify_tensor` always returns `PrettyViewAsProof`.
