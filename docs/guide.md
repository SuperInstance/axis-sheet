# axis-sheet guide

## Why a sheet crate exists

A 2-axis slice is a grid. A human reads that grid as a spreadsheet, and as a heatmap of the same cells. `axis-slice` materializes the slice. `axis-sheet` draws the grid.

The crate owns a small input record so it stays independent:

- `row_axis` and `col_axis`: any two distinct names
- `shape`: rank 2, `[rows, cols]`
- `cells`: row-major `f64`, length `rows * cols`
- optional row and column labels

The crate does not pick axes, does not fill unused-axis indices, does not load a rank-100 fixture, and does not allocate a dense rank-100 tensor.

## Rank-100 example shapes

These shapes come from the rank-100 fixture extents. This crate only sees the already materialized 2-axis buffer.

| Row axis | Column axis | Shape | Cells |
|---|---|---|---|
| `depth` | `range` | `[8, 8]` | 64 |
| `heading` | `speed` | `[8, 10]` | 80 |

The caller may swap the assignment. `speed` as rows and `heading` as columns is shape `[10, 8]`.

## CSV table

The first header cell is `row_axis/col_axis`. The rest of the header is column indices, or column labels when the caller supplied them.

Each data row starts with the row index or row label, then the `f64` cells in column order.

Cells are row-major. Column is the fastest axis. Cell `(row, col)` is `cells[row * cols + col]`.

A label that contains a comma, a quote, or a newline is quoted.

## PPM heatmap

The image is binary PPM `P6`:

```text
P6
{cols} {rows}
255
<RGB bytes, one pixel per cell, row-major>
```

Width is the column count. Height is the row count. One cell is one pixel.

Color map: `blue-white-red`.

- finite minimum → blue `[0, 0, 255]`
- midpoint → white `[255, 255, 255]`
- finite maximum → red `[255, 0, 0]`
- `vmin == vmax` → every finite cell is white
- non-finite cell → gray `[128, 128, 128]`

`vmin` and `vmax` come from the finite cells. Non-finite cells stay out of that range. If every cell is non-finite, `vmin` and `vmax` are `0.0`.

The cell value remains the data. Color is a display encoding named in the view record as `color_map`.

## View record

Success names:

- `row_axis`, `col_axis`
- `shape` as `[rows, cols]`
- `vmin`, `vmax`
- `dense_rank100_materialized`: always `false`
- `color_map`
- `ppm` bytes
- `csv` text

## Refusals

| Reason | When |
|---|---|
| `WrongRank` | `shape` length is not 2. A 1-axis slice, a 3-axis slice, and a rank-100 shape vector are refusals. |
| `DuplicateAxis` | `row_axis` equals `col_axis`. |
| `EmptyShape` | Rank is 2 and rows or cols is 0. |
| `CellCountMismatch` | `cells.len()` is not `rows * cols`. |
| `EmptyAxisName` | A row or column name is empty. |
| `LabelCountMismatch` | Optional labels do not match the axis extent. |
| `ShapeOverflow` | `rows * cols` does not fit in `u64`. |
| `PrettyViewAsProof` | `certify_tensor` was asked to treat a sheet as a proof. |

A refused call returns one reason and no view record. There is no silent repair.

## Composing with a materialized slice

1. Obtain a 2-axis slice from `axis-slice` or from another source.
2. Copy the two picked axis names, in the order the caller wants for rows and columns.
3. Copy the 2-element shape.
4. Convert each cell to `f64`. A missing cell may be passed as `NaN`; this crate draws it gray.
5. Call `draw_sheet`.
6. Keep `dense_rank100_materialized` false. This crate never sets it true.

This crate has no dependency on `axis-slice`. The caller composes the two crates.

## What this crate does not do

Axis pick, unused-axis fixing, rank-100 materialization, echogram drawing, spatial drawing, animation, matplotlib, GPU drawing, network fetch, formula evaluation, and proof. A sheet is a picture of one slice.
