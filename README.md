# axis-sheet

`axis-sheet` draws a 2-axis spreadsheet and a PPM heatmap from an already materialized slice. The caller names which axis is rows and which axis is columns. Any two named axes may be used. The crate owns a small input record: two axis names, shape `[rows, cols]`, and row-major `f64` cells.

This crate does not pick axes from a rank-100 tensor, does not materialize that tensor, and does not prove the tensor. `axis-slice` materializes slices. This crate consumes cells the caller already has.

Library name: `axis_sheet`. No matplotlib, no GPU, no network.

## Why this crate exists

A rank-100 tensor is viewed by picking axes. `axis-slice` owns the pick, the unused-axis indices, and the slice cells. A spreadsheet is the next job: put those cells on a grid, write a CSV table, and color the same grid as a heatmap.

The split keeps drawing independent of materialization. A caller can fill `SheetInput` from `axis-slice`, from a fixture, or from any other 2-axis buffer. This crate never allocates a dense rank-100 array. Every success record sets `dense_rank100_materialized` to `false`.

## What to do

1. Materialize a 2-axis slice, or otherwise obtain row-major `f64` cells.
2. Name the row axis and the column axis. The two names must differ.
3. Pass shape `[rows, cols]` and `rows * cols` cells.
4. Call `draw_sheet`.
5. Write `view.ppm` as a `P6` image and `view.csv` as a table.
6. Read `vmin`, `vmax`, and the axis names from the view record.
7. Treat the picture as one slice. `certify_tensor` refuses to treat the sheet as a proof.

## Install

This is an independent crate.

```sh
cargo test --offline
```

## Level 1 — copy-paste a depth × range sheet

Rank-100 example shape for `depth` × `range` is `[8, 8]`.

```rust
use axis_sheet::{draw_sheet, SheetInput};

let cells: Vec<f64> = (0..64).map(|i| i as f64).collect();
let input = SheetInput::new("depth", "range", vec![8, 8], cells);
let view = draw_sheet(&input).unwrap();
assert_eq!(view.shape, [8, 8]);
assert_eq!(view.vmin, 0.0);
assert_eq!(view.vmax, 63.0);
assert!(!view.dense_rank100_materialized);
assert!(view.ppm.starts_with(b"P6\n8 8\n255\n"));
assert!(view.csv.starts_with("depth/range,0,1,2,3,4,5,6,7\n"));
```

`heading` × `speed` uses shape `[8, 10]`. PPM width is the column count. PPM height is the row count.

## Level 2 — labels, color, refusals

When labels are absent, the CSV header uses column indices `0 .. cols-1`, and each row starts with its row index. Pass `with_labels` to use names instead.

The heatmap uses `blue-white-red`. The minimum finite cell is blue. The maximum finite cell is red. A constant field is white. A non-finite cell is gray `[128, 128, 128]` and is skipped when `vmin` and `vmax` are computed.

Refuse:

| Input | Error |
|---|---|
| shape rank other than 2 | `WrongRank` |
| the same axis name twice | `DuplicateAxis` |
| a zero row or column extent | `EmptyShape` |
| cell count other than `rows * cols` | `CellCountMismatch` |

A refused call returns one error and no view record.

## Level 3 — call signature

```rust
pub fn draw_sheet(input: &SheetInput) -> Result<SheetView, SheetError>
pub fn certify_tensor(view: &SheetView) -> Result<(), SheetError>
```

`SheetInput` holds `row_axis`, `col_axis`, `shape`, `cells`, and optional `row_labels` and `col_labels`.

`SheetView` names `row_axis`, `col_axis`, `shape`, `vmin`, `vmax`, `dense_rank100_materialized`, `color_map`, `ppm`, and `csv`.

`certify_tensor` always returns `PrettyViewAsProof`.

## Level 4 — what a sheet does not prove

A successful sheet shows that those cells were drawn for the named row axis and column axis. It does not show that the source tensor is complete, that unused axes were held at the scientifically right index, that the color map is calibrated to a physical unit, or that a readable heatmap is evidence the tensor is correct.

Read [docs/guide.md](docs/guide.md) for the rules and [docs/agents.md](docs/agents.md) for the call contract.

## License

MIT OR Apache-2.0.
