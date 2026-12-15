# Migrating Delaunay

Use the section for the versions you are moving between. For the full release history, see the [changelog](../CHANGELOG.md).

## v0.8.5 to v0.8.6

Use Rust 1.100.1 or newer. The default feature set remains empty. Four source changes can affect callers
even when Cargo accepts the patch update.

| v0.8.5 | v0.8.6 |
| --- | --- |
| Jaccard helpers from `delaunay::tds` | Import them from `delaunay::query`. |
| Jaccard helpers from `delaunay::prelude::tds` | Import them from `delaunay::prelude::query`. |
| `try_fill_simplex_data_from` with `SimplexSecondaryMap<V>` | Store `(simplex.uuid(), value)` for each key. |
| `region.number_of_missed_simplices()` with `diagnostics` | Use `region.number_of_missed_simplices()?` to propagate `ConflictError`. |
| `try_vertices_from_points(&points)?` | Use `vertices_from_points(&points)` without `?`. |

### Converting validated points

Rename the import at the crate root, in `prelude` or in `prelude::construction`.
A `Point` already has finite coordinates. Converting a slice now returns a vector directly.
Keep validation when reading raw coordinates with `Point::try_new` or `Vertex::try_new`.

```rust
use delaunay::prelude::geometry::{CoordinateValidationError, Point};
use delaunay::vertices_from_points;

fn main() -> Result<(), CoordinateValidationError> {
    let points = [Point::try_new([1.0, 2.0])?];
    let vertices = vertices_from_points(&points);
    assert_eq!(vertices[0].point(), &points[0]);
    Ok(())
}
```

### Jaccard comparisons

You can move the imports while still on v0.8.5. If you used `tds::*`, keep it for types such as `Tds`
and import the comparison helpers separately. The general `delaunay::prelude::*` still includes them.
The function signatures and results are unchanged.

```rust
use delaunay::prelude::query::{
    JaccardComputationError, format_jaccard_report, jaccard_distance, jaccard_index,
};
use std::collections::HashSet;

fn main() -> Result<(), JaccardComputationError> {
    let a = HashSet::from([1, 2, 3]);
    let b = HashSet::from([3, 4]);
    let overlap = jaccard_index(&a, &b)?;
    let distance = jaccard_distance(&a, &b)?;
    println!("{overlap} {distance}");
    println!("{}", format_jaccard_report(&a, &b, "left", "right")?);
    Ok(())
}
```

### Simplex payload maps

When calling `try_fill_simplex_data_from`, change `SimplexSecondaryMap<V>` to
`SimplexSecondaryMap<(Uuid, V)>`. Record each UUID when you collect the payload.
A key can name a different simplex in a different triangulation.

```rust
use delaunay::prelude::collections::SimplexSecondaryMap;
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulation, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    let mut dt: DelaunayTriangulation<_, _, usize, 2> =
        DelaunayTriangulationBuilder::new(&vertices).simplex_data_type::<usize>().build()?;
    let mut data = SimplexSecondaryMap::new();
    for (key, simplex) in dt.simplices() {
        data.insert(key, (simplex.uuid(), simplex.number_of_vertices()));
    }
    dt.try_fill_simplex_data_from(&data)?;
    Ok(())
}
```

An unknown key or mismatched UUID yields `StaleSimplexData`. Omitting a live simplex yields
`MissingSimplexData`. Both checks run before any payload is written.

### Conflict diagnostics

`find_conflict_region` on a triangulation now includes disconnected conflict components.
With `diagnostics` enabled, `number_of_missed_simplices()` reports how many of those conflicts a
neighbor traversal from the original start simplex would miss. A positive count can be valid.
Handle or propagate `delaunay::algorithms::ConflictError` if the traversal fails. Substituting zero
would incorrectly report a successful traversal.

### Numeric inputs and linear algebra

- When a decoder supplies integer coordinates, `Point` rejects values that cannot round-trip through
  `f64`, such as `9007199254740993`. Check the original values before converting them to floating point.
  A decoder that already rounded a value cannot recover the lost precision.
- If you pass matrices or match errors across crate boundaries, align your direct `la-stack` dependency
  with v0.6.0. Delaunay enables `exact` and disables la-stack's default features. Use `Operand` in place
  of `VectorOperand` or `IntervalOperand`. For exact solves, import `ExactF64Conversion` and choose
  `try_to_f64()` for exact conversion or `to_rounded_f64()` when rounding is acceptable.
  See the [la-stack v0.6.0 migration notes](https://github.com/acgetchell/la-stack/blob/v0.6.0/README.md#migrating-from-v05x-to-v060).

### Check your upgrade

After updating the dependency, check the resolved version and run your tests with the features you ship.
If you use the traversal diagnostic, also run `cargo test --locked --features delaunay/diagnostics`.

```bash
cargo tree -i delaunay
cargo test --locked
```
