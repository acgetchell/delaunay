//! Data type traits for Delaunay triangulation structures.
//!
//! This module contains trait definitions for data types that can be
//! stored in vertices and simplices of the triangulation data structure.

#![forbid(unsafe_code)]

use serde::{Serialize, de::DeserializeOwned};
use std::{fmt::Debug, hash::Hash};

/// Marker for data payloads that can be copied without ownership transfer.
///
/// Use this when callers require implicit copies of a payload. Storage and
/// incremental insertion accept move-only values.
pub trait DataCopy: Copy {}

impl<T> DataCopy for T where T: Copy {}

/// Marker for data payloads that have stable identity/order semantics.
///
/// Use this bound when a payload participates in sorting or hashing; `Ord`
/// supplies the equality contract, while pure storage and serialization paths
/// should not require either ordering or hashing.
pub trait DataIdentity: Hash + Ord {}

impl<T> DataIdentity for T where T: Hash + Ord {}

/// Marker for data payloads that can be formatted for diagnostics.
pub trait DataDebug: Debug {}

impl<T> DataDebug for T where T: Debug {}

/// Marker for data payloads that can be serialized.
pub trait DataSerialize: Serialize {}

impl<T> DataSerialize for T where T: Serialize {}

/// Marker for data payloads that can be deserialized without borrowed input.
pub trait DataDeserialize: DeserializeOwned {}

impl<T> DataDeserialize for T where T: DeserializeOwned {}

/// Marker for data payloads that can cross the serde persistence boundary.
pub trait DataSerde: DataSerialize + DataDeserialize {}

impl<T> DataSerde for T where T: DataSerialize + DataDeserialize {}

/// Combined payload contract for APIs that need copying, identity, diagnostics, and serde.
///
/// Use this shorthand when an application needs all four capabilities.
/// Vertex and simplex storage accept arbitrary payloads. Builders that take
/// a vertex slice clone its payloads, and incremental insertion takes ownership.
///
/// # Required Traits
///
/// - [`DataCopy`]: For efficient copying by value (includes `Clone`)
/// - [`DataIdentity`]: For hashing and total ordering (including equality)
/// - [`DataDebug`]: For diagnostic formatting
/// - [`DataSerde`]: For serialization and owned deserialization
///
/// Prefer the narrower marker traits on APIs that only need one part of this
/// contract. For example, serde implementations should use [`DataSerialize`] or
/// [`DataDeserialize`] when they do not inspect, hash, order, or copy payloads.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::tds::DataType;
///
/// fn process_data<T: DataType>(data: T) {
///     // The caller can copy, sort, hash, format, and persist these values.
/// }
///
/// // Examples of types that implement DataType:
/// // - i32, u32, char (primitive Copy types with total ordering)
/// // - Option<T> where T: DataType (optional Copy data)
/// // - () (unit type for no data)
/// // - Custom Copy enums with serde support
/// ```
///
/// # String labels
///
/// Both `String` and `&str` work as vertex and simplex data. Neither implements
/// this combined trait. `String` needs an explicit clone, and `&str` borrows
/// its input during deserialization. Choose `String` for checkpoint restoration,
/// which requires [`DataDeserialize`].
pub trait DataType: DataCopy + DataIdentity + DataDebug + DataSerde {}

// Blanket implementation for all types that satisfy the bounds
impl<T> DataType for T where T: DataCopy + DataIdentity + DataDebug + DataSerde {}
