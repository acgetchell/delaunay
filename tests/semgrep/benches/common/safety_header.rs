//! A benchmark helper must forbid unsafe code even when its parent does.

#![deny(unsafe_code)]

// ruleid: delaunay.rust.require-forbid-unsafe-code
pub fn helper() {}
