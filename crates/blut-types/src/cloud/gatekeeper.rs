// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Gatekeeper (docs/EXPORT_BOUNDARY.md §7.1): a serializer that fails
//! on any scalar or string leaf that is not inside a class.
//!
//! `#[derive(Classified)]` checks types at compile time; the Gatekeeper
//! checks values at run time, in tests and debug builds, so a hand-written
//! `Serialize` impl that writes a naked string is caught too. What it lets
//! through outside a class carries no data: structure (sequences, maps,
//! structs), field names (code), enum variant names (code literals), `null`
//! and unit. A map key is a leaf like any other.
//!
//! The emitters ([`to_string`], [`to_string_pretty`], [`to_value`]) check
//! every value in debug builds before they serialize it.

use serde::ser::{self, Serialize};

use super::classes::{ClassTag, Classified};

/// A leaf the Gatekeeper refused: where, and what kind of value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NakedLeaf {
    /// A JSON-pointer-like path to it (`/jobs/0/id`, `/<key>` for a map key).
    pub path: String,
    /// The kind of value (`string`, `number`, `bool`, ...).
    pub what: &'static str,
}

impl std::fmt::Display for NakedLeaf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let path = if self.path.is_empty() {
            "/"
        } else {
            &self.path
        };
        write!(f, "a {} leaf at {path} is not inside a class", self.what)
    }
}

impl std::error::Error for NakedLeaf {}

impl ser::Error for NakedLeaf {
    fn custom<T: std::fmt::Display>(_msg: T) -> Self {
        // A serializer error carries no value text: it may be the leaf.
        Self {
            path: String::new(),
            what: "unserializable",
        }
    }
}

/// Check `value`: every scalar and string leaf it serializes is inside a
/// class.
pub fn check<T: Serialize + ?Sized>(value: &T) -> Result<(), NakedLeaf> {
    value.serialize(Gate::root())
}

/// Why an emitter refused.
#[derive(Debug)]
pub enum EmitError {
    /// The Gatekeeper found a naked leaf (debug builds).
    Naked(NakedLeaf),
    /// serde_json failed.
    Json(serde_json::Error),
}

impl std::fmt::Display for EmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Naked(leaf) => leaf.fmt(f),
            Self::Json(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EmitError {}

fn gate<T: Classified + ?Sized>(value: &T) -> Result<(), EmitError> {
    if cfg!(debug_assertions) {
        check(value).map_err(EmitError::Naked)?;
    }
    Ok(())
}

/// The JSON of `value`, checked by the Gatekeeper in debug builds.
pub fn to_string<T: Classified + ?Sized>(value: &T) -> Result<String, EmitError> {
    gate(value)?;
    serde_json::to_string(value).map_err(EmitError::Json)
}

/// The pretty JSON of `value`, checked by the Gatekeeper in debug builds.
pub fn to_string_pretty<T: Classified + ?Sized>(value: &T) -> Result<String, EmitError> {
    gate(value)?;
    serde_json::to_string_pretty(value).map_err(EmitError::Json)
}

/// `value` as a JSON value, checked by the Gatekeeper in debug builds.
pub fn to_value<T: Classified + ?Sized>(value: &T) -> Result<serde_json::Value, EmitError> {
    gate(value)?;
    serde_json::to_value(value).map_err(EmitError::Json)
}

/// The serializer: whether it is inside a class, and where it is.
#[derive(Clone)]
struct Gate {
    inside: bool,
    path: String,
}

impl Gate {
    fn root() -> Self {
        Self {
            inside: false,
            path: String::new(),
        }
    }

    fn leaf(&self, what: &'static str) -> Result<(), NakedLeaf> {
        if self.inside {
            Ok(())
        } else {
            Err(NakedLeaf {
                path: self.path.clone(),
                what,
            })
        }
    }

    fn at(&self, segment: impl std::fmt::Display) -> Self {
        Self {
            inside: self.inside,
            path: format!("{}/{segment}", self.path),
        }
    }
}

/// A sequence, map or struct being serialized.
struct Compound {
    gate: Gate,
    index: usize,
}

impl Compound {
    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), NakedLeaf> {
        let at = self.gate.at(self.index);
        self.index += 1;
        value.serialize(at)
    }
}

impl ser::Serializer for Gate {
    type Ok = ();
    type Error = NakedLeaf;
    type SerializeSeq = Compound;
    type SerializeTuple = Compound;
    type SerializeTupleStruct = Compound;
    type SerializeTupleVariant = Compound;
    type SerializeMap = Compound;
    type SerializeStruct = Compound;
    type SerializeStructVariant = Compound;

    fn serialize_bool(self, _: bool) -> Result<(), NakedLeaf> {
        self.leaf("bool")
    }
    fn serialize_i8(self, _: i8) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_i16(self, _: i16) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_i32(self, _: i32) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_i64(self, _: i64) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_i128(self, _: i128) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_u8(self, _: u8) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_u16(self, _: u16) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_u32(self, _: u32) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_u64(self, _: u64) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_u128(self, _: u128) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_f32(self, _: f32) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_f64(self, _: f64) -> Result<(), NakedLeaf> {
        self.leaf("number")
    }
    fn serialize_char(self, _: char) -> Result<(), NakedLeaf> {
        self.leaf("string")
    }
    fn serialize_str(self, _: &str) -> Result<(), NakedLeaf> {
        self.leaf("string")
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), NakedLeaf> {
        self.leaf("bytes")
    }
    fn serialize_none(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), NakedLeaf> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), NakedLeaf> {
        Ok(())
    }
    /// A variant's name is a code literal.
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<(), NakedLeaf> {
        Ok(())
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<(), NakedLeaf> {
        if ClassTag::of_name(name).is_some() {
            value.serialize(Gate {
                inside: true,
                path: self.path,
            })
        } else {
            value.serialize(self)
        }
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), NakedLeaf> {
        value.serialize(self.at(variant))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Compound, NakedLeaf> {
        Ok(Compound {
            gate: self,
            index: 0,
        })
    }
    fn serialize_tuple(self, _: usize) -> Result<Compound, NakedLeaf> {
        self.serialize_seq(None)
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Compound, NakedLeaf> {
        self.serialize_seq(None)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Compound, NakedLeaf> {
        self.at(variant).serialize_seq(None)
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Compound, NakedLeaf> {
        self.serialize_seq(None)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Compound, NakedLeaf> {
        self.serialize_seq(None)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Compound, NakedLeaf> {
        self.at(variant).serialize_seq(None)
    }
}

impl ser::SerializeSeq for Compound {
    type Ok = ();
    type Error = NakedLeaf;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), NakedLeaf> {
        self.element(value)
    }
    fn end(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
}

impl ser::SerializeTuple for Compound {
    type Ok = ();
    type Error = NakedLeaf;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), NakedLeaf> {
        self.element(value)
    }
    fn end(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
}

impl ser::SerializeTupleStruct for Compound {
    type Ok = ();
    type Error = NakedLeaf;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), NakedLeaf> {
        self.element(value)
    }
    fn end(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
}

impl ser::SerializeTupleVariant for Compound {
    type Ok = ();
    type Error = NakedLeaf;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), NakedLeaf> {
        self.element(value)
    }
    fn end(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
}

impl ser::SerializeMap for Compound {
    type Ok = ();
    type Error = NakedLeaf;
    /// A key is a leaf: it must be a class too.
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), NakedLeaf> {
        key.serialize(self.gate.at("<key>"))
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), NakedLeaf> {
        self.element(value)
    }
    fn end(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
}

impl ser::SerializeStruct for Compound {
    type Ok = ();
    type Error = NakedLeaf;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), NakedLeaf> {
        value.serialize(self.gate.at(key))
    }
    fn end(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
}

impl ser::SerializeStructVariant for Compound {
    type Ok = ();
    type Error = NakedLeaf;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), NakedLeaf> {
        value.serialize(self.gate.at(key))
    }
    fn end(self) -> Result<(), NakedLeaf> {
        Ok(())
    }
}
