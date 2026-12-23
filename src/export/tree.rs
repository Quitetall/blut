// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A JSON document as the backstop reads it (docs/EXPORT_BOUNDARY.md §2.7):
//! its members in the order they were written, and, for a value serialized
//! from its Rust type, which strings are words the type itself spells.
//!
//! A struct's field names and an enum's variant names are the vocabulary of
//! a view's type, not data: they name nothing on the box, whatever a
//! registry record is called, and a typed view cannot lose them and still
//! read as its type. [`Tree::of`] marks them ([`Tree::Word`],
//! [`Key::word`]); every other string is data, judged by the boundary.
//!
//! serde writes some of that vocabulary through the calls data takes: the
//! field names of a `#[serde(flatten)]` struct (every `--json` envelope, a
//! model card) as map keys, and the tag of an internally tagged enum
//! (`{"kind": "known"}`) as a field's or a map's value. It writes them as
//! the literal `&'static str` itself, a `str`, where a field of data reaches
//! the serializer as its own type (`String`, `&str`, `Option<..>`): a key
//! or a value that reaches a struct or a map as a `str` is a word of the
//! type (`is_str`). A `Serialize` impl a view uses must therefore never
//! write data as a borrowed `str` (a field value, a map key or a map value
//! given as `name.as_str()`); derive never does, and an impl passes
//! `&String` or a literal. The value of a serde-private struct (its name
//! begins with `$`: serde_json's raw value, a TOML datetime) is data.

use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::ser::{self, Impossible, SerializeMap as _};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// One object member's key.
pub(super) struct Key {
    pub(super) text: String,
    /// A field or variant name of the value's type.
    pub(super) word: bool,
}

/// A JSON document that keeps its members in order (the engine's
/// `serde_json` sorts a map's keys) and its numbers as written.
pub(super) enum Tree {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    I128(i128),
    U128(u128),
    F32(f32),
    F64(f64),
    /// A string of data.
    Text(String),
    /// A word of the value's type: a variant name, an internally tagged
    /// enum's tag.
    Word(String),
    List(Vec<Tree>),
    Map(Vec<(Key, Tree)>),
}

impl Tree {
    /// `value` as its type serializes it, with the type's own words marked.
    pub(super) fn of<T: Serialize + ?Sized>(value: &T) -> Result<Self, ShapeError> {
        value.serialize(Shaper)
    }

    /// Every word of the value's type this tree holds: its field names and
    /// variant names.
    pub(super) fn words(&self) -> std::collections::HashSet<String> {
        let mut out = std::collections::HashSet::new();
        let mut pending = vec![self];
        while let Some(tree) = pending.pop() {
            match tree {
                Tree::Word(word) => {
                    out.insert(word.clone());
                }
                Tree::List(values) => pending.extend(values),
                Tree::Map(members) => {
                    for (key, value) in members {
                        if key.word {
                            out.insert(key.text.clone());
                        }
                        pending.push(value);
                    }
                }
                _ => {}
            }
        }
        out
    }
}

/// Why a value could not be read as a document.
#[derive(Debug)]
pub(super) struct ShapeError(String);

impl std::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ShapeError {}

impl ser::Error for ShapeError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

/// Serializes a value into a [`Tree`], as `serde_json` writes it.
struct Shaper;

/// A sequence, a tuple or a tuple struct.
struct SeqShaper(Vec<Tree>);

/// A tuple variant: `{"Variant": [..]}`.
struct TupleVariantShaper {
    variant: &'static str,
    items: Vec<Tree>,
}

/// A map: its keys are data.
struct MapShaper {
    members: Vec<(Key, Tree)>,
    next: Option<Key>,
}

/// A struct: its field names are words.
struct StructShaper {
    /// A serde-private struct (its name begins with `$`) carries data.
    private: bool,
    members: Vec<(Key, Tree)>,
}

/// A struct variant: `{"Variant": {..}}`.
struct StructVariantShaper {
    variant: &'static str,
    members: Vec<(Key, Tree)>,
}

fn word(name: &'static str) -> Key {
    Key {
        text: name.to_string(),
        word: true,
    }
}

/// Whether `T` is `str` itself: how serde writes a literal of the type's own
/// (an internal tag's value, a flattened field's name), and how a derived
/// field of data never reaches the serializer (module docs).
fn is_str<T: ?Sized>() -> bool {
    std::any::type_name::<T>() == std::any::type_name::<str>()
}

/// `value` serialized, a word of the type when serde wrote it as a `str`
/// literal (module docs).
fn member<T: ?Sized + Serialize>(value: &T, private: bool) -> Result<Tree, ShapeError> {
    match value.serialize(Shaper)? {
        Tree::Text(text) if !private && is_str::<T>() => Ok(Tree::Word(text)),
        tree => Ok(tree),
    }
}

impl ser::Serializer for Shaper {
    type Ok = Tree;
    type Error = ShapeError;
    type SerializeSeq = SeqShaper;
    type SerializeTuple = SeqShaper;
    type SerializeTupleStruct = SeqShaper;
    type SerializeTupleVariant = TupleVariantShaper;
    type SerializeMap = MapShaper;
    type SerializeStruct = StructShaper;
    type SerializeStructVariant = StructVariantShaper;

    fn serialize_bool(self, v: bool) -> Result<Tree, ShapeError> {
        Ok(Tree::Bool(v))
    }
    fn serialize_i8(self, v: i8) -> Result<Tree, ShapeError> {
        Ok(Tree::I64(v.into()))
    }
    fn serialize_i16(self, v: i16) -> Result<Tree, ShapeError> {
        Ok(Tree::I64(v.into()))
    }
    fn serialize_i32(self, v: i32) -> Result<Tree, ShapeError> {
        Ok(Tree::I64(v.into()))
    }
    fn serialize_i64(self, v: i64) -> Result<Tree, ShapeError> {
        Ok(Tree::I64(v))
    }
    fn serialize_i128(self, v: i128) -> Result<Tree, ShapeError> {
        Ok(Tree::I128(v))
    }
    fn serialize_u8(self, v: u8) -> Result<Tree, ShapeError> {
        Ok(Tree::U64(v.into()))
    }
    fn serialize_u16(self, v: u16) -> Result<Tree, ShapeError> {
        Ok(Tree::U64(v.into()))
    }
    fn serialize_u32(self, v: u32) -> Result<Tree, ShapeError> {
        Ok(Tree::U64(v.into()))
    }
    fn serialize_u64(self, v: u64) -> Result<Tree, ShapeError> {
        Ok(Tree::U64(v))
    }
    fn serialize_u128(self, v: u128) -> Result<Tree, ShapeError> {
        Ok(Tree::U128(v))
    }
    fn serialize_f32(self, v: f32) -> Result<Tree, ShapeError> {
        Ok(Tree::F32(v))
    }
    fn serialize_f64(self, v: f64) -> Result<Tree, ShapeError> {
        Ok(Tree::F64(v))
    }
    fn serialize_char(self, v: char) -> Result<Tree, ShapeError> {
        Ok(Tree::Text(v.to_string()))
    }
    fn serialize_str(self, v: &str) -> Result<Tree, ShapeError> {
        Ok(Tree::Text(v.to_string()))
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<Tree, ShapeError> {
        Ok(Tree::List(
            v.iter().map(|b| Tree::U64(u64::from(*b))).collect(),
        ))
    }
    fn serialize_none(self) -> Result<Tree, ShapeError> {
        Ok(Tree::Null)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Tree, ShapeError> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<Tree, ShapeError> {
        Ok(Tree::Null)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Tree, ShapeError> {
        Ok(Tree::Null)
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
    ) -> Result<Tree, ShapeError> {
        Ok(Tree::Word(variant.to_string()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Tree, ShapeError> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Tree, ShapeError> {
        Ok(Tree::Map(vec![(word(variant), value.serialize(Shaper)?)]))
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<SeqShaper, ShapeError> {
        Ok(SeqShaper(Vec::with_capacity(len.unwrap_or(0))))
    }
    fn serialize_tuple(self, len: usize) -> Result<SeqShaper, ShapeError> {
        Ok(SeqShaper(Vec::with_capacity(len)))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<SeqShaper, ShapeError> {
        Ok(SeqShaper(Vec::with_capacity(len)))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<TupleVariantShaper, ShapeError> {
        Ok(TupleVariantShaper {
            variant,
            items: Vec::with_capacity(len),
        })
    }
    fn serialize_map(self, len: Option<usize>) -> Result<MapShaper, ShapeError> {
        Ok(MapShaper {
            members: Vec::with_capacity(len.unwrap_or(0)),
            next: None,
        })
    }
    fn serialize_struct(self, name: &'static str, len: usize) -> Result<StructShaper, ShapeError> {
        Ok(StructShaper {
            private: name.starts_with('$'),
            members: Vec::with_capacity(len),
        })
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<StructVariantShaper, ShapeError> {
        Ok(StructVariantShaper {
            variant,
            members: Vec::with_capacity(len),
        })
    }
}

impl ser::SerializeSeq for SeqShaper {
    type Ok = Tree;
    type Error = ShapeError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ShapeError> {
        self.0.push(value.serialize(Shaper)?);
        Ok(())
    }
    fn end(self) -> Result<Tree, ShapeError> {
        Ok(Tree::List(self.0))
    }
}

impl ser::SerializeTuple for SeqShaper {
    type Ok = Tree;
    type Error = ShapeError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ShapeError> {
        ser::SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<Tree, ShapeError> {
        ser::SerializeSeq::end(self)
    }
}

impl ser::SerializeTupleStruct for SeqShaper {
    type Ok = Tree;
    type Error = ShapeError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ShapeError> {
        ser::SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<Tree, ShapeError> {
        ser::SerializeSeq::end(self)
    }
}

impl ser::SerializeTupleVariant for TupleVariantShaper {
    type Ok = Tree;
    type Error = ShapeError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ShapeError> {
        self.items.push(value.serialize(Shaper)?);
        Ok(())
    }
    fn end(self) -> Result<Tree, ShapeError> {
        Ok(Tree::Map(vec![(
            word(self.variant),
            Tree::List(self.items),
        )]))
    }
}

impl ser::SerializeMap for MapShaper {
    type Ok = Tree;
    type Error = ShapeError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), ShapeError> {
        let mut key_of = key.serialize(KeyShaper)?;
        // A flattened struct's field name, an internal tag's name.
        key_of.word |= is_str::<T>();
        self.next = Some(key_of);
        Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ShapeError> {
        let key = self
            .next
            .take()
            .ok_or_else(|| ShapeError("a map value with no key".into()))?;
        self.members.push((key, member(value, false)?));
        Ok(())
    }
    fn end(self) -> Result<Tree, ShapeError> {
        Ok(Tree::Map(self.members))
    }
}

impl ser::SerializeStruct for StructShaper {
    type Ok = Tree;
    type Error = ShapeError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), ShapeError> {
        self.members.push((word(key), member(value, self.private)?));
        Ok(())
    }
    fn end(self) -> Result<Tree, ShapeError> {
        Ok(Tree::Map(self.members))
    }
}

impl ser::SerializeStructVariant for StructVariantShaper {
    type Ok = Tree;
    type Error = ShapeError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), ShapeError> {
        self.members.push((word(key), member(value, false)?));
        Ok(())
    }
    fn end(self) -> Result<Tree, ShapeError> {
        Ok(Tree::Map(vec![(
            word(self.variant),
            Tree::Map(self.members),
        )]))
    }
}

/// Serializes a map key as `serde_json` does: a string, a number or a bool
/// as its text, a unit variant as its name (a word of the type).
struct KeyShaper;

fn data_key(text: String) -> Result<Key, ShapeError> {
    Ok(Key { text, word: false })
}

fn key_refused() -> ShapeError {
    ShapeError("a map key must be a string".into())
}

impl ser::Serializer for KeyShaper {
    type Ok = Key;
    type Error = ShapeError;
    type SerializeSeq = Impossible<Key, ShapeError>;
    type SerializeTuple = Impossible<Key, ShapeError>;
    type SerializeTupleStruct = Impossible<Key, ShapeError>;
    type SerializeTupleVariant = Impossible<Key, ShapeError>;
    type SerializeMap = Impossible<Key, ShapeError>;
    type SerializeStruct = Impossible<Key, ShapeError>;
    type SerializeStructVariant = Impossible<Key, ShapeError>;

    fn serialize_bool(self, v: bool) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_i8(self, v: i8) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_i16(self, v: i16) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_i32(self, v: i32) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_i64(self, v: i64) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_i128(self, v: i128) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_u8(self, v: u8) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_u16(self, v: u16) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_u32(self, v: u32) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_u64(self, v: u64) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_u128(self, v: u128) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_f32(self, _v: f32) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_f64(self, _v: f64) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_char(self, v: char) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_str(self, v: &str) -> Result<Key, ShapeError> {
        data_key(v.to_string())
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_none(self) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _value: &T) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_unit(self) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
    ) -> Result<Key, ShapeError> {
        Ok(word(variant))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Key, ShapeError> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<Key, ShapeError> {
        Err(key_refused())
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, ShapeError> {
        Err(key_refused())
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, ShapeError> {
        Err(key_refused())
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, ShapeError> {
        Err(key_refused())
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, ShapeError> {
        Err(key_refused())
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, ShapeError> {
        Err(key_refused())
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, ShapeError> {
        Err(key_refused())
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, ShapeError> {
        Err(key_refused())
    }
}

impl Serialize for Tree {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_unit(),
            Self::Bool(v) => serializer.serialize_bool(*v),
            Self::I64(v) => serializer.serialize_i64(*v),
            Self::U64(v) => serializer.serialize_u64(*v),
            Self::I128(v) => serializer.serialize_i128(*v),
            Self::U128(v) => serializer.serialize_u128(*v),
            Self::F32(v) => serializer.serialize_f32(*v),
            Self::F64(v) => serializer.serialize_f64(*v),
            Self::Text(text) => serializer.serialize_str(text),
            Self::Word(word) => serializer.serialize_str(word),
            Self::List(values) => serializer.collect_seq(values),
            Self::Map(members) => {
                let mut map = serializer.serialize_map(Some(members.len()))?;
                for (key, value) in members {
                    map.serialize_entry(&key.text, value)?;
                }
                map.end()
            }
        }
    }
}

/// A JSON document read from text: every string and key is data.
impl<'de> Deserialize<'de> for Tree {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(TreeVisitor)
    }
}

struct TreeVisitor;

impl<'de> Visitor<'de> for TreeVisitor {
    type Value = Tree;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Tree, E> {
        Ok(Tree::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Tree, E> {
        Ok(Tree::I64(v))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Tree, E> {
        Ok(Tree::U64(v))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Tree, E> {
        Ok(Tree::F64(v))
    }

    fn visit_str<E>(self, v: &str) -> Result<Tree, E> {
        Ok(Tree::Text(v.to_string()))
    }

    fn visit_string<E>(self, v: String) -> Result<Tree, E> {
        Ok(Tree::Text(v))
    }

    fn visit_unit<E>(self) -> Result<Tree, E> {
        Ok(Tree::Null)
    }

    fn visit_none<E>(self) -> Result<Tree, E> {
        Ok(Tree::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Tree, D::Error> {
        Tree::deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Tree, A::Error> {
        let mut out = Vec::new();
        while let Some(value) = seq.next_element()? {
            out.push(value);
        }
        Ok(Tree::List(out))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Tree, A::Error> {
        let mut out = Vec::new();
        while let Some((text, value)) = map.next_entry::<String, Tree>()? {
            out.push((Key { text, word: false }, value));
        }
        Ok(Tree::Map(out))
    }
}
