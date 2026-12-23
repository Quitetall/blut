// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! JSON from a ComfyUI server, read as it is parsed and never built as a
//! [`serde_json::Value`]. A `Value` can cost a hundred times the text it
//! comes from when the text is many small values (`{"":0}` is 7 bytes of
//! text and about 640 bytes as a `Value`), so an answer within the client's
//! byte limit could take GiB to hold. Here a value is either written out as
//! it is read ([`Transcode`]: `object-info`, and the server text a message
//! shows) or picked from ([`Lenient`] and [`Pick`]: only what the client
//! uses is kept, and everything else is read and dropped). What reading an
//! answer holds is its bytes and what is kept, never more.

use std::fmt;
use std::io;

use serde::de::{
    self, DeserializeSeed, Deserializer, IgnoredAny, IntoDeserializer as _, MapAccess, SeqAccess,
    Visitor,
};
use serde_json::ser::{CharEscape, Formatter};

/// `bytes`, one JSON value, read with `seed` to its end. An answer of only
/// whitespace reads as `null`.
pub fn read<'de, S: DeserializeSeed<'de>>(
    bytes: &'de [u8],
    seed: S,
) -> serde_json::Result<S::Value> {
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return seed.deserialize(().into_deserializer());
    }
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let value = seed.deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}

// ── written out as it is read ───────────────────────────────────────

/// Where [`Transcode`] writes: a writer, the formatter that lays the JSON
/// out, and the first error a write met. After an error nothing more is
/// written, but the value is still read to its end, so the parse around it
/// goes on: a message's text stops at its cut, a measure at its limit.
pub struct Sink<'w, W: ?Sized, F> {
    out: &'w mut W,
    fmt: F,
    error: Option<io::Error>,
}

impl<'w, W: ?Sized + io::Write, F: Formatter> Sink<'w, W, F> {
    /// A sink writing to `out` through `fmt`.
    pub fn new(out: &'w mut W, fmt: F) -> Self {
        Self {
            out,
            fmt,
            error: None,
        }
    }

    /// The first error a write met, if one did.
    pub fn finish(self) -> io::Result<()> {
        self.error.map_or(Ok(()), Err)
    }

    fn write(&mut self, write: impl FnOnce(&mut F, &mut W) -> io::Result<()>) {
        if self.error.is_none()
            && let Err(e) = write(&mut self.fmt, self.out)
        {
            self.error = Some(e);
        }
    }
}

/// `text` as a JSON string, escaped as serde_json escapes it (the quote,
/// the backslash and the controls below U+0020), each run between escapes
/// handed to `fmt` as a fragment.
fn write_str<W: ?Sized + io::Write, F: Formatter>(
    out: &mut W,
    fmt: &mut F,
    text: &str,
) -> io::Result<()> {
    fmt.begin_string(out)?;
    let mut start = 0;
    for (at, byte) in text.bytes().enumerate() {
        let escape = match byte {
            b'"' => CharEscape::Quote,
            b'\\' => CharEscape::ReverseSolidus,
            b'\x08' => CharEscape::Backspace,
            b'\t' => CharEscape::Tab,
            b'\n' => CharEscape::LineFeed,
            b'\x0c' => CharEscape::FormFeed,
            b'\r' => CharEscape::CarriageReturn,
            0x00..=0x1f => CharEscape::AsciiControl(byte),
            _ => continue,
        };
        // Each escape is one ASCII byte, so the runs between are whole text.
        if start < at {
            fmt.write_string_fragment(out, &text[start..at])?;
        }
        fmt.write_char_escape(out, escape)?;
        start = at + 1;
    }
    if start < text.len() {
        fmt.write_string_fragment(out, &text[start..])?;
    }
    fmt.end_string(out)
}

/// Reads one JSON value and writes it to a [`Sink`] as it reads it, as
/// serde_json would write the same value parsed (numbers, strings and
/// layout alike), but in the order it was written and with nothing built.
pub struct Transcode<'s, 'w, W: ?Sized, F>(pub &'s mut Sink<'w, W, F>);

impl<'de, W: ?Sized + io::Write, F: Formatter> DeserializeSeed<'de> for Transcode<'_, '_, W, F> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, W: ?Sized + io::Write, F: Formatter> Visitor<'de> for Transcode<'_, '_, W, F> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<(), E> {
        self.0.write(|f, w| f.write_bool(w, v));
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<(), E> {
        self.0.write(|f, w| f.write_i64(w, v));
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<(), E> {
        self.0.write(|f, w| f.write_u64(w, v));
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<(), E> {
        // As serde_json writes a float: `null` when it is not finite.
        self.0.write(|f, w| {
            if v.is_finite() {
                f.write_f64(w, v)
            } else {
                f.write_null(w)
            }
        });
        Ok(())
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<(), E> {
        self.0.write(|f, w| write_str(w, f, v));
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        self.0.write(|f, w| f.write_null(w));
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        self.0.write(|f, w| f.begin_array(w));
        let mut first = true;
        while seq
            .next_element_seed(Element {
                sink: &mut *self.0,
                first,
            })?
            .is_some()
        {
            first = false;
        }
        self.0.write(|f, w| f.end_array(w));
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        self.0.write(|f, w| f.begin_object(w));
        let mut first = true;
        while map
            .next_key_seed(Key {
                sink: &mut *self.0,
                first,
            })?
            .is_some()
        {
            first = false;
            map.next_value_seed(Member(&mut *self.0))?;
        }
        self.0.write(|f, w| f.end_object(w));
        Ok(())
    }
}

/// An element of an array: its separator is written once it is known to
/// be there.
struct Element<'s, 'w, W: ?Sized, F> {
    sink: &'s mut Sink<'w, W, F>,
    first: bool,
}

impl<'de, W: ?Sized + io::Write, F: Formatter> DeserializeSeed<'de> for Element<'_, '_, W, F> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        let first = self.first;
        self.sink.write(|f, w| f.begin_array_value(w, first));
        Transcode(&mut *self.sink).deserialize(deserializer)?;
        self.sink.write(|f, w| f.end_array_value(w));
        Ok(())
    }
}

/// A key of an object.
struct Key<'s, 'w, W: ?Sized, F> {
    sink: &'s mut Sink<'w, W, F>,
    first: bool,
}

impl<'de, W: ?Sized + io::Write, F: Formatter> DeserializeSeed<'de> for Key<'_, '_, W, F> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        let first = self.first;
        self.sink.write(|f, w| f.begin_object_key(w, first));
        Transcode(&mut *self.sink).deserialize(deserializer)?;
        self.sink.write(|f, w| f.end_object_key(w));
        Ok(())
    }
}

/// The value of an object's member.
struct Member<'s, 'w, W: ?Sized, F>(&'s mut Sink<'w, W, F>);

impl<'de, W: ?Sized + io::Write, F: Formatter> DeserializeSeed<'de> for Member<'_, '_, W, F> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.0.write(|f, w| f.begin_object_value(w));
        Transcode(&mut *self.0).deserialize(deserializer)?;
        self.0.write(|f, w| f.end_object_value(w));
        Ok(())
    }
}

/// Only a JSON object, written out by [`Transcode`]; any other value is an
/// error.
pub struct Object<'s, 'w, W: ?Sized, F>(pub Transcode<'s, 'w, W, F>);

impl<'de, W: ?Sized + io::Write, F: Formatter> DeserializeSeed<'de> for Object<'_, '_, W, F> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de, W: ?Sized + io::Write, F: Formatter> Visitor<'de> for Object<'_, '_, W, F> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<(), A::Error> {
        self.0.visit_map(map)
    }
}

/// Any JSON object, read and dropped; any other value is an error.
pub struct IsObject;

impl<'de> DeserializeSeed<'de> for IsObject {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for IsObject {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<(), A::Error> {
        IgnoredAny.visit_map(map).map(|_| ())
    }
}

// ── picked from ─────────────────────────────────────────────────────

/// What to keep of one kind of JSON value. Each method reads a value of its
/// kind; those not overridden read it to its end and give the default.
/// [`Lenient`] makes a `Pick` a seed for any value, so a server that puts
/// something else where the client looks gets the default, as
/// `Value::get` would have given `None`.
pub trait Pick<'de>: Sized {
    type Value: Default;

    fn map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        IgnoredAny.visit_map(map)?;
        Ok(Self::Value::default())
    }

    fn seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        IgnoredAny.visit_seq(seq)?;
        Ok(Self::Value::default())
    }

    fn str<E: de::Error>(self, _text: &str) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }

    fn bool<E: de::Error>(self, _value: bool) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
}

/// A [`Pick`] as a seed that takes any JSON value.
pub struct Lenient<P>(pub P);

impl<'de, P: Pick<'de>> DeserializeSeed<'de> for Lenient<P> {
    type Value = P::Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<P::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, P: Pick<'de>> Visitor<'de> for Lenient<P> {
    type Value = P::Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<P::Value, E> {
        self.0.bool(v)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<P::Value, E> {
        Ok(P::Value::default())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<P::Value, E> {
        Ok(P::Value::default())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<P::Value, E> {
        Ok(P::Value::default())
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<P::Value, E> {
        self.0.str(v)
    }

    fn visit_unit<E: de::Error>(self) -> Result<P::Value, E> {
        Ok(P::Value::default())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<P::Value, A::Error> {
        self.0.seq(seq)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<P::Value, A::Error> {
        self.0.map(map)
    }
}

/// A JSON value of which a string or a boolean is kept.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum Leaf {
    Str(String),
    Bool(bool),
    /// Absent, or any other value.
    #[default]
    Other,
}

impl Leaf {
    /// The string, when it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Leaf::Str(text) => Some(text),
            _ => None,
        }
    }

    /// The string, when it is one, moved out.
    pub fn into_str(self) -> Option<String> {
        match self {
            Leaf::Str(text) => Some(text),
            _ => None,
        }
    }
}

/// Reads a [`Leaf`].
pub struct LeafPick;

impl<'de> Pick<'de> for LeafPick {
    type Value = Leaf;

    fn str<E: de::Error>(self, text: &str) -> Result<Leaf, E> {
        Ok(Leaf::Str(text.to_string()))
    }

    fn bool<E: de::Error>(self, value: bool) -> Result<Leaf, E> {
        Ok(Leaf::Bool(value))
    }
}

/// A key of an object, as the index of the name it is in `names`, or
/// `None` for any other key. Nothing is copied.
pub struct Field<'n>(pub &'n [&'n str]);

impl<'de> DeserializeSeed<'de> for Field<'_> {
    type Value = Option<usize>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Option<usize>, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for Field<'_> {
    type Value = Option<usize>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object's key")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Option<usize>, E> {
        Ok(self.0.iter().position(|name| *name == v))
    }
}

/// Read the rest of `seq` and drop it.
pub fn skip_rest<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<(), A::Error> {
    while seq.next_element::<IgnoredAny>()?.is_some() {}
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use serde_json::ser::{CompactFormatter, PrettyFormatter};

    use super::*;

    /// `text` written out by [`Transcode`] with `fmt`.
    fn transcoded<F: Formatter>(text: &str, fmt: F) -> String {
        let mut out = Vec::new();
        let mut sink = Sink::new(&mut out, fmt);
        read(text.as_bytes(), Transcode(&mut sink)).unwrap();
        sink.finish().unwrap();
        String::from_utf8(out).unwrap()
    }

    /// What is written is what serde_json writes of the same value parsed:
    /// compact and pretty, nested, empty, escaped, every kind of number.
    #[test]
    fn a_value_is_written_as_serde_json_writes_it() {
        let value = json!({
            "a": [1, -2, 3.5, 1e300, 0, -0.0, true, false, null],
            "b": {"": [], "e": {}, "n": [[]], "m": [{}]},
            "s": "q\" b\\ n\n t\t c\u{1} d\u{7f} e\u{9b} é \u{202e} 😀",
            "\u{1b}k": "v",
            "deep": [[[["x"]]]],
            "u": 18446744073709551615u64,
            "i": i64::MIN
        });
        let text = serde_json::to_string(&value).unwrap();
        assert_eq!(
            transcoded(&text, CompactFormatter),
            serde_json::to_string(&value).unwrap()
        );
        assert_eq!(
            transcoded(&text, PrettyFormatter::new()),
            serde_json::to_string_pretty(&value).unwrap()
        );
        // Any spacing in, the formatter's layout out.
        let spaced = serde_json::to_string_pretty(&value).unwrap();
        assert_eq!(
            transcoded(&spaced, CompactFormatter),
            serde_json::to_string(&value).unwrap()
        );
        for scalar in ["7", "-1", "2.5", "true", "null", "\"x\\u0000\""] {
            let value: serde_json::Value = serde_json::from_str(scalar).unwrap();
            assert_eq!(
                transcoded(scalar, CompactFormatter),
                serde_json::to_string(&value).unwrap()
            );
        }
    }

    /// Past a failed write nothing more is written, and the value is still
    /// read to its end, so the parse around it goes on.
    #[test]
    fn after_a_failed_write_the_value_is_still_read_to_its_end() {
        struct Fails(usize);
        impl io::Write for Fails {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.0 == 0 {
                    return Err(io::Error::other("full"));
                }
                self.0 -= 1;
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut out = Fails(3);
        let mut sink = Sink::new(&mut out, CompactFormatter);
        read(br#"[1, [2, 3], {"a": "b"}, 4]"#, Transcode(&mut sink)).unwrap();
        assert_eq!(sink.finish().unwrap_err().to_string(), "full");
        assert_eq!(out.0, 0);
    }

    #[test]
    fn only_an_object_is_an_object() {
        assert!(read(br#" {"a": [1]} "#, IsObject).is_ok());
        for not in ["[]", "1", "\"x\"", "null", "", "  ", "{", "{} x"] {
            assert!(read(not.as_bytes(), IsObject).is_err(), "{not:?}");
        }
    }

    /// A pick keeps what it wants and takes anything else for its default.
    #[test]
    fn a_pick_keeps_its_kind_and_defaults_the_rest() {
        let leaf = |text: &str| read(text.as_bytes(), Lenient(LeafPick)).unwrap();
        assert_eq!(leaf("\"a\""), Leaf::Str("a".into()));
        assert_eq!(leaf("true"), Leaf::Bool(true));
        for other in ["1", "-1", "1.5", "null", "[1, [2]]", "{\"a\": {}}", ""] {
            assert_eq!(leaf(other), Leaf::Other, "{other}");
        }
        let field = |text: &str| {
            let mut de = serde_json::Deserializer::from_str(text);
            Field(&["a", "b"]).deserialize(&mut de).unwrap()
        };
        assert_eq!(field("\"b\""), Some(1));
        assert_eq!(field("\"c\""), None);
    }
}
