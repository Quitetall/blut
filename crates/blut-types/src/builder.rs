// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Shared plumbing of the `experiment` and `cookbook` types: their `with_*`
//! methods and the predicate that leaves an unset field out of the JSON.

/// `with_x(value)` methods that set field `x`. A method takes anything that
/// converts into the field's type, so an `Option` field accepts a bare value.
macro_rules! builders {
    ($ty:ident { $($method:ident($field:ident: $t:ty)),* $(,)? }) => {
        impl $ty {
            $(
                #[doc = concat!("Set [`", stringify!($field), "`](Self::", stringify!($field), ").")]
                pub fn $method(mut self, $field: impl Into<$t>) -> Self {
                    self.$field = $field.into();
                    self
                }
            )*
        }
    };
}

/// For `skip_serializing_if`: the field holds its type's default, which means
/// it was not given.
pub(crate) fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}
