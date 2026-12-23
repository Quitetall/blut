// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `#[derive(Classified)]`: the compile-time half of the export boundary's
//! typed emission (docs/EXPORT_BOUNDARY.md §7.1).
//!
//! The derive implements `blut_types::cloud::Classified` for a struct or an
//! enum with one bound per field it serializes: `FieldType: Classified`. A
//! field without a class (a `String`, a number, a `serde_json::Value`) fails
//! that bound, so the type does not compile. A field serde skips
//! (`#[serde(skip)]`, `#[serde(skip_serializing)]`) is not emitted and needs
//! no class.
//!
//! It refuses the serde attributes that route a value through a function
//! of the type's own instead of the field's `Serialize`: `with`,
//! `serialize_with` and `getter` on a field or variant, `into` and `remote`
//! on the type. Each could write any text.
//!
//! Use it through `blut_types::cloud::Classified`, which names both the
//! trait and this derive.

use proc_macro::TokenStream;
use proc_macro2::{TokenStream as TokenStream2, TokenTree};
use quote::quote;
use syn::{Attribute, Data, DeriveInput, Fields, Type, parse_macro_input, parse_quote};

/// Implement `blut_types::cloud::Classified`: see the crate docs.
#[proc_macro_derive(Classified)]
pub fn derive_classified(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn expand(input: &DeriveInput) -> syn::Result<TokenStream2> {
    refuse(&input.attrs, &["into", "remote"], "the type")?;
    let mut emitted: Vec<&Type> = Vec::new();
    match &input.data {
        Data::Struct(data) => fields(&data.fields, &mut emitted)?,
        Data::Enum(data) => {
            for variant in &data.variants {
                refuse(&variant.attrs, &["with", "serialize_with"], "a variant")?;
                if !skipped(&variant.attrs) {
                    fields(&variant.fields, &mut emitted)?;
                }
            }
        }
        Data::Union(data) => {
            return Err(syn::Error::new_spanned(
                data.union_token,
                "a union cannot be Classified: serde does not serialize one",
            ));
        }
    }
    let name = &input.ident;
    let (impl_generics, type_generics, where_clause) = input.generics.split_for_impl();
    let mut where_clause = where_clause.cloned().unwrap_or_else(|| parse_quote!(where));
    for ty in emitted {
        where_clause
            .predicates
            .push(parse_quote!(#ty: ::blut_types::cloud::Classified));
    }
    Ok(quote! {
        #[automatically_derived]
        impl #impl_generics ::blut_types::cloud::Classified for #name #type_generics #where_clause {}
    })
}

/// Collect the type of every field of `fields` that serde emits.
fn fields<'a>(fields: &'a Fields, emitted: &mut Vec<&'a Type>) -> syn::Result<()> {
    for field in fields {
        refuse(
            &field.attrs,
            &["with", "serialize_with", "getter"],
            "a field",
        )?;
        if !skipped(&field.attrs) {
            emitted.push(&field.ty);
        }
    }
    Ok(())
}

/// The `name = …` pairs at the top level of each `#[serde(…)]` attribute.
fn serde_keys(attrs: &[Attribute]) -> impl Iterator<Item = (proc_macro2::Ident, bool)> + '_ {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("serde"))
        .filter_map(|attr| attr.meta.require_list().ok())
        .flat_map(|list| {
            let tokens: Vec<TokenTree> = list.tokens.clone().into_iter().collect();
            let mut keys = Vec::new();
            for (i, token) in tokens.iter().enumerate() {
                let TokenTree::Ident(ident) = token else {
                    continue;
                };
                // A key starts the list or follows a comma.
                let starts =
                    i == 0 || matches!(&tokens[i - 1], TokenTree::Punct(p) if p.as_char() == ',');
                if !starts {
                    continue;
                }
                let valued =
                    matches!(tokens.get(i + 1), Some(TokenTree::Punct(p)) if p.as_char() == '=');
                keys.push((ident.clone(), valued));
            }
            keys
        })
}

/// Refuse each serde key of `forbidden` in `attrs`.
fn refuse(attrs: &[Attribute], forbidden: &[&str], on: &str) -> syn::Result<()> {
    for (key, _) in serde_keys(attrs) {
        if forbidden.iter().any(|name| key == name) {
            return Err(syn::Error::new(
                key.span(),
                format!(
                    "#[serde({key})] on {on} serializes through a function of its own, which \
                     could write any text: an export emits only classes \
                     (docs/EXPORT_BOUNDARY.md §7.1)"
                ),
            ));
        }
    }
    Ok(())
}

/// Whether serde never emits what `attrs` mark (`skip`, `skip_serializing`).
fn skipped(attrs: &[Attribute]) -> bool {
    serde_keys(attrs).any(|(key, valued)| !valued && (key == "skip" || key == "skip_serializing"))
}
