// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! TLS identity: Ed25519 certificates, their DER encodings, and the verifiers that pin them.

use std::sync::Arc;

use quinn::Connection as QuinnConnection;

use crate::error::TrainError;
use crate::p2p::crypto::KeyPair;

/// Derive a self-signed TLS leaf certificate whose key pair — and therefore
/// whose `SubjectPublicKeyInfo` — IS `keypair`'s Ed25519 identity key,
/// encoded via the fixed RFC 8410 PKCS#8 layout (`ed25519_pkcs8_der`).
/// Shared by [`P2pServer::make_server_config`] (the real QUIC server config)
/// and by unit tests below, so the "generate side" encoding a test exercises
/// is provably the same one production ships — see the note on
/// `PinnedVerifier::verify_server_cert` about generate/verify agreement.
pub(super) fn identity_cert(
    keypair: &KeyPair,
) -> Result<
    (
        rustls::pki_types::CertificateDer<'static>,
        rustls::pki_types::PrivatePkcs8KeyDer<'static>,
    ),
    TrainError,
> {
    let seed: [u8; 32] = keypair.to_bytes()[..32]
        .try_into()
        .map_err(|_| TrainError::other("KeyPair::to_bytes() did not return >= 32 bytes"))?;
    let pkcs8_der = ed25519_pkcs8_der(&seed);
    let cert_key_pair = rcgen::KeyPair::from_pkcs8_der_and_sign_algo(
        &rustls::pki_types::PrivatePkcs8KeyDer::from(pkcs8_der),
        &rcgen::PKCS_ED25519,
    )
    .map_err(|e| TrainError::other(format!("derive TLS keypair from identity: {e}")))?;
    let names = vec![
        "blut-p2p".to_string(),
        x25519_dns_name(&keypair.x25519_public.to_bytes()),
    ];
    let rcgen_cert = rcgen::CertificateParams::new(names)
        .map_err(|e| TrainError::other(format!("cert params: {e}")))?
        .self_signed(&cert_key_pair)
        .map_err(|e| TrainError::other(format!("generate cert: {e}")))?;
    let cert_der = rcgen_cert.der().clone();
    let key_der = rustls::pki_types::PrivatePkcs8KeyDer::from(cert_key_pair.serialize_der());
    Ok((cert_der, key_der))
}

/// Wrap a raw 32-byte Ed25519 private key seed in the fixed RFC 8410 §7 /
/// Appendix A PKCS#8 v1 DER encoding: a constant 16-byte prefix followed by
/// the 32-byte seed, with no attributes and no embedded public key ("v1,
/// unchecked" — `rcgen` decodes this via ring's
/// `Ed25519KeyPair::from_pkcs8_maybe_unchecked`, which accepts exactly this
/// shape). This lets [`rcgen::KeyPair::from_pkcs8_der_and_sign_algo`] build
/// a TLS certificate key pair directly from a [`KeyPair`]'s Ed25519 identity
/// without pulling in a `pkcs8`-encoding crate for one fixed-format wrapper.
fn ed25519_pkcs8_der(seed: &[u8; 32]) -> Vec<u8> {
    #[rustfmt::skip]
    const PREFIX: [u8; 16] = [
        0x30, 0x2e,                               // SEQUENCE, len 46
        0x02, 0x01, 0x00,                         // INTEGER version = 0
        0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, // AlgorithmIdentifier: OID 1.3.101.112 (id-Ed25519)
        0x04, 0x22,                               // OCTET STRING (outer "privateKey"), len 34
        0x04, 0x20,                               // OCTET STRING (inner CurvePrivateKey), len 32
    ];
    let mut der = Vec::with_capacity(PREFIX.len() + 32);
    der.extend_from_slice(&PREFIX);
    der.extend_from_slice(seed);
    der
}

/// Build the fixed RFC 8410 `SubjectPublicKeyInfo` DER encoding for a raw
/// 32-byte Ed25519 public key: a constant 12-byte prefix followed by the
/// 32-byte key. Used by [`PinnedVerifier::verify_server_cert`] to compare,
/// byte-for-byte, against the SPKI `rustls-webpki` parses out of the peer's
/// presented certificate. This is the public-key half of the SAME encoding
/// `ed25519_pkcs8_der`'s cert embeds, since both sides derive from a
/// `p2p::crypto::KeyPair`'s Ed25519 key — a legitimate coordinator's cert
/// (built by `identity_cert`) therefore matches byte-for-byte, while an
/// attacker's unrelated self-signed cert does not.
pub(super) fn ed25519_spki_der(pubkey: &[u8; 32]) -> Vec<u8> {
    let mut der = Vec::with_capacity(ED25519_SPKI_PREFIX.len() + 32);
    der.extend_from_slice(&ED25519_SPKI_PREFIX);
    der.extend_from_slice(pubkey);
    der
}

/// The fixed 12-byte RFC 8410 SPKI prefix for an Ed25519 public key. A full
/// Ed25519 SPKI is exactly this prefix followed by the raw 32-byte key (44
/// bytes total).
#[rustfmt::skip]
const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a,                               // SEQUENCE, len 42
    0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, // AlgorithmIdentifier: OID 1.3.101.112 (id-Ed25519)
    0x03, 0x21, 0x00,                         // BIT STRING, len 33, 0 unused bits
];

/// Recover the raw 32-byte Ed25519 public key from a `SubjectPublicKeyInfo`
/// DER blob, or `None` if it isn't a well-formed Ed25519 SPKI. The inverse of
/// [`ed25519_spki_der`].
pub(super) fn ed25519_pubkey_from_spki(spki: &[u8]) -> Option<[u8; 32]> {
    let plen = ED25519_SPKI_PREFIX.len();
    if spki.len() != plen + 32 || spki[..plen] != ED25519_SPKI_PREFIX {
        return None;
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&spki[plen..plen + 32]);
    Some(key)
}

/// The DNS name an identity cert carries to publish its holder's X25519
/// (sealing) key: `x25519-<first 16 bytes>.<last 16 bytes>.blut-p2p.invalid`,
/// hex, split so no label exceeds 63 characters. Only the holder of the cert's
/// Ed25519 key can complete a TLS handshake with it, so a peer that pinned
/// that key can trust the value. `.invalid` can never resolve.
pub(super) fn x25519_dns_name(x25519_pub: &[u8; 32]) -> String {
    let hex = faster_hex::hex_string(x25519_pub);
    format!("x25519-{}.{}.blut-p2p.invalid", &hex[..32], &hex[32..])
}

/// The X25519 key published by [`x25519_dns_name`], if a cert carries one.
/// Certs from releases before this name existed carry none.
pub(super) fn x25519_from_dns_names<'a>(names: impl Iterator<Item = &'a str>) -> Option<[u8; 32]> {
    names.into_iter().find_map(|name| {
        let rest = name
            .strip_prefix("x25519-")?
            .strip_suffix(".blut-p2p.invalid")?;
        let (first, second) = rest.split_once('.')?;
        if first.len() != 32 || second.len() != 32 {
            return None;
        }
        let mut key = [0u8; 32];
        faster_hex::hex_decode(format!("{first}{second}").as_bytes(), &mut key).ok()?;
        Some(key)
    })
}

/// Extract the Ed25519 identity that TLS mutually authenticated for `conn` —
/// i.e. the public key the peer PROVED it holds the private half of during the
/// handshake (via its client cert + `CertificateVerify`). `None` if the peer
/// presented no cert (legacy peer) or a non-Ed25519 cert. This is the value
/// `accept_peer` binds the handshake-asserted `PeerId` against, closing the
/// self-asserted-identity hole.
pub(crate) fn tls_authenticated_pubkey(conn: &QuinnConnection) -> Option<[u8; 32]> {
    let identity = conn.peer_identity()?;
    let certs = identity
        .downcast::<Vec<rustls::pki_types::CertificateDer<'static>>>()
        .ok()?;
    let leaf = certs.first()?;
    let cert = webpki::EndEntityCert::try_from(leaf).ok()?;
    ed25519_pubkey_from_spki(cert.subject_public_key_info().as_ref())
}

/// Where [`PinnedVerifier`] records the key a coordinator presented when it did
/// not match the pin (`Some(None)`: not an Ed25519 key), so the dial error can
/// say so instead of surfacing a bare TLS alert.
pub(super) type PinMismatch = Arc<std::sync::Mutex<Option<Option<[u8; 32]>>>>;

/// Where [`PinnedVerifier`] leaves the X25519 key the pinned cert publishes.
pub(super) type AdvertisedX25519 = Arc<std::sync::Mutex<Option<[u8; 32]>>>;

/// TLS cert verifier enforcing `--coordinator-pubkey` pinning.
///
/// SECURITY: `end_entity` is fully attacker-controlled in the MITM threat
/// model this verifier exists to defeat (rogue AP / ARP / DNS spoof
/// terminating the QUIC/TLS handshake), so cert parsing is delegated to
/// `rustls-webpki` — the same hardened DER/X.509 parser rustls's own default
/// verifier uses — rather than hand-rolled here. `verify_server_cert`
/// requires the presented leaf cert's `SubjectPublicKeyInfo` to be an EXACT
/// byte match for `expected_pubkey` (encoded via `ed25519_spki_der`); the
/// coordinator's cert is generated in `identity_cert` from the SAME Ed25519
/// identity key using the SAME fixed RFC 8410 encoding, so a legitimate
/// coordinator always matches and an impostor's unrelated self-signed cert
/// never does.
///
/// `verify_tls12_signature` / `verify_tls13_signature` matter just as much
/// as the SPKI check above: they verify the `CertificateVerify` handshake
/// message actually proves possession of the private key for `cert` (via
/// `rustls::crypto::verify_tls1{2,3}_signature`, which internally re-parses
/// `cert` and checks the signature against its SPKI). Without this, an
/// attacker could present a cert with byte-for-byte the correct (public,
/// non-secret) pinned SPKI and skip proving they hold the matching private
/// key — `verify_server_cert` alone is not sufficient authentication.
#[derive(Debug)]
pub(super) struct PinnedVerifier {
    pub(super) expected_pubkey: [u8; 32],
    pub(super) mismatch: PinMismatch,
    pub(super) advertised_x25519: AdvertisedX25519,
}

impl rustls::client::danger::ServerCertVerifier for PinnedVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        let cert = webpki::EndEntityCert::try_from(end_entity).map_err(|_| {
            rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding)
        })?;
        let expected_spki = ed25519_spki_der(&self.expected_pubkey);
        if cert.subject_public_key_info().as_ref() != expected_spki.as_slice() {
            let presented = ed25519_pubkey_from_spki(cert.subject_public_key_info().as_ref());
            *self.mismatch.lock().unwrap_or_else(|p| p.into_inner()) = Some(presented);
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::ApplicationVerificationFailure,
            ));
        }
        *self
            .advertised_x25519
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = x25519_from_dns_names(cert.valid_dns_names());
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        ring_default()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Server-side TLS verifier that authenticates a peer's CLIENT certificate for
/// the symmetric mesh (ADR 0079 A1). Unlike [`PinnedVerifier`] (which pins ONE
/// expected identity on the client side), the server accepts ANY well-formed
/// self-signed Ed25519 client cert — it can't know who will dial ahead of time
/// — but *requires* one and verifies the handshake signature, so the presented
/// identity is CRYPTOGRAPHICALLY PROVEN rather than self-asserted. `accept_peer`
/// then reads that authenticated key via [`tls_authenticated_pubkey`] and binds
/// it to the handshake-claimed `PeerId`, closing the hole where the old
/// `with_no_client_auth` server trusted whatever pubkey a peer typed into its
/// `Handshake`.
///
/// `verify_tls1{2,3}_signature` is load-bearing exactly as in `PinnedVerifier`:
/// it proves the client holds the private key for the cert it presented, so an
/// attacker can't replay someone else's (public) cert.
///
/// REVOCATION: identity certs are self-signed and long-lived, so revocation is
/// NOT at the cert layer — it is the peer registry + trust matrix. A compromised
/// or retired key is handled by demoting/removing that `PeerId` (the dispatch
/// matrix then fail-closed-blocks it); cert-level short-lived-credential
/// rotation is a documented later extension (ADR 0079).
#[derive(Debug)]
pub(super) struct MeshClientVerifier;

impl rustls::server::danger::ClientCertVerifier for MeshClientVerifier {
    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        // Self-signed identity certs — no CA roots to advertise.
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::server::danger::ClientCertVerified, rustls::Error> {
        // Accept any cert that parses as a well-formed Ed25519 leaf. The
        // identity *binding* (does this key match the handshake?) is enforced
        // in `accept_peer`; here we only require a structurally valid cert so
        // `tls_authenticated_pubkey` has something to extract. A cert whose
        // SPKI isn't Ed25519 is refused up front.
        let cert = webpki::EndEntityCert::try_from(end_entity).map_err(|_| {
            rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding)
        })?;
        if ed25519_pubkey_from_spki(cert.subject_public_key_info().as_ref()).is_none() {
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::ApplicationVerificationFailure,
            ));
        }
        Ok(rustls::server::danger::ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        ring_default()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Insecure TLS cert verifier — accepts any certificate. Used when
/// no coordinator pubkey pin is configured.
#[derive(Debug)]
pub(super) struct InsecureVerifier;

impl rustls::client::danger::ServerCertVerifier for InsecureVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        ring_default()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// The rustls `CryptoProvider` every P2P TLS config is built with: `ring`,
/// the provider the signature verification in this file also uses.
///
/// Passed explicitly rather than read from the process-wide default. rustls
/// picks a default automatically only when EXACTLY ONE of its `ring` and
/// `aws-lc-rs` features is enabled; the `s3` feature pulls `object_store/aws`,
/// which brings `aws-lc-rs` into the same build, and then `builder()` panics
/// with "Could not automatically determine the process-level CryptoProvider".
/// Installing a process default from a library would instead break an
/// embedder that installs its own afterwards, so the engine never does.
pub(super) fn ring_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(ring_default())
}

/// rustls's `ring` provider, which rustls 0.23.48 deprecates because it has no post-quantum
/// key exchange. Moving to `aws-lc-rs` (a C build) is its own change; until then every use
/// goes through here, so there is one place to switch.
#[allow(deprecated)]
fn ring_default() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}
