# blut-store-s3

`blut-store-s3` is the S3 remote tier for the BLUT node cache (#143). With it,
`BLUT_REMOTE_CACHE=s3://bucket[/prefix]` works against any S3-compatible
endpoint (AWS S3, Cloudflare R2, MinIO). It is a sidecar crate: the engine links
no network client for its pluggable cache stores, and the charter forbids loading
plugins at run time. A binary that wants the tier links this crate and registers
the backend in code:

```rust
let mut reg = blut::framework::Registry::new();
reg.register_store_backend(Box::new(blut_store_s3::S3Backend::default()));
```

A backend registered for `s3` takes precedence over the engine's own built-in
`s3` feature.

## Configuration

Configuration comes only from the `AWS_*` environment, the same variables the AWS
CLI reads: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`,
`AWS_REGION`, `AWS_ENDPOINT` (or `AWS_ENDPOINT_URL`), and the other names that
`object_store`'s `AmazonS3ConfigKey` accepts. The URL holds the bucket and an
optional key prefix, nothing else. A URL with credentials, a port, a query or a
fragment is refused, and the error message does not repeat the URL. A plain
`http://` endpoint is refused unless `AWS_ALLOW_HTTP=true`.

Credentials are never printed. The tier shows its location as `s3://<bucket>/…`.
In every error it returns, the values of credential variables are replaced by
`<redacted>`. A credential variable is any `AWS_*` name that contains `KEY`,
`SECRET`, `TOKEN`, `PASSWORD` or `CREDENTIAL`.

## Layout

The engine passes a cache prefix (`cache` or `cache/<tenant>`). A key
`v1/<namespace>/<hex>` under that prefix is stored at
`<URL path>/<cache prefix>/v1/<namespace>/<hex>`. Each object is wrapped in the
engine's own envelope, the same layout the engine's built-in `s3` feature writes,
so binaries built either way can share one bucket.

## Endpoint requirements

Objects are written with a create-only `PUT` (`If-None-Match: *`), so a
concurrent writer can never replace an existing object. AWS S3, Cloudflare R2 and
MinIO support this. Backblaze B2 does not, and the tier's error says so. Each
object is written in a single `PUT`, which S3 limits to 5 GiB.

## Tests

```bash
cargo test --locked --manifest-path crates/blut-store-s3/Cargo.toml
```

The unit tests need no network. They run the engine's store conformance suite
(`blut::framework::store_backend::conformance`) against `object_store`'s
in-memory and local-filesystem stores, using the same adapter as a real tier.

The live test is ignored by default. Even with `--ignored`, it is skipped unless
`BLUT_REQUIRE_S3_LIVE` is set. It writes under a fresh scratch prefix and deletes
everything under that prefix afterwards, whether it passes or fails:

```bash
BLUT_REQUIRE_S3_LIVE=1 BLUT_S3_LIVE_URL=s3://bucket/scratch \
  secrets run -- cargo test --manifest-path crates/blut-store-s3/Cargo.toml -- --ignored
```
