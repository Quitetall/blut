Fixture job directories for tests/recover_reboot.rs (#142, P142-durable).

Every job ran in boot `boot-before`; the test runs recovery as boot
`boot-after` (`BLUT_BOOT_ID`). When a job is copied into the sandbox, `<DIR>`
becomes the sandbox work directory, `<BINARY>` the test binary and
`<CODE_IDENTITY>` the test process's code identity.

| job | state | what it shows |
|---|---|---|
| `...001` | running | `build` waits for admission (`stage_held`): requeue |
| `...002` | running | `lint` is held by a pause record: restore-paused |
| `...003` | running | `fetch` done, `train` (at-least-once) running: relaunch |
| `...004` | running | `deploy` (at-most-once) running: fail |
| `...005` | running | driver of boot `boot-after` (this boot): not recovery's |
| `...006` | done | finished: not recovery's |

`blut-recover.service` is the golden of `blut queue install-recovery`, with
`<BINARY>` for the test binary and `<ROOT>` for the sandbox.
