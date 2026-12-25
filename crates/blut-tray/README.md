# blut-tray

The BLUT GPU handoff in the desktop's tray: take the GPU from a training job
at its next checkpoint or now, and give it back. A StatusNotifierItem (KDE
Plasma, also on Wayland, and any desktop with an SNI host), built on `ksni`
over pure-Rust D-Bus.

```
blut-tray [--cli PATH] [--interval SECS] [--morning HH:MM] [--once]
```

It reads `blut host presence show --json` and acts with `blut host presence
set|clear`; it links nothing of the engine and never touches a job itself.
The menu, the states and how to start it at login
(`contrib/desktop/blut-tray.desktop`): docs/HOST_SCHEDULING.md, PT-GPU-UI.

A standalone workspace, like `blut-track` and `blut-metrics`: the engine
never links it. Not published.
