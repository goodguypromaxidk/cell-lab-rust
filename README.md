# Cell Lab (Rust Port)

A high-performance open-source PC port of **Cell Lab** written in Rust + `macroquad`, featuring 1:1 Android `.substrate` / `.genome` binary compatibility, multi-threaded spatial physics (up to `500x` warp), and built-in Lua 5.4, GLSL shader, and audio modding.

## Features
- **1:1 Simulation Fidelity:** All 18 cell types, `S1-S4` chemical signals, adhesin physics, Smart Evolution, and species tracking.
- **Campaign & Sandbox:** Full support for all 66 original challenges, tutorials, and hints when paired with your own Android Cell Lab APK assets.
- **Built-In Modding (`./mods/`):**
  - `[VISUAL]` Custom GLSL post-processing shaders (includes **PC Dev Blog Lighting & S1-S4 Bioluminescence**).
  - `[CODE]` Sandboxed Lua 5.4 gameplay & zone physics mods (includes **Air / Water Surface & Underwater Sunlight Falloff**).
  - `[AUDIO]` Drop-in `.wav` / `.ogg` / `.mp3` sound & music packs.

## Building & Running
1. Install [Rust](https://rustup.rs).
2. *(Optional)* Copy `assets/` and `res/raw/` from your own Android Cell Lab APK into `./assets/challenges/` and `./assets/audio/`.
3. Run:
```bash
cargo run --release
```
