# Cell Lab (Unofficial Rust PC Port)

> **Disclaimer & Credit:** This is an **unofficial, fan-made open-source PC port** of **Cell Lab: Evolution Sandbox**, **https://cell-lab.net/** originally created by **Petter Säterskog**. This project is not affiliated with, endorsed by, or maintained by Petter Säterskog—all credit for the original game design, simulation mechanics, and concept belongs to him.

A high-performance open-source PC port of **Cell Lab** written in Rust + `macroquad`, featuring 1:1 Android `.substrate` / `.genome` binary compatibility, multi-threaded spatial physics (up to `500x` warp), and built-in Lua 5.4, GLSL shader, and audio modding.

## Features
- **1:1 Simulation Fidelity:** All 18 cell types, `S1-S4` chemical signals, adhesin physics, Smart Evolution, and species tracking.
- **Campaign & Sandbox:** Full support for all 66 original challenges, tutorials, and hints when paired with your own Android Cell Lab APK assets.
- **Built-In Modding (`./mods/`):**
  - `[VISUAL]` **PC Dev Blog Lighting & S1-S4 Bioluminescence** (`mods/pc_dev_lighting/`): Directional shadows, bloom/glow, and customizable `S1-S4` chemical signal lighting.
  - `[CODE]` **Air / Water Surface & Underwater Sunlight Falloff** (`mods/air_water_surface/`): Two-zone buoyancy/viscosity physics, water/air food spawn zones, and exponential underwater light attenuation affecting Photocyte growth.
  - `[AUDIO]` Drop-in `.wav` / `.ogg` / `.mp3` sound & music packs.

## Building & Running
1. Install [Rust](https://rustup.rs).
2. *(Optional)* Copy `assets/` and `res/raw/` from your own Android Cell Lab APK into `./assets/challenges/` and `./assets/audio/`.
3. Run:
```bash
cargo run --release
```

## AI Assistance Disclosure
AI tools were used during the development of this project to assist with Rust code generation, GLSL shader & Lua 5.4 modding integration, and debugging.

