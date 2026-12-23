# Cell Lab (Unofficial Rust PC Port)

> **Disclaimer & Credit:** This is an **unofficial, fan-made open-source PC port** of **Cell Lab: Evolution Sandbox**, **https://cell-lab.net/** originally created by **Petter Säterskog**. This project is not affiliated with, endorsed by, or maintained by Petter Säterskog—all credit for the original game design, simulation mechanics, and concept belongs to him.

A high-performance open-source PC port of **Cell Lab** written in Rust + `macroquad`, featuring 1:1 Android `.substrate` / `.genome` binary compatibility, multi-threaded spatial physics (up to `500x` warp), and built-in Lua 5.4, GLSL shader, and audio modding.

## Quick Play (No Rust Required)
1. Download **CellLabRust_v2_Windows.zip** from the [Releases](https://github.com) page.
2. Extract the `.zip` into any folder and double-click **`celllabrust_v2.exe`**.
3. *(Optional)* Copy `assets/` and `res/raw/` from your own Android Cell Lab APK into `./assets/challenges/` and `./assets/audio/` to unlock the 66 original campaign levels and soundtrack. (--still work in profress--)

## Features
- **1:1 Simulation Fidelity:** All 18 cell types, `S1-S4` chemical signals, adhesin physics, Smart Evolution, and species tracking.
- **Built-In Modding (`./mods/`):**
  - `[VISUAL]` **PC Dev Blog Lighting & S1-S4 Bioluminescence** (`mods/pc_dev_lighting/`): Directional shadows, bloom/glow, and customizable `S1-S4` chemical signal lighting.
  - `[CODE]` **Air / Water Surface & Underwater Sunlight Falloff** (`mods/air_water_surface/`): Two-zone buoyancy/viscosity physics, water/air food spawn zones, and exponential underwater light attenuation affecting Photocyte growth.
  - `[AUDIO]` Drop-in `.wav` / `.ogg` / `.mp3` sound & music packs.

## How to Make Mods (No Compiler Needed)
Create a new folder inside `./mods/<your_mod>/` containing a `mod.toml` file and click **Refresh** in the in-game **Mods** tab:
- **Lua Gameplay Mod (`type = "code"`):** Add `mod.lua` with `on_start()`, `on_step(dt)`, and `on_draw()` hooks plus `[[params]]` entries in `mod.toml` to auto-generate in-game sliders.
- **Shader Mod (`type = "visual"`):** Add a custom GLSL fragment shader.
- **Audio Pack (`type = "audio"`):** Drop replacement `.wav`, `.ogg`, or `.mp3` files matching slot names (`place_cell`, `select_cell`, `deselect_cell`, `sterilize`, `win`, `menu`, `experiment_song`, `challenge_song`).

## Building from Source
1. Install [Rust](https://rustup.rs).
2. Run `cargo run --release`.

## AI Assistance Disclosure
AI tools were used during the development of this project to assist with Rust code generation, GLSL shader & Lua 5.4 modding integration, and debugging.

