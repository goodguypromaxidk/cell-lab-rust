mod audio;
mod cell;
mod challenges_data;
pub mod cell_lab_io;
mod constants;
mod genome;
mod gpu_compute;
mod mods;
mod physics;
mod renderer;
mod spatial_grid;
mod ui;
mod world;

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use audio::{AudioEngine, AudioSlot, MusicTrack};
use constants::*;
use macroquad::prelude::*;
use renderer::Renderer;
use ui::{AppState, MicTool, PlayTab, TempSpeed, UiEngine, WindowAction, COL_BG, COL_HIGHLIGHT, TOP_BAR_H};
use world::World;

fn window_conf() -> Conf {
    let cfg = renderer::AppSettings::load_from_disk();
    Conf {
        window_title: "Cell Lab (Rust)".to_owned(),
        window_width: cfg.window_width.clamp(640, 7680) as i32,
        window_height: cfg.window_height.clamp(480, 4320) as i32,
        fullscreen: cfg.fullscreen,
        high_dpi: false,
        ..Default::default()
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    let mut world = World::new();
    world.init_gpu_compute();
    let mut renderer = Renderer::new();
    let mut ui = UiEngine::new();
    if !world.set_compute_mode(ui.settings.compute_mode) { ui.settings.compute_mode = gpu_compute::ComputeMode::Cpu; }
    let mut audio = AudioEngine::new(&ui.mod_manager);

    // Auto-load any saved .genome files from saves/genomes/ into the Gene Bank
    let saved_genomes = cell_lab_io::load_saved_genomes_from_dir(Path::new("saves/genomes"));
    if !saved_genomes.is_empty() {
        ui.gene_bank.extend(saved_genomes);
    }

    let mut cam_pos = Vec2::ZERO;
    let mut cam_zoom = 1.0f32 / (world.config.dish_radius as f32).max(0.05);
    let mut prev_mouse: Vec2 = mouse_position().into();
    let mut accumulator = 0.0f64;
    let mut prev_speed_mult = ui.temp_speed.multiplier();
    let mut avg_step_secs = 0.0005f64;
    let mut avg_render_secs = 0.002f64;
    let mut food_drop_cooldown = 0.0f32;
    let mut tweezers_cell: Option<u64> = None;
    let mut pending_window_resize: Option<(f32, f32, u8)> = None;

    loop {
        let frame_dt = get_frame_time();
        food_drop_cooldown = (food_drop_cooldown - frame_dt).max(0.0);

        if let Some((rw, rh, delay)) = pending_window_resize {
            if delay <= 1 {
                pending_window_resize = None;
                macroquad::window::request_new_screen_size(rw, rh);
                renderer.invalidate_render_targets();
            } else {
                pending_window_resize = Some((rw, rh, delay - 1));
            }
        }
        if is_key_pressed(KeyCode::F11) {
            let action = ui.toggle_fullscreen();
            apply_window_action(action, &ui.settings, &mut renderer, &mut pending_window_resize);
        }

        if ui.app_state == AppState::Menu {
            tweezers_cell = None;
            ui.update_menu_simulation(frame_dt);
            let out = ui.draw_menu(&mut renderer, &mut world);
            for cue in ui.take_audio_cues() {
                audio.play(cue);
            }
            let desired_music = if ui.app_state == AppState::Menu {
                MusicTrack::Menu
            } else if ui.is_challenge_active() {
                MusicTrack::Challenge
            } else {
                MusicTrack::Experiment
            };
            audio.update(
                frame_dt,
                desired_music,
                ui.settings.master_volume,
                ui.settings.sfx_volume,
                ui.settings.music_volume,
                &ui.mod_manager,
            );

            if let Some(wa) = out.window_action {
                apply_window_action(wa, &ui.settings, &mut renderer, &mut pending_window_resize);
            }
            if out.should_quit {
                break;
            }
            if let Some((cfg, food_cnt, seed_cells, _is_start)) = out.reset_world_to_plate {
                world.reset_plate(cfg, food_cnt, false);
                ui.reset_species_tracker();
                for s in 0..seed_cells {
                    let a = (s as f64) * 2.1;
                    let r = if seed_cells == 1 { 0.0 } else { 0.06 };
                    world.spawn_active_preset(a.cos() * r, a.sin() * r);
                }
                accumulator = 0.0;
                prev_speed_mult = ui.temp_speed.multiplier();
                avg_step_secs = 0.0005;
            }
            if out.fit_camera_requested {
                cam_pos = Vec2::ZERO;
                cam_zoom = 1.0f32 / (world.config.dish_radius as f32).max(0.05);
            }

            prev_mouse = mouse_position().into();
            next_frame().await;
            continue;
        }

        let frame_start = Instant::now();
        world.tick_mutation_events(frame_dt);
        ui.update_species_tracker(&world, frame_dt);

        let sw = screen_width();
        let sh = screen_height().max(1.0);
        let aspect = sw / sh;
        let mouse_px: Vec2 = mouse_position().into();
        let panel_w = ui.active_side_panel_width();
        let ndc_offset_x = panel_w / sw;

        // Track active user input (resting the cursor over the side panel stays idle)
        let mut user_interacted = ui.is_modal_open()
            || tweezers_cell.is_some()
            || mouse_px.distance_squared(prev_mouse) > 0.25
            || is_mouse_button_down(MouseButton::Left)
            || is_mouse_button_down(MouseButton::Right)
            || is_mouse_button_down(MouseButton::Middle)
            || is_mouse_button_pressed(MouseButton::Left)
            || is_mouse_button_pressed(MouseButton::Right)
            || is_mouse_button_pressed(MouseButton::Middle);

        if !ui.is_modal_open() {
            if is_key_pressed(KeyCode::Space) {
                ui.temp_speed = match ui.temp_speed {
                    TempSpeed::Freeze => TempSpeed::Observe,
                    _ => TempSpeed::Freeze,
                };
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::F1) {
                ui.play_tab = PlayTab::Substrate;
                ui.close_dropdown();
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::F2) {
                ui.play_tab = PlayTab::Microscope;
                ui.close_dropdown();
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::F3) {
                ui.play_tab = PlayTab::Genome;
                ui.close_dropdown();
                ui.mark_preview_dirty();
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::F4) {
                ui.play_tab = PlayTab::Species;
                ui.close_dropdown();
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::Key1) {
                world.set_preset(0);
                ui.mark_preview_dirty();
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::Key2) {
                world.set_preset(1);
                ui.mark_preview_dirty();
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::Key3) {
                world.set_preset(2);
                ui.mark_preview_dirty();
                user_interacted = true;
            }
            if is_key_pressed(KeyCode::R) {
                cam_pos = Vec2::ZERO;
                cam_zoom = 1.0f32 / (world.config.dish_radius as f32).max(0.05);
                user_interacted = true;
            }

            let pan_speed = (1.1 / cam_zoom) * frame_dt;
            if is_key_down(KeyCode::W) || is_key_down(KeyCode::Up) {
                cam_pos.y += pan_speed;
                ui.track_selected_cell = false;
                user_interacted = true;
            }
            if is_key_down(KeyCode::S) || is_key_down(KeyCode::Down) {
                cam_pos.y -= pan_speed;
                ui.track_selected_cell = false;
                user_interacted = true;
            }
            if is_key_down(KeyCode::A) || is_key_down(KeyCode::Left) {
                cam_pos.x -= pan_speed;
                ui.track_selected_cell = false;
                user_interacted = true;
            }
            if is_key_down(KeyCode::D) || is_key_down(KeyCode::Right) {
                cam_pos.x += pan_speed;
                ui.track_selected_cell = false;
                user_interacted = true;
            }
        }

        if ui.track_selected_cell {
            if let Some(sel_idx) = ui.selected_cell.and_then(|id| world.cell_index_by_id(id)) {
                if let Some(c) = world.cells.get(sel_idx) {
                    cam_pos =
                        cam_pos.lerp(vec2(c.x as f32, c.y as f32), (10.0 * frame_dt).min(1.0));
                }
            }
        }

        let pointer_in_ui = ui.blocks_world_pointer(mouse_px);

        let cam = Camera2D {
            target: cam_pos,
            zoom: vec2(cam_zoom / aspect, cam_zoom),
            offset: vec2(ndc_offset_x, 0.0),
            ..Default::default()
        };

        if !pointer_in_ui && is_mouse_button_down(MouseButton::Middle) {
            let w_prev = cam.screen_to_world(prev_mouse);
            let w_curr = cam.screen_to_world(mouse_px);
            cam_pos += w_prev - w_curr;
            ui.track_selected_cell = false;
        }

        let (_, wheel_y) = mouse_wheel();
        if !pointer_in_ui && wheel_y != 0.0 {
            user_interacted = true;
            let before = cam.screen_to_world(mouse_px);
            let factor = if wheel_y > 0.0 { 1.15 } else { 1.0 / 1.15 };
            let min_zoom = (0.35 / (world.config.dish_radius as f32).max(0.05)).min(0.15);
            cam_zoom = (cam_zoom * factor).clamp(min_zoom, 160.0);
            let new_cam = Camera2D {
                target: cam_pos,
                zoom: vec2(cam_zoom / aspect, cam_zoom),
                offset: vec2(ndc_offset_x, 0.0),
                ..Default::default()
            };
            let after = new_cam.screen_to_world(mouse_px);
            cam_pos += before - after;
        }

        let active_cam = Camera2D {
            target: cam_pos,
            zoom: vec2(cam_zoom / aspect, cam_zoom),
            offset: vec2(ndc_offset_x, 0.0),
            ..Default::default()
        };

        clear_background(COL_BG);
        set_camera(&active_cam);

        let c0 = active_cam.screen_to_world(Vec2::ZERO);
        let c1 = active_cam.screen_to_world(vec2(sw, sh));
        let min_x = c0.x.min(c1.x);
        let max_x = c0.x.max(c1.x);
        let min_y = c0.y.min(c1.y);
        let max_y = c0.y.max(c1.y);
        let px_per_world = sw / (max_x - min_x).max(1e-5);

        renderer.set_visual_settings(ui.settings.visual);
        renderer.sync_lighting_mod(ui.mod_manager.active_lighting_shader());
        let mod_draw_cmds = if ui.mod_manager.has_active_code_mods() {
            let draw_ctx = world.build_mod_context(false);
            let cmds = ui.mod_manager.run_code_on_draw(&draw_ctx);
            ui.drain_mod_toasts();
            cmds
        } else {
            Vec::new()
        };
        let visible_cells = renderer.draw_world_highlighted_with_lighting_and_mod_draw(
            &world,
            Some(&active_cam),
            vec2(min_x, min_y),
            vec2(max_x, max_y),
            px_per_world,
            ui.highlighted_species_ptrs(),
            ui.mod_manager.active_lighting(),
            &mod_draw_cmds,
        );
        renderer.draw_mutation_rings(&world, vec2(min_x, min_y), vec2(max_x, max_y), px_per_world);

        if let Some(sel_idx) = ui.selected_cell.and_then(|id| world.cell_index_by_id(id)) {
            if let Some(cell) = world.cells.get(sel_idx) {
                let r = (cell.radius as f32) * 1.38;
                let ring_w = (2.2 / px_per_world).max(0.0014);
                draw_circle_lines(cell.x as f32, cell.y as f32, r, ring_w, COL_HIGHLIGHT);
            }
        }

        set_default_camera();
        renderer.draw_mutation_popups(&world, &active_cam, panel_w, TOP_BAR_H, sw, sh);
        let ui_out = ui.draw_playing_ui(&mut renderer, &mut world, visible_cells);

        if let Some(wa) = ui_out.window_action {
            apply_window_action(wa, &ui.settings, &mut renderer, &mut pending_window_resize);
            user_interacted = true;
        }
        if ui_out.fit_camera_requested {
            cam_pos = Vec2::ZERO;
            cam_zoom = 1.0f32 / (world.config.dish_radius as f32).max(0.05);
            accumulator = 0.0;
            user_interacted = true;
        }
        if let Some((cfg, food_cnt, seed_cells, _is_start)) = ui_out.reset_world_to_plate {
            world.reset_plate(cfg, food_cnt, false);
            ui.reset_species_tracker();
            for s in 0..seed_cells {
                let a = (s as f64) * 2.1;
                let r = if seed_cells == 1 { 0.0 } else { 0.06 };
                world.spawn_active_preset(a.cos() * r, a.sin() * r);
            }
            accumulator = 0.0;
            avg_step_secs = 0.0005;
            tweezers_cell = None;
            user_interacted = true;
        }
        if ui_out.sterilize_requested {
            if let Some(cidx) = ui.active_challenge {
                let mut dummy_out = ui::UiOutput::default();
                ui.start_challenge_by_idx(cidx, &mut world, &mut dummy_out);
                if let Some((cfg, food, seeds, _clear_cells)) = dummy_out.reset_world_to_plate {
                    world.reset_plate(cfg, food, seeds > 0);
                }
                if dummy_out.fit_camera_requested {
                    cam_pos = Vec2::ZERO;
                    cam_zoom = 1.0f32 / (world.config.dish_radius as f32).max(0.05);
                }
            } else {
                world.clear();
            }
            ui.reset_species_tracker();
            accumulator = 0.0;
            avg_step_secs = 0.0005;
            tweezers_cell = None;
            user_interacted = true;
        }
        if ui_out.load_cell_to_genome {
            if let Some(sel_idx) = ui.selected_cell.and_then(|id| world.cell_index_by_id(id)) {
                if let Some(cell) = world.cells.get(sel_idx) {
                    let mut g = (*cell.genome).clone();
                    g.initial_mode = cell.mode_idx.min(MAX_MODES - 1);
                    let edit_mode = g.initial_mode;
                    world.load_working_genome(Arc::new(g));
                    ui.edit_mode = edit_mode;
                    ui.play_tab = PlayTab::Genome;
                    ui.close_dropdown();
                    ui.mark_preview_dirty();
                }
            }
            user_interacted = true;
        }

        let mouse_world = active_cam.screen_to_world(mouse_px);
        let mx = mouse_world.x as f64;
        let my = mouse_world.y as f64;

        if !ui_out.ui_consumed_mouse {
            if is_mouse_button_pressed(MouseButton::Right)
                || (is_mouse_button_down(MouseButton::Right) && food_drop_cooldown <= 0.0)
            {
                if ui.can_use_tool(MicTool::CellBoost) {
                    world.drop_food(mx, my, world.config.nutrient_size.max(FOOD_DROP_MASS));
                } else if is_mouse_button_pressed(MouseButton::Right) {
                    ui.set_toast("Food drop / feeding is disabled in this challenge", true);
                }
                food_drop_cooldown = 0.04;
            }

            match ui.mic_tool {
                MicTool::CellSynthesizer => {
                    if is_mouse_button_pressed(MouseButton::Left) {
                        if ui.try_place_challenge_cell(&mut world, mx, my) {
                            audio.play(AudioSlot::PlaceCell);
                        }
                    }
                }
                MicTool::OpticalTweezers => {
                    if !ui.can_use_tool(MicTool::OpticalTweezers) {
                        if is_mouse_button_pressed(MouseButton::Left) {
                            ui.set_toast("Optical tweezers tool is disabled in this challenge", true);
                        }
                        tweezers_cell = None;
                    } else if is_mouse_button_pressed(MouseButton::Left) {
                        tweezers_cell = find_nearest_cell(&world, mx, my, 0.06);
                        if tweezers_cell.is_some() {
                            audio.play(AudioSlot::SelectCell);
                        }
                    }
                    if is_mouse_button_down(MouseButton::Left) {
                        if let Some(tid) = tweezers_cell {
                            if let Some(idx) = world.cell_index_by_id(tid) {
                                let dr =
                                    (world.config.dish_radius - world.cells[idx].radius).max(0.0);
                                let mut tx = mx;
                                let mut ty = my;
                                let d2 = tx * tx + ty * ty;
                                if d2 > dr * dr && d2 > 1e-12 {
                                    let scale = dr / d2.sqrt();
                                    tx *= scale;
                                    ty *= scale;
                                }
                                if ui.temp_speed == TempSpeed::Freeze {
                                    world.cells[idx].x = tx;
                                    world.cells[idx].y = ty;
                                    world.cells[idx].vx = 0.0;
                                    world.cells[idx].vy = 0.0;
                                } else {
                                    let dx = tx - world.cells[idx].x;
                                    let dy = ty - world.cells[idx].y;
                                    if dx * dx + dy * dy < 0.25 {
                                        world.cells[idx].vx = dx * 18.0;
                                        world.cells[idx].vy = dy * 18.0;
                                    } else {
                                        tweezers_cell = None;
                                    }
                                }
                            } else {
                                tweezers_cell = None;
                            }
                        }
                    } else {
                        tweezers_cell = None;
                    }
                }
                MicTool::CellBoost => {
                    if is_mouse_button_pressed(MouseButton::Left)
                        || (is_mouse_button_down(MouseButton::Left) && food_drop_cooldown <= 0.0)
                    {
                        if ui.can_use_tool(MicTool::CellBoost) {
                            if !world.boost_near(mx, my, 0.04, 0.06) {
                                world.drop_food(mx, my, FOOD_DROP_MASS * 1.5);
                            }
                        } else if is_mouse_button_pressed(MouseButton::Left) {
                            ui.set_toast(
                                "Cell boost / feeding is disabled in this challenge",
                                true,
                            );
                        }
                        food_drop_cooldown = 0.05;
                    }
                }
                MicTool::CellDiagnostics => {
                    if is_mouse_button_pressed(MouseButton::Left) {
                        let prev = ui.selected_cell;
                        let picked = find_nearest_cell(&world, mx, my, 0.05);
                        ui.selected_cell = picked;
                        if picked.is_some() {
                            audio.play(AudioSlot::SelectCell);
                        } else if prev.is_some() {
                            audio.play(AudioSlot::DeselectCell);
                        }
                    }
                }
                MicTool::CellRemoval => {
                    if is_mouse_button_down(MouseButton::Left) {
                        if !ui.can_use_tool(MicTool::CellRemoval) {
                            if is_mouse_button_pressed(MouseButton::Left) {
                                ui.set_toast(
                                    "Cell removal tool is disabled in this challenge",
                                    true,
                                );
                            }
                        } else if ui.active_challenge_max_removed().map_or(false, |lim| ui.challenge_removed_cells >= lim) {
                            if is_mouse_button_pressed(MouseButton::Left) {
                                let lim = ui.active_challenge_max_removed().unwrap_or(0);
                                ui.set_toast(
                                    format!("Removal limit reached ({}/{})", ui.challenge_removed_cells, lim),
                                    true,
                                );
                            }
                        } else if let Some(id) = find_nearest_cell(&world, mx, my, 0.03) {
                            if ui.selected_cell == Some(id) {
                                ui.selected_cell = None;
                            }
                            if tweezers_cell == Some(id) {
                                tweezers_cell = None;
                            }
                            if let Some(idx) = world.cell_index_by_id(id) {
                                world.remove_cell(idx);
                                ui.challenge_removed_cells += 1;
                            }
                        }
                    }
                }
            }
        } else {
            tweezers_cell = None;
        }

        for cue in ui.take_audio_cues() {
            audio.play(cue);
        }

        let render_elapsed = frame_start.elapsed().as_secs_f64();
        avg_render_secs = avg_render_secs * 0.85 + render_elapsed * 0.15;

        let speed_mult = ui.temp_speed.multiplier();
        if (speed_mult - prev_speed_mult).abs() > 1e-6 {
            accumulator = 0.0;
            prev_speed_mult = speed_mult;
        }

        let mut target_frame_secs = 0.0f64;
        if speed_mult > 0.0 {
            let dt_cap = if speed_mult >= 20.0 {
                if world.cells.len() >= 1500 {
                    target_frame_secs = 1.0 / 60.0;
                }
                0.050f64
            } else {
                SPIRAL_CAP_DT.max(0.016)
            };
            let frame_budget = 0.016f64;
            let step_budget = (frame_budget - render_elapsed).clamp(0.002, 0.012);

            if !ui.mod_manager.has_active_code_mods() {
                world.active_zone_physics = None;
                world.record_code_divide_events = false;
                world.record_code_die_events = false;
                world.pending_divide_events.clear();
                world.pending_die_events.clear();
            } else if !ui.mod_manager.needs_per_substep_step() {
                world.record_code_divide_events = false;
                world.record_code_die_events = false;
                world.pending_divide_events.clear();
                world.pending_die_events.clear();
                let ctx = world.build_mod_context(false);
                let fx = ui.mod_manager.run_code_on_step(SIM_DT, &ctx);
                world.active_zone_physics = fx.zone_physics;
                ui.apply_mod_effects(&mut world, fx);
                ui.drain_mod_toasts();
            }
            let per_substep_lua = ui.mod_manager.needs_per_substep_step();

            let max_substeps =
                ((speed_mult * dt_cap / FIXED_DT).ceil() as usize + 8).clamp(12, 8000);
            accumulator += (frame_dt as f64).min(dt_cap) * speed_mult;

            let mut substeps = 0usize;
            let step_start = Instant::now();
            while accumulator >= FIXED_DT && substeps < max_substeps {
                let elapsed = if substeps == 0 {
                    0.0
                } else {
                    step_start.elapsed().as_secs_f64()
                };
                if substeps > 0 && (elapsed >= step_budget || frame_start.elapsed().as_secs_f64() >= frame_budget) {
                    accumulator = 0.0;
                    break;
                }
                let remaining = step_budget - elapsed;
                let live_step = if substeps == 0 { avg_step_secs } else { (elapsed / substeps as f64).max(1e-6) };
                if substeps > 0 && remaining < live_step * 0.5 {
                    accumulator = 0.0;
                    break;
                }

                let chunk = if substeps == 0 || world.cells.len() > 1500 || world.config.radiation > 0.05 {
                    1
                } else {
                    let affordable = (remaining / live_step).floor() as usize;
                    let max_for_time = (0.004 / live_step).floor() as usize;
                    let needed = (accumulator / FIXED_DT).floor() as usize;
                    affordable.min(max_for_time).min(max_substeps - substeps).min(needed).clamp(1, 16)
                };

                let mut time_exceeded = false;
                if !per_substep_lua {
                    for _ in 0..chunk {
                        if substeps > 0 && (step_start.elapsed().as_secs_f64() >= step_budget || frame_start.elapsed().as_secs_f64() >= frame_budget) {
                            time_exceeded = true;
                            break;
                        }
                        world.step(FIXED_DT);
                        accumulator -= FIXED_DT;
                        substeps += 1;
                    }
                } else {
                    for _ in 0..chunk {
                        if substeps > 0 && (step_start.elapsed().as_secs_f64() >= step_budget || frame_start.elapsed().as_secs_f64() >= frame_budget) {
                            time_exceeded = true;
                            break;
                        }
                        let need_snap = ui.mod_manager.needs_cell_snapshot();
                        world.record_code_divide_events = ui.mod_manager.needs_divide_events();
                        world.record_code_die_events = ui.mod_manager.needs_die_events();
                        let ctx = world.build_mod_context(need_snap);
                        let fx = ui.mod_manager.run_code_on_step(SIM_DT, &ctx);
                        world.active_zone_physics = fx.zone_physics;
                        ui.apply_mod_effects(&mut world, fx);

                        world.step(FIXED_DT);

                        if !world.pending_divide_events.is_empty() {
                            let evs = std::mem::take(&mut world.pending_divide_events);
                            let post_ctx = world.build_mod_context(false);
                            let div_fx = ui.mod_manager.run_code_on_cell_divide(&evs, &post_ctx);
                            ui.apply_mod_effects(&mut world, div_fx);
                        }
                        if !world.pending_die_events.is_empty() {
                            let evs = std::mem::take(&mut world.pending_die_events);
                            let post_ctx = world.build_mod_context(false);
                            let die_fx = ui.mod_manager.run_code_on_cell_die(&evs, &post_ctx);
                            ui.apply_mod_effects(&mut world, die_fx);
                        }

                        accumulator -= FIXED_DT;
                        substeps += 1;
                    }
                    ui.drain_mod_toasts();
                }
                if time_exceeded {
                    accumulator = 0.0;
                    break;
                }
            }

            if substeps > 0 {
                let step_elapsed = step_start.elapsed().as_secs_f64();
                let sample = (step_elapsed / substeps as f64).clamp(1e-6, 0.05);
                avg_step_secs = avg_step_secs * 0.8 + sample * 0.2;
            }
            if substeps >= max_substeps {
                accumulator = 0.0;
            }
        } else {
            accumulator = 0.0;
        }
        // Pace idle fast-forward frames so fast dishes don't waste CPU on 160+ FPS redraws
        if target_frame_secs > 0.0 {
            let total_elapsed = frame_start.elapsed().as_secs_f64();
            let sleep_secs = target_frame_secs - total_elapsed;
            if sleep_secs > 0.002 {
                std::thread::sleep(Duration::from_secs_f64(sleep_secs - 0.0015));
            }
            while frame_start.elapsed().as_secs_f64() < target_frame_secs {
                std::hint::spin_loop();
            }
        }

        world.sync_from_gpu();
        world.split_occurred_since_poll = false;
        if ui.selected_cell.map_or(false, |id| world.cell_index_by_id(id).is_none()) {
            ui.selected_cell = None;
            audio.play(AudioSlot::DeselectCell);
        }
        for cue in ui.take_audio_cues() {
            audio.play(cue);
        }
        let desired_music = if ui.app_state == AppState::Menu {
            MusicTrack::Menu
        } else if ui.is_challenge_active() {
            MusicTrack::Challenge
        } else {
            MusicTrack::Experiment
        };
        audio.update(
            frame_dt,
            desired_music,
            ui.settings.master_volume,
            ui.settings.sfx_volume,
            ui.settings.music_volume,
            &ui.mod_manager,
        );

        prev_mouse = mouse_px;
        next_frame().await;
    }
}

fn apply_window_action(
    action: WindowAction,
    settings: &renderer::AppSettings,
    renderer: &mut Renderer,
    pending_resize: &mut Option<(f32, f32, u8)>,
) {
    match action {
        WindowAction::SetFullscreen(true) => {
            *pending_resize = None;
            macroquad::window::set_fullscreen(true);
            renderer.invalidate_render_targets();
        }
        WindowAction::SetFullscreen(false) => {
            macroquad::window::set_fullscreen(false);
            // Wait 2 frames so the OS finishes restoring the overlapped window frame before resizing.
            *pending_resize = Some((
                settings.window_width.clamp(640, 7680) as f32,
                settings.window_height.clamp(480, 4320) as f32,
                2,
            ));
            renderer.invalidate_render_targets();
        }
        WindowAction::SetWindowedSize { width, height } => {
            if !settings.fullscreen {
                *pending_resize = None;
                macroquad::window::request_new_screen_size(
                    width.clamp(640, 7680) as f32,
                    height.clamp(480, 4320) as f32,
                );
                renderer.invalidate_render_targets();
            }
        }
    }
}

fn find_nearest_cell(world: &World, x: f64, y: f64, max_dist: f64) -> Option<u64> {
    let mut best: Option<(u64, f64)> = None;
    for c in &world.cells {
        if c.dead {
            continue;
        }
        let dx = c.x - x;
        let dy = c.y - y;
        let d = (dx * dx + dy * dy).sqrt();
        let reach = c.radius.max(max_dist * 0.4) + max_dist * 0.6;
        if d <= reach && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((c.id, d));
        }
    }
    best.map(|(id, _)| id)
}