$ErrorActionPreference = 'Stop'

function Replace-Exact {
    param(
        [string]$path,
        [string]$label,
        [string]$old,
        [string]$new
    )
    if (-not (Test-Path -LiteralPath $path)) {
        throw "File not found: $path"
    }
    $text = [System.IO.File]::ReadAllText($path)
    $text = ($text.TrimStart([char]0xFEFF) -replace "`r`n", "`n" -replace "`r", "`n") -replace "[ \t]+\n", "`n"
    $oldN = ($old -replace "`r`n", "`n" -replace "`r", "`n") -replace "[ \t]+\n", "`n"
    $newN = $new -replace "`r`n", "`n" -replace "`r", "`n"
    if (-not $text.Contains($oldN)) {
        throw "Pattern not found for [$label] in $path"
    }
    $count = [regex]::Matches($text, [regex]::Escape($oldN)).Count
    if ($count -ne 1) {
        throw "Expected exactly 1 match for [$label] in $path, found $count"
    }
    $text = $text.Replace($oldN, $newN)
    $text = $text -replace "\n", "`r`n"
    [System.IO.File]::WriteAllText($path, $text, [System.Text.UTF8Encoding]::new($false))
    Write-Host "OK: $label"
}

# ==============================================================================
# 1. src/genome.rs
# ==============================================================================
Replace-Exact "src/genome.rs" "genome.rs: SignalOutput::eval allow +/-320 before summing" @'
        (raw.clamp(-1.0, 1.0)) * 20.0
    }
}
'@ @'
        raw * 20.0
    }
}
'@

Replace-Exact "src/genome.rs" "genome.rs: Mode add stem_path1_mode / stem_path2_mode" @'
    // Stemocyte differentiation thresholds (`Gene.t[5]`, `Gene.t[6]`, default reads S1 & S2)
    pub stem_signal1: SignalParam,
    pub stem_signal2: SignalParam,
'@ @'
    // Stemocyte differentiation target modes (`Gene.u[0]`, `Gene.u[1]`) & thresholds (`Gene.t[5]`, `Gene.t[6]`)
    pub stem_path1_mode: usize,
    pub stem_path2_mode: usize,
    pub stem_signal1: SignalParam,
    pub stem_signal2: SignalParam,
'@

Replace-Exact "src/genome.rs" "genome.rs: Mode::default init stem_path1_mode / stem_path2_mode" @'
            cilia_left: 0.0,
            cilia_right: 0.0,
            stem_signal1: SignalParam::linear(0, 1.0, 0.0),
            stem_signal2: SignalParam::linear(1, 1.0, 0.0),
'@ @'
            cilia_left: 0.0,
            cilia_right: 0.0,
            stem_path1_mode: 0,
            stem_path2_mode: 0,
            stem_signal1: SignalParam::linear(0, 1.0, 0.0),
            stem_signal2: SignalParam::linear(1, 1.0, 0.0),
'@

Replace-Exact "src/genome.rs" "genome.rs: Genome::random init stem_path1_mode / stem_path2_mode" @'
                cilia_left: rng.next_signed(),
                cilia_right: rng.next_signed(),
                sense_type: rng.next_usize(6) as u8,
'@ @'
                cilia_left: rng.next_signed(),
                cilia_right: rng.next_signed(),
                stem_path1_mode: rng.next_usize(MAX_MODES),
                stem_path2_mode: rng.next_usize(MAX_MODES),
                sense_type: rng.next_usize(6) as u8,
'@

Replace-Exact "src/genome.rs" "genome.rs: collect_active_modes follow Stemocyte and Virocyte targets" @'
            let c2 = self.modes[m].child2_mode.min(MAX_MODES - 1);
            if !seen[c2] {
                seen[c2] = true;
                stack[top] = c2;
                top += 1;
            }
        }
'@ @'
            let c2 = self.modes[m].child2_mode.min(MAX_MODES - 1);
            if !seen[c2] {
                seen[c2] = true;
                stack[top] = c2;
                top += 1;
            }
            if self.modes[m].cell_type == CellType::Stemocyte {
                let s1 = self.modes[m].stem_path1_mode.min(MAX_MODES - 1);
                if !seen[s1] {
                    seen[s1] = true;
                    stack[top] = s1;
                    top += 1;
                }
                let s2 = self.modes[m].stem_path2_mode.min(MAX_MODES - 1);
                if !seen[s2] {
                    seen[s2] = true;
                    stack[top] = s2;
                    top += 1;
                }
            }
            if self.modes[m].cell_type == CellType::Virocyte {
                let cp = self.modes[m].copy_from_mode.min(MAX_MODES - 1);
                if !seen[cp] {
                    seen[cp] = true;
                    stack[top] = cp;
                    top += 1;
                }
            }
        }
'@

Replace-Exact "src/genome.rs" "genome.rs: mutate arm 22 supports Stemocyte u[0]/u[1]" @'
                22 => {
                    let next = rng.next_usize(MAX_MODES);
                    mode.copy_from_mode = next;
                    self.modes[next].active = true;
                }
'@ @'
                22 => {
                    let next = rng.next_usize(MAX_MODES);
                    if mode.cell_type == CellType::Stemocyte {
                        if rng.next_usize(2) == 0 {
                            mode.stem_path1_mode = next;
                        } else {
                            mode.stem_path2_mode = next;
                        }
                    } else {
                        mode.copy_from_mode = next;
                    }
                    self.modes[next].active = true;
                }
'@

Replace-Exact "src/genome.rs" "genome.rs: preset_stemocyte_metamorphosis uses stem_path1_mode / stem_path2_mode" @'
    g.modes[2] = Mode {
        color: [0.76, 0.88, 0.96],
        split_mass: 0.40,
        child1_mode: 3, // S1 > 0.5 -> Photocyte
        child2_mode: 4, // S2 > 0.5 -> Flagellocyte
        stem_signal1: SignalParam::linear(0, 1.0, 0.0),
        stem_signal2: SignalParam::linear(1, 1.0, 0.0),
'@ @'
    g.modes[2] = Mode {
        color: [0.76, 0.88, 0.96],
        split_mass: 0.40,
        stem_path1_mode: 3, // S1 > 0.5 -> Photocyte
        stem_path2_mode: 4, // S2 > 0.5 -> Flagellocyte
        stem_signal1: SignalParam::linear(0, 1.0, 0.0),
        stem_signal2: SignalParam::linear(1, 1.0, 0.0),
'@

# ==============================================================================
# 2. src/cell_lab_io.rs
# ==============================================================================
Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: wrap angles on encode" @'
    w.write_f32(
        finite_clamp(
            m.split_angle,
            -std::f64::consts::PI,
            std::f64::consts::PI,
            0.0,
        ) as f32,
    );
    w.write_f32(
        finite_clamp(
            m.child1_angle,
            -std::f64::consts::PI,
            std::f64::consts::PI,
            0.0,
        ) as f32,
    );
    w.write_f32(
        finite_clamp(
            m.child2_angle,
            -std::f64::consts::PI,
            std::f64::consts::PI,
            0.0,
        ) as f32,
    );
'@ @'
    w.write_f32(Cell::wrap_angle(finite_clamp(m.split_angle, -1e6, 1e6, 0.0)) as f32);
    w.write_f32(Cell::wrap_angle(finite_clamp(m.child1_angle, -1e6, 1e6, 0.0)) as f32);
    w.write_f32(Cell::wrap_angle(finite_clamp(m.child2_angle, -1e6, 1e6, 0.0)) as f32);
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: write_mode_int_values Stemocyte u[0]/u[1]" @'
    w.write_i32(m.copy_from_mode.min(MAX_MODES - 1) as i32);
    w.write_i32(m.gamete_comp_mode.min(MAX_MODES - 1) as i32);
    w.write_i32(m.sense_channel.min(3) as i32);
'@ @'
    let u0 = if m.cell_type == CellType::Stemocyte {
        m.stem_path1_mode
    } else {
        m.copy_from_mode
    };
    let u1 = if m.cell_type == CellType::Stemocyte {
        m.stem_path2_mode
    } else {
        m.gamete_comp_mode
    };
    w.write_i32(u0.min(MAX_MODES - 1) as i32);
    w.write_i32(u1.min(MAX_MODES - 1) as i32);
    w.write_i32(m.sense_channel.min(3) as i32);
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: read_mode_int_values Stemocyte u[0]/u[1]" @'
fn read_mode_int_values(r: &mut ByteReader<'_>, mode: &mut Mode) -> Result<(), String> {
    mode.copy_from_mode = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
    mode.gamete_comp_mode = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
    mode.sense_channel = (r.read_i32()?.max(0) as usize).min(3);
'@ @'
fn read_mode_int_values(r: &mut ByteReader<'_>, mode: &mut Mode) -> Result<(), String> {
    let u0 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
    let u1 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
    mode.copy_from_mode = u0;
    mode.stem_path1_mode = u0;
    mode.gamete_comp_mode = u1;
    mode.stem_path2_mode = u1;
    mode.sense_channel = (r.read_i32()?.max(0) as usize).min(3);
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: wrap angles on decode (0..360 deg)" @'
        mode.split_angle = finite_clamp(
            r.read_f32()? as f64,
            -std::f64::consts::PI,
            std::f64::consts::PI,
            0.0,
        );
        mode.child1_angle = finite_clamp(
            r.read_f32()? as f64,
            -std::f64::consts::PI,
            std::f64::consts::PI,
            0.0,
        );
        mode.child2_angle = finite_clamp(
            r.read_f32()? as f64,
            -std::f64::consts::PI,
            std::f64::consts::PI,
            0.0,
        );
'@ @'
        mode.split_angle = Cell::wrap_angle(finite_clamp(
            r.read_f32()? as f64,
            -1e6,
            1e6,
            0.0,
        ));
        mode.child1_angle = Cell::wrap_angle(finite_clamp(
            r.read_f32()? as f64,
            -1e6,
            1e6,
            0.0,
        ));
        mode.child2_angle = Cell::wrap_angle(finite_clamp(
            r.read_f32()? as f64,
            -1e6,
            1e6,
            0.0,
        ));
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: v13 decode Stemocyte u[0]/u[1]" @'
            if mode_start + 229 <= mode_end {
                r.pos = mode_start + 221;
                mode.copy_from_mode = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
                mode.gamete_comp_mode = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
            }
'@ @'
            if mode_start + 229 <= mode_end {
                r.pos = mode_start + 221;
                let u0 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
                let u1 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
                mode.copy_from_mode = u0;
                mode.stem_path1_mode = u0;
                mode.gamete_comp_mode = u1;
                mode.stem_path2_mode = u1;
            }
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: mark all reachable decoded modes active" @'
    genome.initial_mode = found_initial.unwrap_or(0);
    genome.modes[genome.initial_mode].active = true;
    Ok(genome)
'@ @'
    genome.initial_mode = found_initial.unwrap_or(0);
    let mut visited = [false; MAX_MODES];
    let mut stack = vec![genome.initial_mode];
    while let Some(mi) = stack.pop() {
        if mi >= MAX_MODES || visited[mi] {
            continue;
        }
        visited[mi] = true;
        genome.modes[mi].active = true;
        let m = genome.modes[mi];
        stack.push(m.child1_mode);
        stack.push(m.child2_mode);
        if m.cell_type == CellType::Virocyte {
            stack.push(m.copy_from_mode);
        } else if m.cell_type == CellType::Stemocyte {
            stack.push(m.stem_path1_mode);
            stack.push(m.stem_path2_mode);
        }
    }
    Ok(genome)
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: encode v23 +131 mobile_food" @'
    hdr.write_bool(cfg.kill_at_edge); // 131
'@ @'
    hdr.write_bool(cfg.mobile_food); // 131
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: encode v23 +194 kill_at_edge" @'
    hdr.write_bool(cfg.mobile_food); // 194
'@ @'
    hdr.write_bool(cfg.kill_at_edge); // 194
'@

Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: preserve 0.0 adhesin_stiffness on imported bonds" @'
            let bond_stiffness = if m.adhesin_stiffness > 0.0 {
                finite_clamp_f32(
                    m.adhesin_stiffness as f32,
                    0.0,
                    35.0,
                    ANDROID_DEFAULT_ADHESIN_STIFFNESS,
                )
            } else {
                ANDROID_DEFAULT_ADHESIN_STIFFNESS
            };
'@ @'
            let bond_stiffness = finite_clamp_f32(
                m.adhesin_stiffness as f32,
                0.0,
                35.0,
                ANDROID_DEFAULT_ADHESIN_STIFFNESS,
            );
'@

$ioText = [System.IO.File]::ReadAllText("src/cell_lab_io.rs").TrimStart([char]0xFEFF) -replace "`r`n", "`n" -replace "`r", "`n"
$oldLoad131 = @'
                let raw_density_grad = r.read_f64()?;
                cfg.density_gradient = finite_clamp(raw_density_grad.abs(), 0.0, 1.0, 0.0);
                cfg.kill_at_edge = r.read_bool()?;
            }
            if r.remaining() >= 24 {
'@ -replace "`r`n", "`n" -replace "`r", "`n"
$newLoad131 = @'
                let raw_density_grad = r.read_f64()?;
                cfg.density_gradient = finite_clamp(raw_density_grad.abs(), 0.0, 1.0, 0.0);
                cfg.mobile_food = r.read_bool()?;
            }
            if r.remaining() >= 24 {
'@ -replace "`r`n", "`n" -replace "`r", "`n"
$oldLoad194 = @'
                cfg.nutrient_lumpiness = finite_clamp(r.read_f64()?, 0.0, 100.0, 0.0);
                cfg.nutrient_lump_size = finite_clamp(r.read_f64()?, 0.01, 0.20, 0.03);
                cfg.mobile_food = r.read_bool()?;
                cfg.nutrient_coating = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, 0.0);
'@ -replace "`r`n", "`n" -replace "`r", "`n"
$newLoad194 = @'
                cfg.nutrient_lumpiness = finite_clamp(r.read_f64()?, 0.0, 100.0, 0.0);
                cfg.nutrient_lump_size = finite_clamp(r.read_f64()?, 0.01, 0.20, 0.03);
                cfg.kill_at_edge = r.read_bool()?;
                cfg.nutrient_coating = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, 0.0);
'@ -replace "`r`n", "`n" -replace "`r", "`n"

if ($ioText.Contains($oldLoad131) -and $ioText.Contains($oldLoad194)) {
    Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: decode v23 +131 mobile_food" $oldLoad131 $newLoad131
    Replace-Exact "src/cell_lab_io.rs" "cell_lab_io.rs: decode v23 +194 kill_at_edge" $oldLoad194 $newLoad194
} elseif ($ioText.Contains($newLoad131) -and $ioText.Contains($newLoad194)) {
    Write-Host "OK: cell_lab_io.rs: decode v23 +131 mobile_food / +194 kill_at_edge (already fixed)"
} else {
    throw "Unexpected v23 tail boolean layout in src/cell_lab_io.rs"
}

# ==============================================================================
# 3. src/world.rs
# ==============================================================================
Replace-Exact "src/world.rs" "world.rs: collect_parent_reachable Stemocyte paths" @'
        if m.cell_type == CellType::Stemocyte || m.cell_type == CellType::Gamete || m.split_mass <= MAX_MASS {
            if m.child1_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.child1_mode;
                sp += 1;
            }
            if m.cell_type != CellType::Gamete && m.child2_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.child2_mode;
                sp += 1;
            }
        }
'@ @'
        if m.cell_type == CellType::Stemocyte {
            if m.stem_path1_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.stem_path1_mode;
                sp += 1;
            }
            if m.stem_path2_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.stem_path2_mode;
                sp += 1;
            }
        }
        if m.cell_type == CellType::Gamete || m.split_mass <= MAX_MASS {
            if m.child1_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.child1_mode;
                sp += 1;
            }
            if m.cell_type != CellType::Gamete && m.child2_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.child2_mode;
                sp += 1;
            }
        }
'@

Replace-Exact "src/world.rs" "world.rs: reaches_any_productive Stemocyte paths" @'
        if m.cell_type == CellType::Stemocyte {
            if m.child1_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.child1_mode; sp += 1; }
            if m.child2_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.child2_mode; sp += 1; }
        } else if m.cell_type == CellType::Gamete && m.child1_mode < MAX_MODES && sp < MAX_MODES {
            stack[sp] = m.child1_mode;
            sp += 1;
        }
'@ @'
        if m.cell_type == CellType::Stemocyte {
            if m.stem_path1_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.stem_path1_mode; sp += 1; }
            if m.stem_path2_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.stem_path2_mode; sp += 1; }
            if m.split_mass <= MAX_MASS {
                if m.child1_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.child1_mode; sp += 1; }
                if m.child2_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.child2_mode; sp += 1; }
            }
        } else if m.cell_type == CellType::Gamete && m.child1_mode < MAX_MODES && sp < MAX_MODES {
            stack[sp] = m.child1_mode;
            sp += 1;
        }
'@

Replace-Exact "src/world.rs" "world.rs: is_genome_viable Stemocyte paths" @'
        } else if m.cell_type == CellType::Stemocyte {
            for next in [m.child1_mode, m.child2_mode] {
                if !mode_slot_usable(cand, next, parent_init_active, &parent_reach) {
                    return false;
                }
                if sp < MAX_MODES { stack[sp] = next; sp += 1; }
            }
        }
'@ @'
        } else if m.cell_type == CellType::Stemocyte {
            for next in [m.stem_path1_mode, m.stem_path2_mode] {
                if !mode_slot_usable(cand, next, parent_init_active, &parent_reach) {
                    return false;
                }
                if sp < MAX_MODES { stack[sp] = next; sp += 1; }
            }
        }
'@

Replace-Exact "src/world.rs" "world.rs: diff_genomes Stemocyte paths" @'
        if p.copy_from_mode != c.copy_from_mode {
            record(format!("{}: CopyFrom M{} -> M{}", tag, p.copy_from_mode + 1, c.copy_from_mode + 1));
        }
'@ @'
        if p.copy_from_mode != c.copy_from_mode {
            record(format!("{}: CopyFrom M{} -> M{}", tag, p.copy_from_mode + 1, c.copy_from_mode + 1));
        }
        if p.stem_path1_mode != c.stem_path1_mode {
            record(format!("{}: Stem1 M{} -> M{}", tag, p.stem_path1_mode + 1, c.stem_path1_mode + 1));
        }
        if p.stem_path2_mode != c.stem_path2_mode {
            record(format!("{}: Stem2 M{} -> M{}", tag, p.stem_path2_mode + 1, c.stem_path2_mode + 1));
        }
'@

Replace-Exact "src/world.rs" "world.rs: remove unused min_split_mass floor" @'
        let initial_len = self.cells.len();
        let max_cells = self.config.max_cells;
        let min_split_mass = MIN_MASS * 1.1;

        let rad = self.config.radiation;
'@ @'
        let initial_len = self.cells.len();
        let max_cells = self.config.max_cells;

        let rad = self.config.radiation;
'@

Replace-Exact "src/world.rs" "world.rs: Stemocyte pre-split, exact split_mass, max_connections <" @'
        while i < initial_len {
            let can_split = {
                let c = &self.cells[i];
                let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
                let split_thresh = m.split_mass.max(min_split_mass);
                let eff_mass = if c.cell_type == CellType::Lipocyte {
                    0.072 + ((c.mass - 0.072) / 2.088) * 0.288
                } else {
                    c.mass
                };
                !c.dead
                    && c.cell_type != CellType::Gamete
                    && c.mass > split_thresh
                    && eff_mass > split_thresh
                    && c.age > 0.5
                    && c.prev_bond_count <= m.max_connections.min(MAX_BONDS)
                    && c.nitrate > 0.2
                    && self.cells.len() < max_cells
            };
'@ @'
        while i < initial_len {
            self.cells[i].try_differentiate_stemocyte();

            let can_split = {
                let c = &self.cells[i];
                let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
                let split_thresh = m.split_mass;
                let eff_mass = if c.cell_type == CellType::Lipocyte {
                    0.072 + ((c.mass - 0.072) / 2.088) * 0.288
                } else {
                    c.mass
                };
                !c.dead
                    && c.cell_type != CellType::Gamete
                    && c.mass > split_thresh
                    && eff_mass > split_thresh
                    && c.age > 0.5
                    && c.prev_bond_count < m.max_connections.min(MAX_BONDS)
                    && c.nitrate > 0.2
                    && self.cells.len() < max_cells
            };
'@

Replace-Exact "src/world.rs" "world.rs: fix swapped split_ratio on signals, dna_damage, injury" @'
                for k in 0..4 {
                    let s = parent.signals[k];
                    parent.signals[k] = (s * ratio + 1e-4).clamp(-1.0, 1.0);
                    child2.signals[k] = (s * (1.0 - ratio) + 1e-4).clamp(-1.0, 1.0);
                    parent.signal_targets[k] = 0.0;
                    child2.signal_targets[k] = 0.0;
                }

                child2.dna_damage = parent.dna_damage * (1.0 - ratio as f32);
                parent.dna_damage *= ratio as f32;
                child2.injury = parent.injury * (1.0 - ratio as f32);
                parent.injury *= ratio as f32;
'@ @'
                for k in 0..4 {
                    let s = parent.signals[k];
                    parent.signals[k] = (s * (1.0 - ratio) + 1e-4).clamp(-1.0, 1.0);
                    child2.signals[k] = (s * ratio + 1e-4).clamp(-1.0, 1.0);
                    parent.signal_targets[k] = 0.0;
                    child2.signal_targets[k] = 0.0;
                }

                child2.dna_damage = parent.dna_damage * (ratio as f32);
                parent.dna_damage *= (1.0 - ratio) as f32;
                child2.injury = parent.injury * (ratio as f32);
                parent.injury *= (1.0 - ratio) as f32;
'@

Replace-Exact "src/world.rs" "world.rs: clamp summed signal target to +/-20.0" @'
                        let tgt = target[k].clamp(-60.0, 60.0);
'@ @'
                        let tgt = target[k].clamp(-20.0, 20.0);
'@

# ==============================================================================
# 4. src/ui.rs
# ==============================================================================
Replace-Exact "src/ui.rs" "ui.rs: ActiveDropdown add GenomeStemPath1Mode / GenomeStemPath2Mode" @'
enum ActiveDropdown {
    None, TopTool, TopTemp, GenomeEditMode, GenomeCellType, GenomeChild1Mode,
    GenomeChild2Mode, GenomeViroCopyMode, GenomeGameteCompMode, GenomeSenseType,
    GenomeSecretionType, GenomeLoadBank,
}
'@ @'
enum ActiveDropdown {
    None, TopTool, TopTemp, GenomeEditMode, GenomeCellType, GenomeChild1Mode,
    GenomeChild2Mode, GenomeViroCopyMode, GenomeGameteCompMode, GenomeStemPath1Mode,
    GenomeStemPath2Mode, GenomeSenseType, GenomeSecretionType, GenomeLoadBank,
}
'@

Replace-Exact "src/ui.rs" "ui.rs: validate_genome_for_active_challenge Stemocyte paths" @'
            if m.cell_type == CellType::Virocyte {
                let cp = m.copy_from_mode.min(MAX_MODES - 1);
                if !visited[cp] { stack.push(cp); }
            }
'@ @'
            if m.cell_type == CellType::Virocyte {
                let cp = m.copy_from_mode.min(MAX_MODES - 1);
                if !visited[cp] { stack.push(cp); }
            } else if m.cell_type == CellType::Stemocyte {
                let s1 = m.stem_path1_mode.min(MAX_MODES - 1);
                let s2 = m.stem_path2_mode.min(MAX_MODES - 1);
                if !visited[s1] { stack.push(s1); }
                if !visited[s2] { stack.push(s2); }
            }
'@

Replace-Exact "src/ui.rs" "ui.rs: draw_genome_panel fetch stem1_type / stem2_type" @'
        let c1_type = world.working_genome.modes[mode.child1_mode.min(MAX_MODES - 1)].cell_type;
        let c2_type = world.working_genome.modes[mode.child2_mode.min(MAX_MODES - 1)].cell_type;
        let copy_type = world.working_genome.modes[mode.copy_from_mode.min(MAX_MODES - 1)].cell_type;
        let comp_type = world.working_genome.modes[mode.gamete_comp_mode.min(MAX_MODES - 1)].cell_type;
'@ @'
        let c1_type = world.working_genome.modes[mode.child1_mode.min(MAX_MODES - 1)].cell_type;
        let c2_type = world.working_genome.modes[mode.child2_mode.min(MAX_MODES - 1)].cell_type;
        let copy_type = world.working_genome.modes[mode.copy_from_mode.min(MAX_MODES - 1)].cell_type;
        let comp_type = world.working_genome.modes[mode.gamete_comp_mode.min(MAX_MODES - 1)].cell_type;
        let stem1_type = world.working_genome.modes[mode.stem_path1_mode.min(MAX_MODES - 1)].cell_type;
        let stem2_type = world.working_genome.modes[mode.stem_path2_mode.min(MAX_MODES - 1)].cell_type;
'@

Replace-Exact "src/ui.rs" "ui.rs: draw_genome_panel Stemocyte Path 1 / Path 2 selectors" @'
            CellType::Stemocyte => {
                if y + 20.0 >= body_top && y <= body_bot { draw_text("Differentiates to Child 1 / Child 2 when Signal > 0.5:", lx, y + 14.0, 14.0, COL_GREEN_TEXT); }
                y += 24.0;
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Stem Signal 1 (Child 1)", &mut mode.stem_signal1, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Stem Signal 2 (Child 2)", &mut mode.stem_signal2, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
            }
'@ @'
            CellType::Stemocyte => {
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Path 1 mode:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let sp1_rect = Rect::new(lx + 118.0, y - 2.0, cw - 118.0, 26.0);
                    if draw_flat_button(sp1_rect.x, sp1_rect.y, sp1_rect.w, sp1_rect.h, &format!("M{} ({}) v", mode.stem_path1_mode + 1, cell_abbr(stem1_type)), self.dropdown == ActiveDropdown::GenomeStemPath1Mode, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeStemPath1Mode, sp1_rect);
                        opened_dd = true;
                    }
                }
                y += 34.0;
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Path 2 mode:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let sp2_rect = Rect::new(lx + 118.0, y - 2.0, cw - 118.0, 26.0);
                    if draw_flat_button(sp2_rect.x, sp2_rect.y, sp2_rect.w, sp2_rect.h, &format!("M{} ({}) v", mode.stem_path2_mode + 1, cell_abbr(stem2_type)), self.dropdown == ActiveDropdown::GenomeStemPath2Mode, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeStemPath2Mode, sp2_rect);
                        opened_dd = true;
                    }
                }
                y += 34.0;
                if y + 20.0 >= body_top && y <= body_bot { draw_text("Differentiates to Path 1 / Path 2 when Signal > 0.5:", lx, y + 14.0, 14.0, COL_GREEN_TEXT); }
                y += 24.0;
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Stem Signal 1 (Path 1)", &mut mode.stem_signal1, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Stem Signal 2 (Path 2)", &mut mode.stem_signal2, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
            }
'@

Replace-Exact "src/ui.rs" "ui.rs: draw_diagnostics_card Stemocyte paths" @'
                        CellType::Stemocyte => format!("S1:{:.2} -> M{} | S2:{:.2} -> M{}", mode.eval_stem_signal1(&inputs), mode.child1_mode + 1, mode.eval_stem_signal2(&inputs), mode.child2_mode + 1),
'@ @'
                        CellType::Stemocyte => format!("S1:{:.2} -> M{} | S2:{:.2} -> M{}", mode.eval_stem_signal1(&inputs), mode.stem_path1_mode + 1, mode.eval_stem_signal2(&inputs), mode.stem_path2_mode + 1),
'@

Replace-Exact "src/ui.rs" "ui.rs: active_dropdown_rect add Stemocyte path dropdowns" @'
            ActiveDropdown::GenomeEditMode | ActiveDropdown::GenomeChild1Mode | ActiveDropdown::GenomeChild2Mode | ActiveDropdown::GenomeViroCopyMode | ActiveDropdown::GenomeGameteCompMode => (440.0, 260.0),
'@ @'
            ActiveDropdown::GenomeEditMode | ActiveDropdown::GenomeChild1Mode | ActiveDropdown::GenomeChild2Mode | ActiveDropdown::GenomeViroCopyMode | ActiveDropdown::GenomeGameteCompMode | ActiveDropdown::GenomeStemPath1Mode | ActiveDropdown::GenomeStemPath2Mode => (440.0, 260.0),
'@

Replace-Exact "src/ui.rs" "ui.rs: draw_active_dropdowns handle Stemocyte path dropdowns" @'
            ActiveDropdown::GenomeEditMode | ActiveDropdown::GenomeChild1Mode | ActiveDropdown::GenomeChild2Mode | ActiveDropdown::GenomeViroCopyMode | ActiveDropdown::GenomeGameteCompMode => {
                let dd_kind = self.dropdown;
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 2.0, COL_BORDER);
                let title = match dd_kind {
                    ActiveDropdown::GenomeEditMode => "Select Edit Mode (M1 - M40)",
                    ActiveDropdown::GenomeChild1Mode => "Select Child 1 Mode (M1 - M40)",
                    ActiveDropdown::GenomeChild2Mode => "Select Child 2 Mode (M1 - M40)",
                    ActiveDropdown::GenomeViroCopyMode => "Select Copy From Mode (M1 - M40)",
                    _ => "Select Compatible Gamete Mode (M1 - M40)",
                };
                draw_text(title, x + 10.0, y + 20.0, 15.0, COL_HIGHLIGHT);
                let current_sel = match dd_kind {
                    ActiveDropdown::GenomeEditMode => self.edit_mode,
                    ActiveDropdown::GenomeChild1Mode => world.working_genome.modes[self.edit_mode].child1_mode,
                    ActiveDropdown::GenomeChild2Mode => world.working_genome.modes[self.edit_mode].child2_mode,
                    ActiveDropdown::GenomeViroCopyMode => world.working_genome.modes[self.edit_mode].copy_from_mode,
                    _ => world.working_genome.modes[self.edit_mode].gamete_comp_mode,
                };
                for m in 0..MAX_MODES {
                    let (col, row) = (m % 5, m / 5);
                    let (bx, by) = (x + 10.0 + (col as f32) * 85.0, y + 30.0 + (row as f32) * 28.0);
                    let lbl = format!("M{} {}", m + 1, cell_abbr(world.working_genome.modes[m].cell_type));
                    if draw_flat_button(bx, by, 80.0, 24.0, &lbl, m == current_sel, false, dd_interactive) {
                        match dd_kind {
                            ActiveDropdown::GenomeEditMode => self.edit_mode = m,
                            ActiveDropdown::GenomeChild1Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].child1_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeChild2Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].child2_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeViroCopyMode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].copy_from_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeGameteCompMode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].gamete_comp_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            _ => {}
                        }
'@ @'
            ActiveDropdown::GenomeEditMode | ActiveDropdown::GenomeChild1Mode | ActiveDropdown::GenomeChild2Mode | ActiveDropdown::GenomeViroCopyMode | ActiveDropdown::GenomeGameteCompMode | ActiveDropdown::GenomeStemPath1Mode | ActiveDropdown::GenomeStemPath2Mode => {
                let dd_kind = self.dropdown;
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 2.0, COL_BORDER);
                let title = match dd_kind {
                    ActiveDropdown::GenomeEditMode => "Select Edit Mode (M1 - M40)",
                    ActiveDropdown::GenomeChild1Mode => "Select Child 1 Mode (M1 - M40)",
                    ActiveDropdown::GenomeChild2Mode => "Select Child 2 Mode (M1 - M40)",
                    ActiveDropdown::GenomeViroCopyMode => "Select Copy From Mode (M1 - M40)",
                    ActiveDropdown::GenomeStemPath1Mode => "Select Stem Path 1 Mode (M1 - M40)",
                    ActiveDropdown::GenomeStemPath2Mode => "Select Stem Path 2 Mode (M1 - M40)",
                    _ => "Select Compatible Gamete Mode (M1 - M40)",
                };
                draw_text(title, x + 10.0, y + 20.0, 15.0, COL_HIGHLIGHT);
                let current_sel = match dd_kind {
                    ActiveDropdown::GenomeEditMode => self.edit_mode,
                    ActiveDropdown::GenomeChild1Mode => world.working_genome.modes[self.edit_mode].child1_mode,
                    ActiveDropdown::GenomeChild2Mode => world.working_genome.modes[self.edit_mode].child2_mode,
                    ActiveDropdown::GenomeViroCopyMode => world.working_genome.modes[self.edit_mode].copy_from_mode,
                    ActiveDropdown::GenomeStemPath1Mode => world.working_genome.modes[self.edit_mode].stem_path1_mode,
                    ActiveDropdown::GenomeStemPath2Mode => world.working_genome.modes[self.edit_mode].stem_path2_mode,
                    _ => world.working_genome.modes[self.edit_mode].gamete_comp_mode,
                };
                for m in 0..MAX_MODES {
                    let (col, row) = (m % 5, m / 5);
                    let (bx, by) = (x + 10.0 + (col as f32) * 85.0, y + 30.0 + (row as f32) * 28.0);
                    let lbl = format!("M{} {}", m + 1, cell_abbr(world.working_genome.modes[m].cell_type));
                    if draw_flat_button(bx, by, 80.0, 24.0, &lbl, m == current_sel, false, dd_interactive) {
                        match dd_kind {
                            ActiveDropdown::GenomeEditMode => self.edit_mode = m,
                            ActiveDropdown::GenomeChild1Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].child1_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeChild2Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].child2_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeViroCopyMode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].copy_from_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeGameteCompMode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].gamete_comp_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeStemPath1Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].stem_path1_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeStemPath2Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].stem_path2_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            _ => {}
                        }
'@

Replace-Exact "src/ui.rs" "ui.rs: auto_species_name follow Stemocyte paths and all reachable modes" @'
    let init_active = genome.modes[init_m].active;
    let mut visited = [false; MAX_MODES];
    let mut stack = vec![init_m];
    let mut counts = [0usize; NUM_CELL_TYPES];
    let mut mode_count = 0usize;
    while let Some(mi) = stack.pop() {
        if mi >= MAX_MODES || visited[mi] { continue; }
        let m = &genome.modes[mi];
        if init_active && !m.active { continue; }
        visited[mi] = true;
        mode_count += 1;
        let idx = m.cell_type.idx();
        if idx < NUM_CELL_TYPES { counts[idx] += 1; }
        if m.cell_type == CellType::Stemocyte || m.cell_type == CellType::Gamete || m.split_mass <= MAX_MASS {
            let c1 = m.child1_mode.min(MAX_MODES - 1);
            if !visited[c1] { stack.push(c1); }
            if m.cell_type != CellType::Gamete {
                let c2 = m.child2_mode.min(MAX_MODES - 1);
                if !visited[c2] { stack.push(c2); }
            }
        }
        if m.cell_type == CellType::Virocyte {
            let cp = m.copy_from_mode.min(MAX_MODES - 1);
            if !visited[cp] { stack.push(cp); }
        }
    }
'@ @'
    let mut visited = [false; MAX_MODES];
    let mut stack = vec![init_m];
    let mut counts = [0usize; NUM_CELL_TYPES];
    let mut mode_count = 0usize;
    while let Some(mi) = stack.pop() {
        if mi >= MAX_MODES || visited[mi] { continue; }
        let m = &genome.modes[mi];
        visited[mi] = true;
        mode_count += 1;
        let idx = m.cell_type.idx();
        if idx < NUM_CELL_TYPES { counts[idx] += 1; }
        if m.cell_type == CellType::Stemocyte {
            let s1 = m.stem_path1_mode.min(MAX_MODES - 1);
            let s2 = m.stem_path2_mode.min(MAX_MODES - 1);
            if !visited[s1] { stack.push(s1); }
            if !visited[s2] { stack.push(s2); }
        }
        if m.cell_type == CellType::Gamete || m.split_mass <= MAX_MASS {
            let c1 = m.child1_mode.min(MAX_MODES - 1);
            if !visited[c1] { stack.push(c1); }
            if m.cell_type != CellType::Gamete {
                let c2 = m.child2_mode.min(MAX_MODES - 1);
                if !visited[c2] { stack.push(c2); }
            }
        }
        if m.cell_type == CellType::Virocyte {
            let cp = m.copy_from_mode.min(MAX_MODES - 1);
            if !visited[cp] { stack.push(cp); }
        }
    }
'@

Replace-Exact "src/ui.rs" "ui.rs: align 15. Nervous fallback ChallengeDef with nervous2.substrate" @'
        ChallengeDef { title: "15. Nervous", difficulty: "Mad scientist", substrate_file: "nervous2.substrate", description: "Use Senseocytes, Neurocytes & Stemocytes (260 cells).", goal_kind: TotalLiveCells, target_cells: 260, max_placed_cells: 1, time_limit_hours: Some(260.0), allow_feed_tool: false, allow_kill_tool: false, config: SubstrateConfig { allowed_cell_types: allowed_mask(&[Phagocyte, Photocyte, Senseocyte, Neurocyte, Stemocyte]), ..SubstrateConfig::default() }, initial_preset: 2, seed_cells: 0, initial_food: 800, completed: false },
'@ @'
        ChallengeDef { title: "15. Nervous", difficulty: "Undergrad", substrate_file: "nervous2.substrate", description: "Trigger the defense response (680+ cells).", goal_kind: TotalLiveCells, target_cells: 680, max_placed_cells: 5, time_limit_hours: Some(260.0), allow_feed_tool: false, allow_kill_tool: false, config: SubstrateConfig { allowed_cell_types: allowed_mask(&[Phagocyte, Flagellocyte, Lipocyte, Keratinocyte, Buoyocyte, Nitrocyte, Stereocyte, Senseocyte, Myocyte, Neurocyte]), ..SubstrateConfig::default() }, initial_preset: 2, seed_cells: 0, initial_food: 800, completed: false },
'@

Write-Host "`nALL FIXES APPLIED SUCCESSFULLY!"
