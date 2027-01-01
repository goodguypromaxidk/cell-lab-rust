use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::cell::Cell;
use crate::genome::{CellType, NUM_CELL_TYPES};

pub const COMPLETED_FILE: &str = "saves/completed_challenges.txt";

#[derive(Clone, Debug)]
pub struct ChallengeSpec {
    pub id: String,
    pub display_number: Option<usize>, // None for Tutorials, Some(1..=66) for Challenges
    pub tut_idx: Option<usize>,        // 0..=3 for Tutorial I..IV
    pub title: String,
    pub description: String,
    pub hint: Option<String>,
    pub spoiler: Option<String>,
    pub substrate_file: String,
    pub unlocks: Vec<CellType>,
    pub feature_unlock: Option<u8>,
    /// Tool flags matching `j.java`: [0]=cell, [1]=move, [2]=add, [3]=remove, [4]=info
    pub tools: [bool; 5],
    pub difficulty: u8,
    pub place_cells: i32,
    pub remove_max: i32,
    pub total_cells_min: i32,
    pub user_cells_min: i32,
    pub user_cells_max: i32,
    pub level_cells_max: i32,
    pub level_cells_min: i32,
    pub infected_level_cells_min: i32,
    pub infected_level_cells_max: i32,
    pub hybrid_cells_min: i32,
    pub red_level_cells_max: i32,
    pub red_level_cells_min: i32,
    pub yellow_level_cells_max: i32,
    pub yellow_level_cells_min: i32,
    pub black_level_cells_max: i32,
    pub max_time: f64,
    pub win_time: f64,
    pub max_type_modes: [i32; NUM_CELL_TYPES],
    pub has_xml_metadata: bool,
}

impl ChallengeSpec {
    pub fn difficulty_label(&self) -> &'static str {
        if self.tut_idx.is_some() {
            return "Tutorial";
        }
        match self.difficulty {
            0 => "Undergrad",
            1 => "Phd",
            2 => "Mad scientist",
            _ => "Superhuman AI",
        }
    }

    /// Ordered hint cards shown step-by-step by the in-game Hint button.
    pub fn hint_cards(&self) -> Vec<(String, String)> {
        if let Some(ti) = self.tut_idx {
            let steps = tutorial_steps(ti);
            return steps
                .into_iter()
                .map(|(t, b)| (t.to_string(), b.to_string()))
                .collect();
        }
        let mut cards = Vec::new();
        if let Some(ref h) = self.hint {
            if !h.trim().is_empty() {
                cards.push(("Hint".to_string(), h.clone()));
            }
        }
        if let Some(ref sp) = self.spoiler {
            if !sp.trim().is_empty() {
                cards.push(("Spoiler".to_string(), sp.clone()));
            }
        }
        cards
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChallengeCounts {
    pub total: usize,
    pub user: usize,
    pub initial: usize,
    pub infected_initial: usize,
    pub hybrid: usize,
    pub red_initial: usize,
    pub yellow_initial: usize,
    pub black_initial: usize,
}

/// Exact 1:1 port of `j.a(int i, CellWorld cellWorld)` + `CellWorld.b/c/d/e`.
pub fn evaluate_challenge_goal(
    spec: &ChallengeSpec,
    cells: &[Cell],
    sim_time: f64,
) -> (bool, ChallengeCounts) {
    let mut c = ChallengeCounts::default();
    for cell in cells {
        if cell.dead {
            continue;
        }
        c.total += 1;
        match cell.tag {
            0 => {
                c.initial += 1;
                let r = cell.color[0];
                let g = cell.color[1];
                let b = cell.color[2];
                if r.abs() + g.abs() + b.abs() < 0.1 {
                    c.black_initial += 1;
                }
                if r > 0.65 && g < 0.35 && b < 0.35 {
                    c.red_initial += 1;
                }
                if r > 0.65 && g > 0.65 && b < 0.35 {
                    c.yellow_initial += 1;
                }
            }
            1 => c.user += 1,
            3 => c.infected_initial += 1,
            6 => c.hybrid += 1,
            _ => {}
        }
    }

    if !spec.has_xml_metadata || spec.tut_idx.is_some() {
        return (false, c);
    }

    let ok = (spec.total_cells_min == -1 || c.total as i32 >= spec.total_cells_min)
        && (spec.user_cells_min == -1 || c.user as i32 >= spec.user_cells_min)
        && (spec.user_cells_max == -1 || c.user as i32 <= spec.user_cells_max)
        && (spec.level_cells_max == -1 || (c.initial + c.infected_initial) as i32 <= spec.level_cells_max)
        && (spec.level_cells_min == -1 || (c.initial + c.infected_initial) as i32 >= spec.level_cells_min)
        && (spec.infected_level_cells_min == -1 || c.infected_initial as i32 >= spec.infected_level_cells_min)
        && (spec.infected_level_cells_max == -1 || c.infected_initial as i32 <= spec.infected_level_cells_max)
        && (spec.hybrid_cells_min == -1 || c.hybrid as i32 >= spec.hybrid_cells_min)
        && (spec.max_time < 0.0 || sim_time <= spec.max_time)
        && (spec.black_level_cells_max == -1 || c.black_initial as i32 <= spec.black_level_cells_max)
        && (spec.red_level_cells_max == -1 || c.red_initial as i32 <= spec.red_level_cells_max)
        && (spec.red_level_cells_min == -1 || c.red_initial as i32 >= spec.red_level_cells_min)
        && (spec.yellow_level_cells_max == -1 || c.yellow_initial as i32 <= spec.yellow_level_cells_max)
        && (spec.yellow_level_cells_min == -1 || c.yellow_initial as i32 >= spec.yellow_level_cells_min);

    (ok, c)
}

pub fn load_completed_ids() -> HashSet<String> {
    let mut set = HashSet::new();
    let Ok(raw) = fs::read_to_string(COMPLETED_FILE) else {
        return set;
    };
    for line in raw.lines() {
        let id = line.trim();
        if !id.is_empty() {
            set.insert(id.to_string());
        }
    }
    set
}

pub fn save_completed_ids(set: &HashSet<String>) {
    let path = Path::new(COMPLETED_FILE);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut items: Vec<&str> = set.iter().map(String::as_str).collect();
    items.sort();
    let body = if items.is_empty() {
        String::new()
    } else {
        format!("{}\n", items.join("\n"))
    };
    let _ = fs::write(path, body);
}

fn find_levels_xml_path() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("assets/challenges/levels.xml"),
        PathBuf::from("assets/levels.xml"),
        PathBuf::from("levels.xml"),
    ];
    if let Ok(home) = std::env::var("USERPROFILE") {
        let hp = PathBuf::from(home);
        candidates.push(hp.join("Desktop").join("cell lab").join("resources").join("assets").join("levels.xml"));
        candidates.push(hp.join("Desktop").join("cell_lab_levels").join("levels.xml"));
        candidates.push(hp.join("Downloads").join("levels.xml"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn find_challenge_substrate_path(filename: &str) -> Option<PathBuf> {
    if filename.trim().is_empty() {
        return None;
    }
    let mut candidates = vec![
        PathBuf::from("assets/challenges").join(filename),
        PathBuf::from("levels").join(filename),
        PathBuf::from("assets").join(filename),
        PathBuf::from(filename),
    ];
    if let Ok(home) = std::env::var("USERPROFILE") {
        let hp = PathBuf::from(home);
        candidates.push(hp.join("Desktop").join("cell_lab_levels").join(filename));
        candidates.push(hp.join("Desktop").join("cell lab").join("resources").join("assets").join(filename));
        candidates.push(hp.join("Downloads").join(filename));
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn load_campaign_challenges() -> (Vec<ChallengeSpec>, bool) {
    if let Some(xml_path) = find_levels_xml_path() {
        if let Ok(xml) = fs::read_to_string(&xml_path) {
            let parsed = parse_levels_xml(&xml);
            if !parsed.is_empty() {
                return (parsed, true);
            }
        }
    }

    // Graceful fallback when levels.xml has not yet been copied into ./assets/challenges/
    let mut specs = Vec::with_capacity(LEVEL_STRINGS.len());
    let mut challenge_num = 0usize;
    let mut tut_seen = 0usize;
    for (idx, &(title, desc, hint, spoiler)) in LEVEL_STRINGS.iter().enumerate() {
        let is_tut = title.starts_with("Tutorial ");
        let tut_idx = if is_tut {
            let t = tut_seen.min(3);
            tut_seen += 1;
            Some(t)
        } else {
            None
        };
        let display_number = if is_tut {
            None
        } else {
            challenge_num += 1;
            Some(challenge_num)
        };
        specs.push(ChallengeSpec {
            id: format!("entry_{}", idx),
            display_number,
            tut_idx,
            title: title.to_string(),
            description: desc.to_string(),
            hint: (!hint.is_empty()).then(|| hint.to_string()),
            spoiler: (!spoiler.is_empty()).then(|| spoiler.to_string()),
            substrate_file: String::new(),
            unlocks: Vec::new(),
            feature_unlock: None,
            tools: [true; 5],
            difficulty: 0,
            place_cells: 1,
            remove_max: -1,
            total_cells_min: -1,
            user_cells_min: -1,
            user_cells_max: -1,
            level_cells_max: -1,
            level_cells_min: -1,
            infected_level_cells_min: -1,
            infected_level_cells_max: -1,
            hybrid_cells_min: -1,
            red_level_cells_max: -1,
            red_level_cells_min: -1,
            yellow_level_cells_max: -1,
            yellow_level_cells_min: -1,
            black_level_cells_max: -1,
            max_time: -1.0,
            win_time: -1.0,
            max_type_modes: [-1; NUM_CELL_TYPES],
            has_xml_metadata: false,
        });
    }
    (specs, false)
}

fn parse_levels_xml(raw: &str) -> Vec<ChallengeSpec> {
    let cleaned = strip_xml_comments(raw.trim_start_matches('\u{FEFF}'));
    let mut specs = Vec::new();
    let mut pos = 0usize;
    let mut challenge_num = 0usize;

    while let Some(rel_start) = cleaned[pos..].find("<level") {
        let tag_start = pos + rel_start;
        let after_name = tag_start + 6;
        let next_ch = cleaned.as_bytes().get(after_name).copied().unwrap_or(b' ');
        if next_ch != b'>' && next_ch != b' ' && next_ch != b'\t' && next_ch != b'\r' && next_ch != b'\n' {
            pos = after_name;
            continue;
        }
        let Some(rel_open_end) = cleaned[tag_start..].find('>') else {
            break;
        };
        let body_start = tag_start + rel_open_end + 1;
        let Some(rel_close) = cleaned[body_start..].find("</level>") else {
            break;
        };
        let body = &cleaned[body_start..body_start + rel_close];
        pos = body_start + rel_close + 8;

        let i = specs.len();
        let (title, desc, hint_s, spoiler_s) = LEVEL_STRINGS
            .get(i)
            .copied()
            .unwrap_or(("Unknown Challenge", "", "", ""));

        let id = xml_tag_text(body, "id").unwrap_or_default();
        let tut_idx = id
            .strip_prefix("tuto")
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|v| v.min(3));
        let display_number = if tut_idx.is_some() {
            None
        } else {
            challenge_num += 1;
            Some(challenge_num)
        };

        let file = xml_tag_text(body, "file").unwrap_or_default();
        let unlocks_raw = xml_tag_text(body, "unlocks").unwrap_or_default();
        let unlocks: Vec<CellType> = unlocks_raw
            .split(',')
            .filter_map(|name| parse_cell_type_name(name.trim()))
            .collect();

        let feature_unlock = xml_tag_text(body, "feature")
            .and_then(|s| s.trim().parse::<u8>().ok());

        let mut tools = [false; 5];
        if let Some(tools_raw) = xml_tag_text(body, "tools") {
            let mut any = false;
            for tok in tools_raw.split(',') {
                match tok.trim() {
                    "cell" => { tools[0] = true; any = true; }
                    "move" => { tools[1] = true; any = true; }
                    "add" => { tools[2] = true; any = true; }
                    "remove" => { tools[3] = true; any = true; }
                    "info" => { tools[4] = true; any = true; }
                    _ => {}
                }
            }
            if !any {
                tools[0] = true;
                tools[4] = true;
            }
        } else {
            tools[0] = true;
            tools[4] = true;
        }

        let mut max_type_modes = [-1i32; NUM_CELL_TYPES];
        for (ci, &ct) in CellType::ALL.iter().enumerate() {
            let tag = format!("max-{}", ct.name().to_ascii_lowercase());
            max_type_modes[ci] = xml_tag_i32(body, &tag, -1);
        }

        specs.push(ChallengeSpec {
            id,
            display_number,
            tut_idx,
            title: title.to_string(),
            description: desc.to_string(),
            hint: (!hint_s.is_empty()).then(|| hint_s.to_string()),
            spoiler: (!spoiler_s.is_empty()).then(|| spoiler_s.to_string()),
            substrate_file: file,
            unlocks,
            feature_unlock,
            tools,
            difficulty: xml_tag_i32(body, "difficulty", 0).clamp(0, 3) as u8,
            place_cells: xml_tag_i32(body, "place-cells", 1),
            remove_max: xml_tag_i32(body, "remove-max", -1),
            total_cells_min: xml_tag_i32(body, "total-cells-min", -1),
            user_cells_min: xml_tag_i32(body, "user-cells", -1),
            user_cells_max: xml_tag_i32(body, "user-cells-max", -1),
            level_cells_max: xml_tag_i32(body, "level-cells", -1),
            level_cells_min: xml_tag_i32(body, "level-cells-min", -1),
            infected_level_cells_min: xml_tag_i32(body, "infected-level-cells", -1),
            infected_level_cells_max: xml_tag_i32(body, "infected-level-cells-max", -1),
            hybrid_cells_min: xml_tag_i32(body, "hybrid-cells-min", -1),
            red_level_cells_max: xml_tag_i32(body, "red-level-cells", -1),
            red_level_cells_min: xml_tag_i32(body, "red-level-cells-min", -1),
            yellow_level_cells_max: xml_tag_i32(body, "yellow-level-cells", -1),
            yellow_level_cells_min: xml_tag_i32(body, "yellow-level-cells-min", -1),
            black_level_cells_max: xml_tag_i32(body, "black-level-cells", -1),
            max_time: xml_tag_f64(body, "max-time", -1.0),
            win_time: xml_tag_f64(body, "win-time", -1.0),
            max_type_modes,
            has_xml_metadata: true,
        });
    }

    specs
}

fn parse_cell_type_name(s: &str) -> Option<CellType> {
    if s.is_empty() {
        return None;
    }
    let lc = s.to_ascii_lowercase();
    CellType::ALL
        .iter()
        .copied()
        .find(|ct| ct.name().eq_ignore_ascii_case(&lc))
}

fn strip_xml_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        if let Some(end) = rest[start + 4..].find("-->") {
            rest = &rest[start + 4 + end + 3..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn xml_tag_text(body: &str, tag: &str) -> Option<String> {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    if let Some(start) = body.find(&open) {
        let val_start = start + open.len();
        if let Some(rel_end) = body[val_start..].find(&close) {
            return Some(decode_xml_entities(body[val_start..val_start + rel_end].trim()));
        }
    }
    None
}

fn xml_tag_i32(body: &str, tag: &str, default: i32) -> i32 {
    xml_tag_text(body, tag)
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(default)
}

fn xml_tag_f64(body: &str, tag: &str, default: f64) -> f64 {
    xml_tag_text(body, tag)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn decode_xml_entities(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

// =============================================================================
// Verbatim Android Cell Lab `R.array.level_strings` (70 entries: 4 Tutorials + 66 Challenges)
// Tuple layout: (title, description, hint, spoiler)
// =============================================================================
pub const LEVEL_STRINGS: [(&str, &str, &str, &str); 70] = [
    ("Tutorial I", "Introduction to the Microscope", "", ""),
    ("Tutorial II", "Introduction to the Genome Editor", "", ""),
    ("Algae", "Use the genome editor to make a species that thrives in the environment of this challenge.\n \nWhen ready, put a cell on the substrate under the microscope and unfreeze it to see if it is viable. \n100 cells are needed to complete this challenge.", "The default cell will suffice for this challenge. All cells need energy and the Photocytes available in this challenge get energy from sunlight.\n \nSunlight is incident on the bright area at the top of this substrate.", "Tap on the bright area at the top of the petri dish to add a default cell and change the temperature to observe."),
    ("Algae II", "This time the objective is to make a species that can multiply to at least 150 cells on the same substrate as the previous challenge.\n \nThis challenge and many others are not required to proceed in the game. You can solve it at a later point if you find it hard at the moment.", "Smaller cells tend to come in higher numbers. The property Split mass might be useful now.", ""),
    ("Algae III", "This substrate has a much lower viscosity than the previous ones. Can you design a species that survives this?", "A useful property in the genome editor is Make adhesin.", ""),
    ("Macrophages", "Another cell type is now available, the Phagocyte. It can eat the small brown dots you might have seen appear when cells die. Eating these pieces of nutrients makes them grow.\n \nNo light source is present in this challenge, but pieces of nutrients are being sprinkled on the substrate. Can you make a species multiply to 300 cells?", "Just place a couple Phagocytes with default settings on the substrate and wait and see. In a little while you should have 300 cells.", ""),
    ("Macrophages II", "Can you get 650 cells on the same substrate as before?\n \nNow you have access to Flagellocytes in the experimental lab, but in this challenge we still work with the same restrictions as the previous challenge to see if we can optimize our organism without Flagellocytes.\n \nYou can always skip this challenge and go directly to challenge 9 where you can use Flagellocytes if you like.", "The properties \"Split angle\" and \"Split mass\" might be useful to solve this challenge. The cells spread more efficiently if they don't end up on a line.", ""),
    ("Colors", "In this challenge you have 100 h to get 5 red and 5 yellow cells. Only problem, you can not place any cells. You do, however, have access to the cell boost tool. This tool lets you make cells grow and split.\n \nCan you figure out which cells to boost to get the correct number of cells of each color?", "", ""),
    ("Breeding", "We have found a beautiful, and tasty, red cell in nature. We would like to have more of it to improve the institute canteen but since it has a strict no-GMO policy, we cannot recreate this by copying it to the genome editor. \nCan you make more of this cell using some traditional breeding strategy?", "Use the move tool to help this cell", ""),
    ("Coexistence", "Can you get over 400 cells during 50 h on this substrate by just adding one initial cell?", "You will need your initial cell to divide into two cells with different functions.", ""),
    ("Tutorial III", "Introduction to Genetic Design", "", ""),
    ("Macrophages III", "We are going to try to use your new cell, the Flagellocyte, for this challenge. This cell can not gain energy from the environment, but it can swim! Note that this cell immediately dies if attached to another cell such that the flagellum is obstructed.\n \nThe viscosity of this substrate is higher than in the previous \"Macrophages\" challenge. Can you nevertheless make a species multiply to 420 cells?", "To solve this challenge you will need your organism's life cycle to include three different modes.\n \nTicking \"Contaminate with random cells\" in experimental mode and running for a little while might give you some ideas on how to solve this challenge.", "Have mode 1 split to mode 2 and 3. \nHave mode 3 split to 3 and 1. \nLet mode 1 and 3 be Phagocytes and mode 2 Flagellocyte. \nTick \"Make Adhesin\" for mode 1.\n \nNote that this is one among many different ways to solve this challenge."),
    ("Macrophages IV", "The environment of this challenge is less friendly than the previous one. Can you nevertheless get 300 cells?\n \nThis requires some serious optimization of your cells. Note that all challenges do not have to be solved to progress in the game.", "Having trouble solving some of the challenges and need some inspiration? Let evolution do the job for you! Go to the \"Challenges\" tab of the main menu and make a long press on this challenge to open it in experimental mode. Put the solution you found for the Macrophages III challenge on the substrate (you can save and load genomes in the genome editor).\n \nNow start the simulation and you should have some cells multiplying in the environment. If you now increase the radiation level from 0 to slightly above 0 the cells will start mutating and soon you will have more cells than you started with since they have adapted to their environment. Once they reach the required limit you can copy a cell to the genome editor, save it, and use it in this challenge.", ""),
    ("Sunlight", "The light source is now moving around the substrate, much like the sun. Your goal is to design cells that can multiply up to 130 cells with this rotating light source.", "You will need to make a cell that can swim around the edge of the substrate, following the light. Maybe you can modify your solution of challenge \"Macrophages III\" slightly?", ""),
    ("Scavenger", "The only source of energy on this substrate is the sun. Can you nevertheless create a viable species without using photocytes?", "The present photocytes leave small pieces of nutrients behind when they die. Can you make a species that lives off of them?", ""),
    ("Seed", "A new type of cell is now available, the Lipocyte. This cell contains fat and can thus store more energy than other cells. These cells also consume very little energy.\n \nThis substrate contains no energy source, can you nevertheless keep 16 live cells on it for 50 h?", "Use a Lipocyte with very low split mass and just wait.", ""),
    ("Sunlight II", "The light source is now moving faster. Your goal is to design cells that can multiply up to 500 cells with this itinerant light source.", "Your cells can never swim fast enough to keep up with the sun. Instead, accumulate energy when it is abundant for use during dark times.", "Make a long worm consisting of both Photocytes and Lipocytes. One way is to have:\n \nMode 1: Photocyte, split to 2,3 \nMode 2: Lipocyte, will not split \nMode 3: Photocyte, split to 1,1\n \nMake adhesin for all of them."),
    ("Macrophages V", "Cells now die when they reach the edge of the substrate. Can you make a species maintaining a cell count above 150 for 100 h?", "Having trouble solving some of the challenges and need some inspiration? Let evolution do the job for you! Go to the \"Challenges\" tab of the main menu and make a long press on this challenge to open it in experimental mode. Put the solution you found for the Macrophages III challenge on the substrate (you can save and load genomes in the genome editor).\n \nNow start the simulation and you should have some cells multiplying in the environment. If you now increase the radiation level from 0 to slightly above 0 the cells will start mutating and soon you will have more cells than you started with since they have adapted to their environment. Once they reach the required limit you can copy a cell to the genome editor, save it, and use it in this challenge.", ""),
    ("Decimation", "Your research team has developed a new type of cell that you need to test. The Devorocyte sucks nutrients from other cells upon touching them. Can you decrease the number of cells in this substrate to below 300?", "", ""),
    ("Breeding II", "Our micropipette is under maintenance so we can not insert new cells at the moment. Can you anyways get 100 red cells on this Petri dish?", "There is some mutagen present on this substrate, use it to your advantage.", ""),
    ("Infestation", "You forgot a sample in the incubator for a week and some new species developed. They spread spores very efficiently and infested all your samples. Can you devise a method to remove them?", "Spend more time using the microscope than engineering a genome.", ""),
    ("Countermeasure", "Your collaborators have been able to develop a cell immune to attacks from your Devorocytes. The Keratinocyte can defend itself and cells attached directly to it from hostile cells.\n \nCan you help them design an organism able to disrupt the ecosystem living on this plate? They want at least 420 cells.", "Make a swimming organism consisting of three cells, a Keratinocyte in the center, a Flagellocyte in the rear, and a Phagocyte in the front.", "Let mode 1, 3 and 5 be Phagocytes, mode 2 Flagellocyte, and finally mode 4 a Keratinocyte. \nTick \"Make Adhesin\" for mode 1 and 3.\n \nHave mode 1 split to mode 2 and 3 (in that order). Now we have an ordinary swimmer. \nHave mode 3 split to 4 and 5. Now we have an immune swimmer. \nHave mode 5 split to 5 and 1. Now we release eggs for new swimmers.\n \nNote that this is one among many different ways to solve this challenge."),
    ("Conquering", "Remove all the red cells! You need your cells to survive at least 30 h after the red cells died to make sure your cells can survive on their own.\n\nThis challenge must be solved within 220 h.", "", ""),
    ("Floaters", "A new cell is available. The Buoyocyte has a compartment that can contain a liquid of a different density than other cells. See if you can use it to create life on this substrate which has been oriented vertically so that cells are slowly sinking to the bottom of it. 350 cells should indicate that they can live and reproduce.", "You will need to lower the density setting of your Buoyocytes.", ""),
    ("Floaters II", "Now the substrate is still oriented vertically but the material of the substrate is of a density close to the density of the cells so they do not fall. Can you make a species that multiplies to 400 cell without using Flagellocytes?", "", ""),
    ("Parasite", "The density of this slippery substrate varies with height, making cells collect in the center.\n \nSome species is already living here but can you get another one living here for at least 500h without using phagocytes?", "", ""),
    ("Sterilization", "You need to kill all cells on this substrate but lost your bottle of sterilizer, you have to think of something else.", "", ""),
    ("Mosh pit", "Can you make an organism quickly take over this crowded substrate?", "", ""),
    ("Slippery Slope", "In this sample, viscosity is nonexistent. Can you make an organism capable of surviving and thriving in these harsh conditions?", "Try to make your organism stick to the lit area using the Glueocyte.", ""),
    ("Sterilization II", "Some kind of worm-like organism has attached itself to the top of our substrate. We need to get it rid of it so we can use the Petri dish for our next experiment.", "", ""),
    ("Moss IVF", "We here have a moss sperm and a moss egg that we want to fertilize for our moss breeding program.\n \nThe sperm is able to avoid black cells but not the red ones. Can you help it reach the egg?", "", ""),
    ("Floaters III", "Can you figure out what substrate this is and get 450 cells to live on it?", "", ""),
    ("Harsh Conditions", "In this sample there are no nitrates in the substrate. Though a new cell which can bind nitrogen, the Nitrocyte, is now available. This cell can supply connected cells with nitrates. Any cell can store a rather large amount of nitrates so they need not be connected to this cell. Cells do not consume the nitrates, though they are shared between the daughter cells when a cell divides. If a cell does not have enough nitrates to divide into two cells, it simply will not divide.\n \nCan you make an organism able to multiply into 200 cells in this environment?", "", ""),
    ("Harsh Conditions II", "No sun this time. Can you get 400 cells?", "", ""),
    ("Symbiosis", "Most plants in the legume family live in symbiosis with nitrogen fixating bacteria called rhizobia living in their root systems. The bacteria provides nitrogen to the plants while the plants provide nutrients to the bacteria.\n \nOn this substrate we have a couple of very tiny plants of the legume family. Unfortunately their rhizobia was killed by a virus and the plants as a result have stopped growing due to lack of nitrogen.\n \nCan you design some new organisms to take the role of the rhizobia?", "Glueocytes can help transfer nutrients between different species.", ""),
    ("Slippery Slope II", "Can you get 700 cells on this peculiar substrate?", "", ""),
    ("Infection", "The Virocyte is a cell infected with a virus. If another cell touches this cell it risks also getting infected unless it is protected by a Keratinocyte. Part of this cells genome will get copied into the other cell when it gets infected. This is very much how a virus works in nature.\n \nWhich part of the genome gets copied is specified by the \"Virus copy from\" property in the genome editor. Note that not only the genes for one mode are copied but also the genes for the modes of 2 generations of descendants. So a maximum of 1+2+4 modes of the host genome are copied to the newly infected cell.\n \nIn this challenge you are supposed to kill all the initial cells by infecting them with a virus and leave the substrate clean.", "Tap on a cell under the microscope and press \"Load\" in the Genome editor and select \"Load from microscope\" to inspect the organisms living on this substrate before designing a virus.", ""),
    ("Maze", "As part of our labs public outreach initiative we are attempting to set the world record for the smallest maze.\n \nCan you test it to make sure it works?", "", ""),
    ("Infection II", "Viruses are often specifically evolved to infect a certain host. Can you make a virus infecting these organisms leaving the substrate clean?", "Tap on a cell under the microscope and press \"Load\" in the Genome editor and select \"Load from microscope\" to inspect the organisms living on this substrate before designing a virus.", ""),
    ("Noncommutative viruses", "The order of infection is important when different viruses overwrites the same part of a cells genome.\n \nThese viruses have been designed to create an interesting organism by infecting a simple lipocyte. Their order has been messed up, can you figure out the correct order of infection?", "In the main settings of cell lab there is an option to show cell types next to mode names. Turning that on is useful to inspect the genomes of these viruses.", ""),
    ("Infection III", "The objective is once again to remove all the cells from the substrate, which now does not contain any nitrates.", "", ""),
    ("Gene Therapy", "Gene therapy is a method practiced in medicine to correct a defective genome by inserting new genes. The new genes are typically inserted using a virus as a vector. A special virus is prepared that does not cause much harm but inserts a missing gene.\n \nOn this substrate we have some particularly ugly cells, specifically, mother nature did a very bad job of matching the color of the Phagocyte to the color of the Flagellocyte. We don't have access to the Flagellocyte genes but would like some more visually appealing swimmers than these. Could you do some gene therapy on these cells to obtain about the same number of swimmers but in a color scheme of your liking instead? They need to survive more than 200 h.", "", ""),
    ("Digestion", "You've run out of the ordinary nutrients for your cells. In desperation to feed them you saved a piece of bacon from lunch but now realize your phagocytes can not feed on fat.\n \nLuckily, the researchers in the molecular biology lab have already been working on a similar scenario and were able to develop Secrocytes that produce Lipase, an enzyme that can break down fat into fatty acids that the phagocytes can eat.", "", ""),
    ("Digestion II", "An engineered organisms used to make biofuel from sunlight is living on this Petri dish.\n \nCan you make an organism living off of the lipids that are released from the dying lipocytes and thus ruining our production?", "", ""),
    ("Population Bottleneck", "This diverse ecosystem reproduces sexually using a new cell type, the gamete. This cell doesn't have a complete set of chromosomes and can thus not split.\n \nHowever, it can fuse with another compatible gamete to form a new cell with complete genome. After fusing the mode is changed and the lifecycle can continue. This way beneficial traits can efficiently spread through a population.\n \nThe ecosystem on this dish unfortunately went through a population bottleneck when professor Challenger spilled a mug of coffee on it. Now the gene for swimming fast is missing. Can you reintroduce it to the gene pool?", "", ""),
    ("Adaptation", "You have been experimenting with a swimming Photocyte organism. Unfortunately, your light system started malfunctioning and is now rotating slowly.\n \nYour organism is not fit enough to keep up. You have to introduce it to a new diet in order to keep it alive!", "", ""),
    ("Paleogenetics", "This ancient green organism was found living in an acidic lake. Archaeologists have in the same lake found microscopic fossils of a—now extinct—predator species thought to once live off of these green creatures. To corroborate this theory we would like to see if there are some traces of their interaction left in the genome of the green species. To test our theory we have placed a synthetic predator species on this substrate to see if some protective mechanism can be awoken from the depths of the green swimmers genome. That didn't happen.\n \nUpon inspection of the genome we have found that a recent mutation has taken a shortcut, the M3 cells no longer split to M5,M6, but it splits to M3,M4. Perhaps this mutation proliferated as a result of the extinction of the predator? Anyhow, can you—without inserting a keratinocyte—restore the old behavior and see what the species does in this synthetic environment?\n \nIf you get 400 cells without actually introducing a keratinocyte then we have confirmed that this species has genes to protect itself from the predator and thus the fossil predators were most likely once living off of this organism.", "", ""),
    ("Tip the Balance", "Three species are living on this substrate. Can you make them all die?", "", ""),
    ("Keep the Balance", "Two species are living on this substrate. Can you add a third?", "", ""),
    ("Tutorial IV", "Introduction to Cell Signaling", "", ""),
    ("Balloons", "Our politicians have introduced patent laws to help foster technological advancements.\n \nWe can now not use the solution to Floaters II anymore without paying a huge license fee for the Buoyocytes. Our budget now only allows for one Buoyocyte per genome and we can thus not make an equally efficient species anymore.\n \nWe have had to lower our ambitions for this substrate to 200 cells. Can you work around the limitations posed by the patent laws by using the Neurocyte?", "Use the longest time on the oscillator preset. Make sure to set the Neurocyte adhesin connections to what the case is in your organism.", ""),
    ("Friction", "This substrate has dried up a bit and swimming is not very efficient any more. Can you use the recently developed Myocyte to find another means of locomotion?", "The muscle contract and lift properties are useful here. Perhaps assign them to different channels.", "Make a three-celled linear organism with a Myocyte in the center. Setting the split ratio and mass in a good way is crucial."),
    ("Nervous", "Our field biologists have found a tiny organism that exhibits a defence behaviour when subject to a certain stimulus.\n \nCan you figure out what the stimulus is?", "", ""),
    ("Friction II", "This substrate is even drier, and the cell limits are higher. Can you still make it?", "Making a slightly easier version of this substrate and using evolution can help you solve this. Let it run for a night :)", ""),
    ("Scarce Conditions", "We now have access to two new cells, Senseocyte and the Sterocyte. They can sense smell from either food or cells of certain colors. The Senseocyte will output a signal substance based on the smell molecule concentration. The Stereocyte will output a signal substance based on the left-right concentration gradient of smell molecules.\n \nFood is now very scarce, can you figure out a way to survive on this substrate?", "Use the Stereocyte and Myocyte for steering towards food. Think about the placement of the cells within your organism.", "Make a simple swimmer so that once it gets enough food it will split into a four-celled linear organism, Flagellocyte-Myocyte-Stereocyte-Phagocyte. Make the Myocyte bend according to the smell direction picked up by the Stereocyte.\n \nTuning the Myocyte response is crucial and requires some experimenting.\n \nLet the Phagocyte split off the simple swimmers that will sometimes be lucky and develop into these four-celled navigating swimmers and thus letting your organism reproduce.\n \nSetting the adhesin strength high and tuning the split masses is crucial\n \nNote that this is one of many ways of solving this challenge."),
    ("Scarce Conditions II", "Can you make a species survive here without using the Myocyte?", "", ""),
    ("Flat Earth", "This Petri dish is slippery and has no rim so cells fall and die when they reach the edge.\n \nCan you nevertheless get 300 cells?", "", ""),
    ("Scarce Conditions III", "Can you optimize an organism to get 600 cells on this substrate?", "", ""),
    ("Digestion III", "This challenge is similar to Digestion, but here food is more scarce.", "", ""),
    ("Predator", "Can you make a predator reproduce to 50 cells and lower the prey population to 300 cells?", "", ""),
    ("Deception", "Now we have access to the Secrocyte. This cell can secrete different molecules to its surrounding.\n \nCan you make a parasitic organism live off of these harvesting organisms?", "The Glueocyte is useful here. Giving your organism some mobility might be helpful.", ""),
    ("Food delivery", "The red predator doesn't have any food nearby. Can you deliver it to it?", "", ""),
    ("Move it!", "This substrate has high salinity and very low viscosity with huge nutrient chunks. A paradise for smart swimmers. Alas, we cannot use Flagellocytes.\n \nCan you still make an organism thriving in this environment?", "A technique we call mitotic propulsion is useful here.", ""),
    ("Extermination", "Some mine-laying organism is living on this plate. Can you give them a taste of their own medicine and leave the plate clean afterwards?", "", ""),
    ("Discrimination", "On this plate we have two similar species.\nCan you eradicate the red one while keeping the blue one alive? Don't leave any of your own cells on the plate when you are done.", "", ""),
    ("Avoidance", "Can you make a species reproduce to 150 cells while keeping the initial cell count low for 100 h?", "", ""),
    ("Avoidance II", "Can you make a species reproduce to 200 cells while keeping the initial cell count low for 200 h? Now the initial cells are moving.", "", ""),
    ("Nanobot", "We have a skin sample from a patient with skin cancer. \nCan you engineer an organism that can remove the cancer cells but keep the rest of the skin intact?", "", ""),
    ("Desert", "This substrate is all dried up and also has almost no food. Can you get 200 cells?", "", ""),
    ("Desert II", "Same plate but now 600 cells.", "", ""),
];

pub fn tutorial_steps(tut_idx: usize) -> Vec<(&'static str, &'static str)> {
    match tut_idx {
        0 => TUT_1.to_vec(),
        1 => TUT_2.to_vec(),
        2 => TUT_3.to_vec(),
        _ => TUT_4.to_vec(),
    }
}

const TUT_1: [(&str, &str); 11] = [
    ("Welcome to Cell Lab!", "Two tutorials are provided to make you familiar with our lab equipment. Safety procedures will be taught another day.\n \nThis first tutorial will teach you how to use our microscope.\n \nPlease start by moving to the microscope."),
    ("Changing Magnification", "Good job!\n \nWhat you see here is a Petri dish we have prepared for you.\n \nTo zoom with this microscope do an inverse pinch with two fingers.\n \nPlease increase the magnification to 300×."),
    ("Navigation", "Great!\n \nNow move the substrate so that we are looking at the brighter area at the top of the Petri dish where sunlight is visible. Zoom so that this area covers the screen.\n \nSwipe with one finger to move the substrate."),
    ("Micropipette", "I see you have used a microscope before!\n \nThis microscope is equipped with a micromanipulator. One of its uses is to insert cells from our genetics lab on the substrate.\n \nCan you insert one of our recently developed cells in the area with sunlight?\n \nTap where you want to insert the cell."),
    ("Temperature", "Not too hard!\n \nOur microscope also has a system for controlling the temperature of the substrate. Turn up the temperature to the \"Observe\" setting where the cells live but move slowly.\n \nThe temperature setting is chosen by the selector in the top right."),
    ("Incubation", "Now you should see the cells multiplying, otherwise insert a couple more in the bright area.\n \nWe want to incubate the substrate for a while so our cells attain an equilibrium.\n \nIncrease the temperature to the \"Incubate\" setting."),
    ("Cell tracking", "Now you should have a lot of cells!\n \nThis makes it hard to keep track of them but luckily the microscope has a visual tracker. The tracker overlays a marker on a selected cell and also moves the substrate to keep it in view.\n \nSet temperature to \"Observe\" again and tap on a cell to tell the microscope to track it."),
    ("DNA extraction", "Good!\n \nSometimes we bring in cells from nature, or our noses, to study. We can then extract their DNA using the micropipette to study it in the genome editor. Let's do that on one of the cells on the substrate right now.\n \nWe put a mutagen in the substrate so some cells should have mutated. Pick an interesting one and tell the tracker to follow it. Freeze the substrate before doing this."),
    ("DNA extraction", "Good job. Next step is to go to the genome editor, tap \"GENOME\" and press \"load\".\n \nThere choose \"Load from microscope\" and the micropipette will automatically extract the DNA of the cell in the tracker, sequence it, and send it in digitized form to the genome editor."),
    ("Sterilization", "Great! Now we have the genome of the mutated cell in the genome editor.\n \nYour last task is to sterilize the substrate with the built-in autoclave to prepare for the next experiment. This is done using the reset button at the top (a petri dish with an orange arrow).\n \nGood luck and keep your fingers out of the autoclave!"),
    ("Congratulations!", "You have now completed the microscope training program. Next up is the genome editor training program.\n \nPress the back arrow to exit this first tutorial."),
];

const TUT_2: [(&str, &str); 11] = [
    ("Welcome!", "This tutorial will guide you through how to use the genome editor.\n \nPlease start by going to the genome editing lab."),
    ("Overview", "Good!\n \nWhat you see here is the genome editor. It is divided in two parts:\n  - The preview window.\n  - The mode editor\n \nWe will start off by introducing the preview window. It shows you your organism at a certain age.\n \nThe slider right below the preview is used to set at what age you would like to view your organism.\n \nNow set the preview to show your organism at age 2.0 h."),
    ("Cell Modes", "Good job!\n \nThat is all we need to know about the preview for now. Now some genetics!\n \nAll cells in the human body have the same DNA, but muscle and brain cells behave very differently. This is referred to as different modes of a cell in our lab.\n \nThe genome editor can handle 40 different modes. Each mode has its own properties.\n \nOne mode is edited at a time in the genome editor and to change what mode is currently being edited we use the selector \"Edit mode\".\n \nNow let's edit the mode called M5."),
    ("Initial Mode", "Now all properties you see below the selector you just used describe properties of mode M5. You might wonder, what mode are the cells in the preview in?\n \nThey are in mode M1 because M1 is by default the initial mode. What mode is initial just tells the preview what mode to start with.\n \nNow make M5 initial instead by pressing the radio button \"Initial\"."),
    ("Property Descriptions", "Nice work!\n \nThere are a lot of different properties in each mode, more than we can go through in this tutorial. This means you will have to explore them yourself. If you want more information about any setting in the genome editor then just click on the accompanying text with an underline.\n \nNow read the text about the property \"Red color\". You might have to scroll down to see it."),
    ("Finding Properties", "Good job!\n \nNow find two more properties and make your mode M5 cells completely red."),
    ("Child Modes", "Very beautiful!\n \nIf you drag the preview time slider back and forth you see your cells dividing. Many settings control how the divisions take place.\n \nTwo important settings are what modes the two daughter cells are in. These settings are labeled \"Child 1: mode\" and \"Child 2: mode\".\n \nSet them so that when a mode M5 cell splits:\n  - Child 1 is of mode M6\n  - Child 2 is of mode M7."),
    ("Grandchild Modes", "Good job!\n \nYou should now see two different cells, one in M6 and one in M7.\n \nIncrease the preview time to 4 h to see what these cells split into."),
    ("Close the Circle", "Good job!\n \nYou should now see 4 cells. Two in mode M6 on the left and two in mode M7 on the right. The family tree looks like:\n  5 (time: 0.0 h) -> 6, 7 (time: 2.0 h) -> 6, 6, 7, 7 (time: 4.0 h)\n \nNow change the family tree into 5 -> 6, 7 -> 5, 5, 5, 5 by setting Child 1 mode = M5 and Child 2 mode = M5 of mode M6 and M7.\n \nTip: Instead of changing the selector \"Edit mode\", you can tap on cells in the preview to change what mode to edit."),
    ("Insert into Microscope", "Good job!\n \nNow your initial M5 cell splits into an M6 and an M7 cell. They will further split into two M5 cells each and the life cycle is complete.\n \nNow place one of these cells in the microscope and see how you get three types of cells, but all with the same genomes."),
    ("Congratulations!", "Excellent work!\n \nYou have now finished the genome editor tutorial and you are certified to work in our lab!\n \nGood luck with your research!"),
];

const TUT_3: [(&str, &str); 6] = [
    ("Welcome to the genetic design tutorial!", "This tutorial will guide you through how to design a basic swimming and reproducing organism.\n \nFirst go to the genome editor and make sure that mode M1 is of type Phagocyte and makes adhesin when it splits. Then set the preview time to 0.8 h."),
    ("Setting cell generation 1", "Nice work!\n \nRemember that you can press the Make adhesin text to understand what that property is.\n \nNow you should see two identical cells attached to each other. They are both in mode M1 since the initial cell in mode M1 currently splits into two cells of the same mode.\n \nNow we want to modify this so that the left cell is in mode M2 and the right is in mode M3.\nWe do this by editing mode M1:\nSet child 1: mode to M2\nSet child 2: mode to M3"),
    ("Setting cell types of generation 1", "Excellent!\n \nNow you should see two cells of different colors.\nWe want the left cell to propel our organism and the right cell to provide it with energy.\nMake sure mode M3 is a Phagocyte.\nThen edit mode M2 and make it a Flagellocyte."),
    ("Stop propulsion cell from splitting", "Great!\n \nYou now have a swimmer! You can try that it actually swims in the microscope.\n \nIt can not reproduce yet though. We want the Phagocyte in the front to split off a spore that can develop into a new swimmer.\nWe thus do not want the Flagellocyte to ever split so go to mode M2 and set the split mass to max."),
    ("Close the circle", "Great!\n \nNow you can turn up the preview time to 2.0 h.\nWe see a spore splits off from the mode M3 cell. We want this spore to be of the initial mode M1 so the life cycle is closed.\n \nEdit mode M3 and set Child 2 to be of mode M1."),
    ("Save your work", "Perfect!\n \nYour swimmer should be done now! You can try it out in the microscope. It is a good idea to save this genome for future use in the challenges."),
];

const TUT_4: [(&str, &str); 8] = [
    ("Welcome to the cell signaling tutorial!", "In this tutorial we learn the basics of cell signaling.\n \nWe have 4 different cell signaling molecules at our disposal. We call these S1, S2, S3 and S4.\n \nThe behavior of some cells are affected by the concentrations of these within the cell. In Cell Lab we refer to the affected behaviors as programmable. Some types of cells produce these signaling molecules. One of them is the Neurocyte.\n \nLet M1 be a Neurocyte and let it split into a basic two-celled swimmer:\nM1 = Neurocyte, make adhesin, child 1 = M2, child 2 = M3\nM2 = Flagellocyte\nM3 = Phagocyte"),
    ("Program swim force", "Nice work!\n \nThe Swim force of the Flagellocytes is a programmable property. Next to the Swim force-slider there is now a button with an ellipsis (...) on it. Press this button."),
    ("Set dependence", "You found it :)\n \nHere you can set the swim force to depend on the cell state instead of being a fixed value. In particular, set the input to be signal substance S1.\n \nThere are two types of dependences on the input, a linear function and a step function.\n \nChoose the first equation which is the linear dependence. This only depends on the parameters a and b. Set a=4 and b=0.\n \nNow the swim force will be high when the S1 concentration is high, and low when the S1 concentration is low."),
    ("Test it!", "Great!\n \nLet us now try out this swimmer by setting the substrate to Observe and then placing one of the M1 Neurocytes in it."),
    ("Produce some S1", "You should see your initial Neurocyte split into a swimmer, but it shouldn't swim at all. This is because the S1 concentration is 0.\n \nWe want our M1 Neurocyte to produce some S1. Neurocytes have four different pathways for producing signal substances. Each can be set to produce any of the four signal substances.\n \nGo to the mode M1 settings and look at the end. You will see a list of output settings. These settings are, just like the swim force, also programmable. For now we use a fixed value. Set the first channel to S1 and increase the first output amount to max.\n \nNow again place the M1 Neurocyte on your substrate."),
    ("Use preset", "Cool!\n \nYour swimmer should now have been swimming for a short while and then stopped. The reason it stops is because the signal molecules left over from the initial Neurocyte decay. This means the concentration quickly goes to 0 if they aren't continuously being produced.\n \nLet us change the head of the swimmer (M3) to a Neurocyte. Then go to the output settings of M3 and press the oscillator preset button."),
    ("Oscillating neurocyte", "This preset will set the four output pathways in a clever way such that the concentrations of two signal substances will start to oscillate.\n \nIndicate 1 Neurocyte adhesin connection since your Neurocyte has one connection and set channels to S1 and S2 and set the period to 1 hour. Now put an M1 Neurocyte onto the substrate again and see how the swimmer behaves!"),
    ("Tutorial finished!", "You should now see your cell swim and stop, swim and stop, and so on until it dies. Pretty neat! The signal molecules from the Neurocyte diffuse through the adhesin connection to the Flagellocyte. This happens for all cells except for Lipocytes. Lipocytes can therefore be used similarly to how glial cells function in animals.\n \nYou have now finished the tutorial and are ready for some neuroscience!"),
];