//! Local pet settings and selection (upstream `hermes_cli/pets.py`
//! `_cmd_list --installed`, `_cmd_select`, `_cmd_off`, `_cmd_scale`
//! and `agent/pet/store.py` installed layout).
//!
//! Only already-installed pets under the confined profile `pets/`
//! directory are read here: `<home>/pets/<slug>/pet.json`
//! (`id`, `displayName`, `description`, `spritesheetPath`) plus a
//! spritesheet file. Gallery fetch/install and rendering stay
//! refused by name in `cli_tails_c::run_pets` (F19/F20/F21 scope).
//!
//! Config surface: `display.pet.slug` (empty/unset = upstream
//! implicit first-installed selection, resolved by later renderer
//! tasks), `display.pet.enabled` (false until selected), and
//! `display.pet.scale` (default 0.33 upstream; here clamped
//! inclusive to 0.1..=3.0). `select` persists slug+enabled
//! together under the shared config write lock; `off` clears
//! `enabled` only; `scale` writes `scale` only.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::tui::{ConfigEdit, try_update_profile_config};

/// Inclusive `display.pet.scale` bounds (upstream
/// `agent/pet/constants.py` `MIN_SCALE`/`MAX_SCALE`).
pub(crate) const MIN_SCALE: f64 = 0.1;
pub(crate) const MAX_SCALE: f64 = 3.0;

/// Conventional spritesheet names probed when `pet.json` declares
/// none (upstream `store.py::_resolve_spritesheet`).
const SPRITESHEET_NAMES: [&str; 4] = [
    "spritesheet.webp",
    "spritesheet.png",
    "sprite.webp",
    "sprite.png",
];

/// One installed pet: metadata from `<pets-dir>/<slug>/pet.json`
/// plus its resolved spritesheet path (upstream `InstalledPet`).
#[derive(Clone, Debug)]
pub(crate) struct InstalledPet {
    pub(crate) slug: String,
    pub(crate) display_name: String,
    pub(crate) directory: PathBuf,
    pub(crate) spritesheet: PathBuf,
}

/// The profile-scoped pets directory (`<home>/pets`, upstream
/// `store.pets_dir()`).
pub(crate) fn pets_dir(home: &Path) -> PathBuf {
    home.join("pets")
}

/// Validate a slug (or bare filename) as one confined path segment.
///
/// Rejects empty, `.`/`..`, leading-dot (covers `.thumbs`),
/// separators, control/whitespace, and characters outside
/// `[A-Za-z0-9._-]` so `<pets-dir>/<slug>` can never escape the
/// pets directory.
pub(crate) fn valid_bare_name(raw: &str) -> Option<String> {
    let name = raw.trim();
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.starts_with('.')
        || name.ends_with('.')
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return None;
    }
    Some(name.to_owned())
}

/// The confined pet directory for a validated slug: it must be a
/// direct, non-symlink child of the canonical pets directory.
fn confined_pet_dir(home: &Path, slug: &str) -> Option<PathBuf> {
    let root = pets_dir(home);
    let root_canon = std::fs::canonicalize(&root).ok()?;
    let dir = root.join(slug);
    let meta = std::fs::symlink_metadata(&dir).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    let dir_canon = std::fs::canonicalize(&dir).ok()?;
    if dir_canon.parent() != Some(root_canon.as_path()) {
        return None;
    }
    Some(dir)
}

/// Whether `path` is a non-symlink regular file whose canonical
/// parent is the canonical pet directory.
fn is_confined_file(directory: &Path, path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return false;
    }
    let (Ok(dir_canon), Ok(path_canon)) = (
        std::fs::canonicalize(directory),
        std::fs::canonicalize(path),
    ) else {
        return false;
    };
    path_canon.parent() == Some(dir_canon.as_path())
}

/// Read `<dir>/pet.json` as a JSON object; missing, unreadable, or
/// non-object content yields an empty object (upstream
/// `store.py::_read_pet_json`, including its UTF-8 BOM tolerance).
fn read_pet_json(directory: &Path) -> Value {
    let path = directory.join("pet.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Value::Object(Default::default());
    };
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    match serde_json::from_str::<Value>(text) {
        Ok(v @ Value::Object(_)) => v,
        _ => Value::Object(Default::default()),
    }
}

/// Text form of a `pet.json` field: strings trimmed with
/// control characters (ANSI escapes, newlines) flattened to
/// spaces so bundle-supplied names cannot forge terminal
/// lines, other scalars stringified, missing/blank yields
/// `fallback`.
fn pet_json_text(meta: &Value, key: &str, fallback: &str) -> String {
    match meta.get(key) {
        Some(Value::String(s)) => {
            let cleaned: String = s
                .chars()
                .map(|ch| if ch.is_control() { ' ' } else { ch })
                .collect();
            let t = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
            if t.is_empty() { fallback.to_owned() } else { t }
        }
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => b.to_string(),
        _ => fallback.to_owned(),
    }
}

/// Honor a validated `spritesheetPath`, else probe the conventional
/// names, else the stable `spritesheet.webp` default (which may not
/// exist; callers check `is_file()` — upstream `exists`).
fn resolve_spritesheet(directory: &Path, meta: &Value) -> PathBuf {
    let mut names: Vec<String> = Vec::new();
    if let Some(declared) = meta
        .get("spritesheetPath")
        .and_then(Value::as_str)
        .and_then(valid_bare_name)
    {
        names.push(declared);
    }
    names.extend(SPRITESHEET_NAMES.iter().map(|s| (*s).to_owned()));
    for name in names {
        let candidate = directory.join(&name);
        if is_confined_file(directory, &candidate) {
            return candidate;
        }
    }
    directory.join("spritesheet.webp")
}

/// Load the pet for `slug` from the confined profile pets
/// directory, or `None` if the slug is invalid or no such confined
/// directory exists. Mirrors upstream `store.load_pet`: the
/// spritesheet need not exist for a pet to load.
pub(crate) fn load_pet(home: &Path, slug: &str) -> Option<InstalledPet> {
    let slug = valid_bare_name(slug)?;
    let directory = confined_pet_dir(home, &slug)?;
    let meta = read_pet_json(&directory);
    let display_name = pet_json_text(&meta, "displayName", &slug);
    let spritesheet = resolve_spritesheet(&directory, &meta);
    Some(InstalledPet {
        slug,
        display_name,
        directory,
        spritesheet,
    })
}

/// Every installed pet (confined dirs whose spritesheet is on
/// disk), sorted by slug (upstream `store.installed_pets`).
pub(crate) fn installed_pets(home: &Path) -> Vec<InstalledPet> {
    let root = pets_dir(home);
    let Ok(entries) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut slugs: Vec<String> = entries
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|n| valid_bare_name(&n))
        .collect();
    slugs.sort();
    slugs.dedup();
    slugs
        .into_iter()
        .filter_map(|slug| load_pet(home, &slug))
        .filter(|pet| pet.directory.is_dir() && pet.spritesheet.is_file())
        .collect()
}

/// `pets list --installed` lines (upstream `_cmd_list` installed
/// branch, including the empty-list hint).
pub(crate) fn installed_pets_lines(home: &Path) -> Vec<String> {
    let pets = installed_pets(home);
    if pets.is_empty() {
        return vec!["No pets installed. Try: hermes pets install boba".to_owned()];
    }
    let mut lines = vec![format!("Installed pets ({}):", pets.len())];
    for pet in &pets {
        lines.push(format!("  {:<24} {}", pet.slug, pet.display_name));
    }
    lines
}

/// The mutable `display.pet` mapping, promoting `display` and
/// `pet` to mappings when missing or not mappings already.
fn ensure_pet_section(root: &mut Value) -> &mut serde_json::Map<String, Value> {
    if !root.is_object() {
        *root = Value::Object(Default::default());
    }
    let root_map = root.as_object_mut().expect("object ensured above");
    let display = root_map
        .entry("display".to_owned())
        .or_insert_with(|| Value::Object(Default::default()));
    if !display.is_object() {
        *display = Value::Object(Default::default());
    }
    let pet = display
        .as_object_mut()
        .expect("object ensured above")
        .entry("pet".to_owned())
        .or_insert_with(|| Value::Object(Default::default()));
    if !pet.is_object() {
        *pet = Value::Object(Default::default());
    }
    pet.as_object_mut().expect("object ensured above")
}

/// Persist any subset of `display.pet.{slug,enabled,scale}` under
/// the shared config write lock in one transaction (upstream
/// `_update_pet_config` + `save_config`).
fn update_pet_config(
    home: &Path,
    slug: Option<&str>,
    enabled: Option<bool>,
    scale: Option<f64>,
) -> Result<(), String> {
    try_update_profile_config(home, |root| {
        let pet = ensure_pet_section(root);
        if let Some(slug) = slug {
            pet.insert("slug".to_owned(), Value::String(slug.to_owned()));
        }
        if let Some(enabled) = enabled {
            pet.insert("enabled".to_owned(), Value::Bool(enabled));
        }
        if let Some(scale) = scale {
            let number = serde_json::Number::from_f64(scale)
                .ok_or_else(|| format!("invalid pet scale: {scale}"))?;
            pet.insert("scale".to_owned(), Value::Number(number));
        }
        Ok(ConfigEdit::Write(()))
    })
}

/// Persist `slug` as the active pet with `enabled=true` (upstream
/// `_set_active`). The slug must name an installed pet (confined
/// dir with a spritesheet on disk); any other slug refuses before
/// any write.
pub(crate) fn select_pet(home: &Path, slug: &str) -> Result<InstalledPet, String> {
    let shown = slug.trim();
    let pet = load_pet(home, shown)
        .filter(|pet| pet.directory.is_dir() && pet.spritesheet.is_file())
        .ok_or_else(|| format!("'{shown}' is not installed — run: hermes pets install {shown}"))?;
    update_pet_config(home, Some(&pet.slug), Some(true), None)?;
    Ok(pet)
}

/// `select_pet` plus the upstream success line.
pub(crate) fn select_pet_line(home: &Path, slug: &str) -> Result<String, String> {
    let pet = select_pet(home, slug)?;
    Ok(format!(
        "✓ active pet set to {} (display.pet.slug={}, enabled)",
        pet.display_name, pet.slug
    ))
}

/// Clear `display.pet.enabled` only; the slug is retained
/// (upstream `_cmd_off`).
pub(crate) fn disable_pet(home: &Path) -> Result<(), String> {
    update_pet_config(home, None, Some(false), None)
}

/// `disable_pet` plus the upstream success line.
pub(crate) fn off_pet_line(home: &Path) -> Result<String, String> {
    disable_pet(home)?;
    Ok("✓ pet disabled (display.pet.enabled=false)".to_owned())
}

/// Parse and persist `display.pet.scale` (upstream
/// `set_pet_scale`): the value must be a finite number, clamped
/// inclusive to `MIN_SCALE..=MAX_SCALE`. Non-numeric or
/// non-finite input refuses before any write, so a YAML/JSON
/// number is always persisted.
pub(crate) fn set_pet_scale(home: &Path, factor: &str) -> Result<f64, String> {
    let shown = factor.trim();
    let parsed = shown
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("not a number: '{shown}' — try a value like 0.5"))?;
    let scale = parsed.clamp(MIN_SCALE, MAX_SCALE);
    update_pet_config(home, None, None, Some(scale))?;
    Ok(scale)
}

/// Upstream `%g` scale text (6 significant digits, trailing
/// zeros dropped): `0.5`, `0.1`, `3`, `1.23456789` as `1.23457`.
/// The clamped range (0.1..=3.0) never needs exponent form.
fn format_scale(scale: f64) -> String {
    if scale == 0.0 {
        return "0".to_owned();
    }
    let sci = format!("{scale:.5e}");
    let (mantissa, exp_text) = sci.split_once('e').expect("scientific form");
    let exp: i32 = exp_text.parse().expect("exponent");
    let mut digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    if exp >= 0 {
        let int_len = (exp + 1) as usize;
        let mut out = String::new();
        for i in 0..int_len {
            out.push(digits.chars().nth(i).unwrap_or('0'));
        }
        if digits.len() > int_len {
            out.push('.');
            out.push_str(&digits[int_len..]);
        }
        out
    } else {
        format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    }
}

/// `set_pet_scale` plus the upstream success line.
pub(crate) fn set_pet_scale_line(home: &Path, factor: &str) -> Result<String, String> {
    let scale = set_pet_scale(home, factor)?;
    Ok(format!(
        "✓ pet scale set to {} (display.pet.scale)",
        format_scale(scale)
    ))
}

/// Parse one numbered-picker answer (upstream `_interactive_pick`):
/// empty defaults to the first pet, non-numeric input is a
/// cancellation, and an out-of-range number is an invalid
/// selection. Errors are bare; the `✗ ` prefix is the caller's.
pub(crate) fn parse_pick(line: &str, len: usize) -> Result<usize, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return if len > 0 {
            Ok(0)
        } else {
            Err("invalid selection".to_owned())
        };
    }
    match trimmed.parse::<usize>() {
        Ok(n) if n >= 1 && n <= len => Ok(n - 1),
        Ok(_) => Err("invalid selection".to_owned()),
        Err(_) => Err("cancelled".to_owned()),
    }
}

/// Offer the existing numbered selection for `pets select` with no
/// slug (upstream `_interactive_pick`): print the numbered list,
/// prompt `Select a pet [1]: `, and read one line from stdin.
pub(crate) fn prompt_pet_selection(home: &Path) -> Result<InstalledPet, String> {
    let pets = installed_pets(home);
    if pets.is_empty() {
        return Err("no pets installed — run: hermes pets install boba".to_owned());
    }
    println!("Installed pets:");
    for (idx, pet) in pets.iter().enumerate() {
        println!("  {}. {:<24} {}", idx + 1, pet.slug, pet.display_name);
    }
    print!("Select a pet [1]: ");
    std::io::stdout()
        .flush()
        .map_err(|e| format!("cannot prompt for pet selection: {e}"))?;
    let stdin = std::io::stdin();
    let mut line = String::new();
    let n = stdin
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("cannot read pet selection: {e}"))?;
    if n == 0 {
        return Err("cancelled".to_owned());
    }
    let idx = parse_pick(&line, pets.len())?;
    Ok(pets[idx].clone())
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::ExitCode;

    use crate::cli_tails_c::{PetsArgs, PetsCommand, run_pets_at_home};
    use crate::pets::{
        installed_pets, installed_pets_lines, off_pet_line, parse_pick, select_pet_line,
        set_pet_scale, set_pet_scale_line,
    };

    fn write_pet_fixture(home: &Path) {
        let dir = home.join("pets").join("boba");
        std::fs::create_dir_all(&dir).expect("pet dir");
        std::fs::write(
            dir.join("pet.json"),
            r#"{"id":"boba","displayName":"Boba","description":"A calm pet","spritesheetPath":"spritesheet.png"}"#,
        )
        .expect("pet.json");
        std::fs::write(dir.join("spritesheet.png"), b"\x89PNG\r\n\x1a\nfixture")
            .expect("spritesheet");
    }

    fn pet_config(home: &Path) -> serde_json::Value {
        let doc = crate::tui::read_profile_config(home).expect("read config");
        doc["display"]["pet"].clone()
    }

    #[test]
    fn pets_display_name_strips_control_characters() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_pet_fixture(home);
        std::fs::write(
            home.join("pets").join("boba").join("pet.json"),
            serde_json::json!({
                "id": "boba",
                "displayName": "Evil\u{1b}[31mPet\nForged line",
                "spritesheetPath": "spritesheet.png"
            })
            .to_string(),
        )
        .expect("rewrite pet.json with control chars");
        let pets = installed_pets(home);
        assert_eq!(pets.len(), 1);
        assert_eq!(pets[0].display_name, "Evil [31mPet Forged line");
        assert!(
            pets[0].display_name.chars().all(|c| !c.is_control()),
            "no control characters survive: {:?}",
            pets[0].display_name
        );
    }

    #[test]
    fn pets_select_off_scale_profile_only() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "display:\n  pet:\n    slug: \"\"\n    enabled: false\n    scale: 0.33\n",
        )
        .expect("seed config");

        // No pets installed yet: upstream empty-list line, nothing enabled.
        assert_eq!(
            installed_pets_lines(home),
            vec!["No pets installed. Try: hermes pets install boba".to_owned()]
        );
        assert_eq!(pet_config(home)["enabled"], serde_json::json!(false));

        write_pet_fixture(home);
        let pets = installed_pets(home);
        assert_eq!(pets.len(), 1, "one installed fixture");
        assert_eq!(pets[0].slug, "boba");
        assert_eq!(pets[0].display_name, "Boba");
        assert_eq!(pets[0].directory, home.join("pets").join("boba"));
        let lines = installed_pets_lines(home);
        assert_eq!(lines[0], "Installed pets (1):");
        assert!(lines[1].contains("boba"), "{lines:?}");
        assert!(lines[1].contains("Boba"), "{lines:?}");

        // Invalid / uninstalled slugs refuse and change nothing.
        for bad in ["missing", "../boba", "bad/slug", "..", ""] {
            let err =
                select_pet_line(home, bad).expect_err("invalid or uninstalled slug must refuse");
            assert!(err.contains("is not installed"), "{bad:?}: {err}");
            let cfg = pet_config(home);
            assert_eq!(cfg["slug"], serde_json::json!(""), "bad={bad:?} cfg={cfg}");
            assert_eq!(cfg["enabled"], serde_json::json!(false), "bad={bad:?}");
        }

        // Valid select persists slug + enabled together; scale untouched.
        let line = select_pet_line(home, "boba").expect("select boba");
        assert_eq!(
            line,
            "✓ active pet set to Boba (display.pet.slug=boba, enabled)"
        );
        let cfg = pet_config(home);
        assert_eq!(cfg["slug"], serde_json::json!("boba"), "{cfg}");
        assert_eq!(cfg["enabled"], serde_json::json!(true), "{cfg}");
        assert_eq!(cfg["scale"].as_f64(), Some(0.33), "{cfg}");

        // Exact scale bounds (inclusive clamp 0.1..=3.0).
        let cases = [
            ("0.01", 0.1, "0.1"),
            ("99", 3.0, "3"),
            ("0.1", 0.1, "0.1"),
            ("3.0", 3.0, "3"),
            ("0.5", 0.5, "0.5"),
            ("1.23456789", 1.23456789, "1.23457"),
            ("0.3333333333", 0.3333333333, "0.333333"),
        ];
        for (input, want, shown) in cases {
            let got = set_pet_scale(home, input).expect("scale parses");
            assert_eq!(got, want, "input={input}");
            assert_eq!(
                pet_config(home)["scale"].as_f64(),
                Some(want),
                "input={input}"
            );
            let line = set_pet_scale_line(home, input).expect("scale line");
            assert_eq!(
                line,
                format!("✓ pet scale set to {shown} (display.pet.scale)"),
                "input={input}"
            );
        }
        set_pet_scale(home, "0.5").expect("reset scale to 0.5");
        // Non-numeric and non-finite values refuse without writing.
        for bad in ["abc", "inf", "-inf", "NaN", ""] {
            let err = set_pet_scale(home, bad).expect_err("bad scale must refuse");
            assert!(err.contains("not a number"), "{bad:?}: {err}");
            assert_eq!(
                pet_config(home)["scale"].as_f64(),
                Some(0.5),
                "bad={bad:?} must not rewrite scale"
            );
        }

        // Numbered-picker parsing (upstream `_interactive_pick` rules).
        assert_eq!(parse_pick("", 1).expect("default pick"), 0);
        assert_eq!(parse_pick("1", 1).expect("first pick"), 0);
        assert!(
            parse_pick("x", 1)
                .expect_err("non-numeric")
                .contains("cancelled")
        );
        assert!(
            parse_pick("2", 1)
                .expect_err("out of range")
                .contains("invalid selection")
        );
        assert!(
            parse_pick("0", 1)
                .expect_err("zero")
                .contains("invalid selection")
        );

        // Off clears enabled only; slug and scale are retained.
        let line = off_pet_line(home).expect("off");
        assert_eq!(line, "✓ pet disabled (display.pet.enabled=false)");
        let cfg = pet_config(home);
        assert_eq!(cfg["enabled"], serde_json::json!(false), "{cfg}");
        assert_eq!(cfg["slug"], serde_json::json!("boba"), "{cfg}");
        assert_eq!(cfg["scale"].as_f64(), Some(0.5), "{cfg}");

        // CLI wiring over the same home: real verbs succeed, bad ones
        // fail, and gallery/render verbs still refuse by name.
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::List {
                        query: None,
                        installed: true,
                        limit: None,
                    })
                }
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Select {
                        slug: Some("boba".into())
                    })
                }
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(pet_config(home)["enabled"], serde_json::json!(true));
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Select {
                        slug: Some("missing".into())
                    })
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Scale {
                        factor: "bogus".into()
                    })
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Off)
                }
            ),
            ExitCode::SUCCESS
        );
        let cfg = pet_config(home);
        assert_eq!(cfg["enabled"], serde_json::json!(false), "{cfg}");
        assert_eq!(cfg["slug"], serde_json::json!("boba"), "{cfg}");
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::Show {
                        slug: None,
                        state: None,
                        cycle: false,
                        once: false,
                        mode: None,
                        scale: None,
                    })
                }
            ),
            ExitCode::FAILURE,
            "rendering stays refused in F18"
        );
        assert_eq!(
            run_pets_at_home(
                home,
                PetsArgs {
                    command: Some(PetsCommand::List {
                        query: None,
                        installed: false,
                        limit: None,
                    })
                }
            ),
            ExitCode::FAILURE,
            "gallery list stays refused in F18"
        );
    }
}
