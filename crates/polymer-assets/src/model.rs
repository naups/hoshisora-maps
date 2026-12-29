use crate::pack::{LayeredAssetSource, normalize_namespaced_id, resolve_asset_path};
use hoshisora_protocol::{BlockAppearanceEntry, TintKind, VisualKind};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) mod chest;
pub(crate) mod obj;
pub use obj::ObjTriangle;

const MAX_PARENT_DEPTH: usize = 16;

pub const FACE_DOWN: usize = 0;
pub const FACE_UP: usize = 1;
pub const FACE_NORTH: usize = 2;
pub const FACE_SOUTH: usize = 3;
pub const FACE_WEST: usize = 4;
pub const FACE_EAST: usize = 5;
pub const CULL_NONE: u8 = 255;

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedFace {
    pub tex_id: String,
    /// Normalized in Minecraft `0.0..=16.0` texture space.
    pub uv: [f32; 4],
    /// Whether the crop references the clockwise quarter-turn of this texture.
    pub quarter_turn: bool,
    pub tint: bool,
    pub cull_face: u8,
    pub force_translucent: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedCuboid {
    pub from: [f32; 3],
    pub to: [f32; 3],
    /// Order: `-Y, +Y, -Z, +Z, -X, +X` (down, up, north, south, west, east).
    pub faces: [Option<ResolvedFace>; 6],
    /// `0` = none, `1` = X, `2` = Y, `3` = Z
    pub rot_axis: u8,
    pub rot_angle: f32,
    pub rot_origin: [f32; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel {
    pub cuboids: Vec<ResolvedCuboid>,
    pub top_texture: Option<String>,
    pub primary_texture: Option<String>,
    pub tint_hint: TintKind,
    /// `neoforge:obj` mesh triangles; empty for element models.
    pub triangles: Vec<obj::ObjTriangle>,
    pub synthesized_from_particle: bool,
    pub hidden: bool,
}

#[derive(Debug, Clone)]
struct VariantApply {
    model: String,
    rot_x: i32,
    rot_y: i32,
}

/// Splits `"ns:block[a=1,b=2]"` into `("ns:block", {"a": "1", "b": "2"})`.
#[must_use]
pub fn parse_canonical_key(canonical_key: &str) -> (&str, BTreeMap<String, String>) {
    let trimmed = canonical_key.trim();
    let Some(open) = trimmed.find('[') else {
        return (trimmed, BTreeMap::new());
    };
    let Some(close) = trimmed.rfind(']') else {
        return (trimmed, BTreeMap::new());
    };
    if close <= open {
        return (trimmed, BTreeMap::new());
    }
    let name = &trimmed[..open];
    let mut props = BTreeMap::new();
    for pair in trimmed[open + 1..close].split(',') {
        let pair = pair.trim();
        if let Some((k, v)) = pair.split_once('=') {
            props.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    (name, props)
}

/// Normalizes a blockstate key by adding default `"minecraft:"` namespace and sorting properties.
#[must_use]
pub fn canonicalize_key(canonical_key: &str) -> String {
    let (raw_name, props) = parse_canonical_key(canonical_key);
    let name = normalize_namespaced_id(raw_name);
    if props.is_empty() {
        return name;
    }
    let mut out = String::with_capacity(name.len() + props.len() * 16 + 2);
    out.push_str(&name);
    out.push('[');
    for (i, (k, v)) in props.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push('=');
        out.push_str(v);
    }
    out.push(']');
    out
}

/// Resolves a blockstate (and optional manifest entry) into cuboids & resolved texture IDs.
#[must_use]
pub fn resolve_block_model(
    source: &LayeredAssetSource,
    canonical_key: &str,
    manifest_entry: Option<&BlockAppearanceEntry>,
) -> Option<ResolvedModel> {
    let mut visited_states = HashSet::new();
    resolve_block_model_inner(source, canonical_key, manifest_entry, &mut visited_states)
}

fn resolve_block_model_inner(
    source: &LayeredAssetSource,
    canonical_key: &str,
    manifest_entry: Option<&BlockAppearanceEntry>,
    visited_states: &mut HashSet<String>,
) -> Option<ResolvedModel> {
    let canon = canonicalize_key(canonical_key);
    if !visited_states.insert(canon.clone()) {
        return None;
    }
    let (block_id, props) = parse_canonical_key(&canon);
    if is_air_id(block_id) {
        return None;
    }
    let is_fluid = is_fluid_block(block_id) || manifest_entry.is_some_and(|e| e.is_fluid);
    if is_invisible_technical_block(block_id, &props)
        || (!is_fluid
            && manifest_entry.is_some_and(|e| e.render_shape.as_deref() == Some("INVISIBLE")))
    {
        return Some(ResolvedModel {
            cuboids: Vec::new(),
            top_texture: None,
            primary_texture: None,
            tint_hint: TintKind::None,
            triangles: Vec::new(),
            synthesized_from_particle: false,
            hidden: true,
        });
    }

    let mut cuboids = Vec::new();
    let mut triangles = Vec::new();
    let mut synthesized_from_particle = false;
    let mut resolved_via_blockstate = false;

    // 1. Direct blockstate JSON (vanilla or Polymer pack override like farmersdelight:stove or minecraft:note_block)
    let bs_path = resolve_asset_path("blockstates", block_id, "json");
    if let Some(bs_json) = source.read_json(&bs_path) {
        apply_blockstate_json(
            source,
            &bs_json,
            &props,
            &mut cuboids,
            &mut triangles,
            &mut synthesized_from_particle,
        );
    }
    if cuboids.is_empty()
        && let Some(vanilla_json) = source.read_vanilla_json(&bs_path)
    {
        apply_blockstate_json(
            source,
            &vanilla_json,
            &props,
            &mut cuboids,
            &mut triangles,
            &mut synthesized_from_particle,
        );
    }
    if !cuboids.is_empty() || !triangles.is_empty() {
        resolved_via_blockstate = true;
    }

    let rot_y = infer_props_rot_y(&props);

    // 2. Manifest explicit model_id (supports PolymerBlock & DisplayEntity item wrappers)
    if cuboids.is_empty()
        && triangles.is_empty()
        && let Some(entry) = manifest_entry
        && let Some(model_ref) = entry.model_id.as_deref()
    {
        resolve_model_or_item_ref(
            source,
            model_ref,
            &props,
            0,
            rot_y,
            &mut cuboids,
            &mut triangles,
            &mut synthesized_from_particle,
        );
    }

    // 3. Polymer item-model wrappers (`assets/<ns>/items/-/block/<name>.json`, `assets/<ns>/items/<name>.json`)
    if cuboids.is_empty() && triangles.is_empty() {
        let (ns, path) = split_ns(block_id);
        let stripped = strip_model_type_prefix(path);
        let item_candidates = [
            format!("assets/{ns}/items/-/block/{stripped}.json"),
            format!("assets/{ns}/items/{stripped}.json"),
        ];
        resolve_item_candidates(
            source,
            &item_candidates,
            &props,
            0,
            rot_y,
            &mut cuboids,
            &mut triangles,
            &mut synthesized_from_particle,
        );
    }

    // 4. Direct model fallback (`assets/<ns>/models/block/<name>.json` or `models/item/<name>.json`)
    if cuboids.is_empty() && triangles.is_empty() {
        let (ns, path) = split_ns(block_id);
        for direct in [format!("{ns}:block/{path}"), format!("{ns}:item/{path}")] {
            if source.contains(&resolve_asset_path("models", &direct, "json")) {
                triangles.extend(resolve_model_chain(
                    source,
                    &direct,
                    0,
                    rot_y,
                    &mut cuboids,
                    &mut synthesized_from_particle,
                ));
                if !cuboids.is_empty() || !triangles.is_empty() {
                    break;
                }
            }
        }
    }

    // 5. Manifest explicit `textures` map fallback
    if cuboids.is_empty()
        && triangles.is_empty()
        && let Some(entry) = manifest_entry
        && !entry.textures.is_empty()
    {
        let tex_map: HashMap<String, TextureEntry> = entry
            .textures
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    TextureEntry {
                        value: normalize_namespaced_id(v),
                        force_translucent: false,
                    },
                )
            })
            .collect();
        let allow_particle = entry.is_full_cube == Some(true) || has_structural_texture(&tex_map);
        if entry.is_full_cube == Some(true) && !has_structural_texture(&tex_map) {
            synthesized_from_particle = true;
        }
        cuboids.extend(synthesize_cube_from_textures(
            &tex_map,
            false,
            allow_particle,
        ));
    }

    // 6. Manifest `client_blockstate` fallback or visible DisplayEntity attachment (e.g. wall_lantern -> lantern)
    if let Some(entry) = manifest_entry
        && let Some(client_bs) = entry.client_blockstate.as_deref()
    {
        if entry.visual_kind == VisualKind::DisplayEntity {
            if !resolved_via_blockstate
                && let Some(cb_cuboids) =
                    resolve_visible_client_blockstate(source, client_bs, visited_states)
            {
                cuboids.extend(cb_cuboids.0);
                triangles.extend(cb_cuboids.1);
            }
        } else if cuboids.is_empty()
            && triangles.is_empty()
            && let Some(resolved) =
                resolve_block_model_inner(source, client_bs, None, visited_states)
        {
            cuboids = resolved.cuboids;
            triangles = resolved.triangles;
        }
    }

    // 7. Built-in vanilla fallback geometry when vanilla cache is absent
    // Keep curated builtin shapes for fluid-like particle stubs (water/lava heights).
    if (cuboids.is_empty() || synthesized_from_particle)
        && triangles.is_empty()
        && let Some(builtin) = builtin_block_model(block_id, &props)
    {
        return Some(builtin);
    }

    if cuboids.is_empty() && triangles.is_empty() {
        return None;
    }

    Some(finalize_resolved_model(
        cuboids,
        triangles,
        block_id,
        manifest_entry.map(|e| e.tint),
        synthesized_from_particle,
    ))
}

fn strip_model_type_prefix(path: &str) -> &str {
    path.strip_prefix("block/")
        .or_else(|| path.strip_prefix("item/"))
        .unwrap_or(path)
}

fn infer_props_rot_y(props: &BTreeMap<String, String>) -> i32 {
    if let Some(facing) = props.get("facing").map(String::as_str) {
        return match facing {
            "east" => 90,
            "south" => 180,
            "west" => 270,
            _ => 0,
        };
    }
    if let Some(rot) = props.get("rotation").and_then(|s| s.parse::<i32>().ok()) {
        return ((rot.rem_euclid(16) + 2) / 4 % 4) * 90;
    }
    0
}

fn resolve_item_candidates(
    source: &LayeredAssetSource,
    candidates: &[String],
    props: &BTreeMap<String, String>,
    rot_x: i32,
    rot_y: i32,
    out: &mut Vec<ResolvedCuboid>,
    triangles: &mut Vec<obj::ObjTriangle>,
    synthesized_from_particle: &mut bool,
) -> bool {
    for cand in candidates {
        if let Some(item_json) = source.read_json(cand)
            && let Some(refs) = extract_item_model_refs(&item_json, props)
        {
            for r in refs {
                triangles.extend(resolve_model_chain(
                    source,
                    &r,
                    rot_x,
                    rot_y,
                    out,
                    synthesized_from_particle,
                ));
            }
            if !out.is_empty() || !triangles.is_empty() {
                return true;
            }
        }
    }
    false
}

fn resolve_visible_client_blockstate(
    source: &LayeredAssetSource,
    client_bs: &str,
    visited_states: &mut HashSet<String>,
) -> Option<(Vec<ResolvedCuboid>, Vec<obj::ObjTriangle>)> {
    let canon = canonicalize_key(client_bs);
    let (cb_id, cb_props) = parse_canonical_key(&canon);
    if is_air_id(cb_id)
        || matches!(
            cb_id,
            "minecraft:water"
                | "minecraft:flowing_water"
                | "minecraft:lava"
                | "minecraft:flowing_lava"
        )
    {
        return None;
    }
    // Polymer hides hitbox proxy variants (e.g. soul_campfire, pale_oak_sapling) with polymer:block/empty.
    let bs_path = resolve_asset_path("blockstates", cb_id, "json");
    if let Some(bs_json) = source.read_json(&bs_path) {
        let applies = select_blockstate_applies(&bs_json, &cb_props);
        if !applies.is_empty() {
            let mut cuboids = Vec::new();
            let mut triangles = Vec::new();
            let mut synthesized_from_particle = false;
            for apply in applies {
                apply_variant(
                    source,
                    &apply,
                    &cb_props,
                    &mut cuboids,
                    &mut triangles,
                    &mut synthesized_from_particle,
                );
            }
            return (!cuboids.is_empty() || !triangles.is_empty()).then_some((cuboids, triangles));
        }
    }
    resolve_block_model_inner(source, client_bs, None, visited_states)
        .map(|r| (r.cuboids, r.triangles))
}

fn resolve_model_or_item_ref(
    source: &LayeredAssetSource,
    model_ref: &str,
    props: &BTreeMap<String, String>,
    rot_x: i32,
    rot_y: i32,
    out: &mut Vec<ResolvedCuboid>,
    triangles: &mut Vec<obj::ObjTriangle>,
    synthesized_from_particle: &mut bool,
) {
    let model_json_path = resolve_asset_path("models", model_ref, "json");
    if source.contains(&model_json_path) {
        triangles.extend(resolve_model_chain(
            source,
            model_ref,
            rot_x,
            rot_y,
            out,
            synthesized_from_particle,
        ));
        return;
    }

    let normalized = normalize_namespaced_id(model_ref);
    let (ns, path) = split_ns(&normalized);
    let stripped = strip_model_type_prefix(path);
    let mut item_candidates = vec![format!("assets/{ns}/items/{path}.json")];
    if stripped != path {
        item_candidates.push(format!("assets/{ns}/items/{stripped}.json"));
    }
    item_candidates.push(format!("assets/{ns}/items/-/block/{stripped}.json"));
    if resolve_item_candidates(
        source,
        &item_candidates,
        props,
        rot_x,
        rot_y,
        out,
        triangles,
        synthesized_from_particle,
    ) {
        return;
    }

    // Even if JSON wasn't on disk, try model_chain in case `model_ref` is a built-in template
    triangles.extend(resolve_model_chain(
        source,
        model_ref,
        rot_x,
        rot_y,
        out,
        synthesized_from_particle,
    ));
}

fn apply_blockstate_json(
    source: &LayeredAssetSource,
    bs_json: &Value,
    props: &BTreeMap<String, String>,
    cuboids: &mut Vec<ResolvedCuboid>,
    triangles: &mut Vec<obj::ObjTriangle>,
    synthesized_from_particle: &mut bool,
) {
    for apply in select_blockstate_applies(bs_json, props) {
        apply_variant(
            source,
            &apply,
            props,
            cuboids,
            triangles,
            synthesized_from_particle,
        );
    }
}

fn apply_variant(
    source: &LayeredAssetSource,
    apply: &VariantApply,
    props: &BTreeMap<String, String>,
    cuboids: &mut Vec<ResolvedCuboid>,
    triangles: &mut Vec<obj::ObjTriangle>,
    synthesized_from_particle: &mut bool,
) {
    // Only replace the particle-only vanilla stub. Preserve explicit resource-pack geometry.
    if matches!(
        apply.model.as_str(),
        "minecraft:block/chest" | "block/chest"
    ) && let Some(model) = source.read_json("assets/minecraft/models/block/chest.json")
        && model.get("elements").is_none()
        && model.get("parent").is_none()
        && model.pointer("/textures/particle").is_some()
    {
        let kind = props.get("type").map_or("single", String::as_str);
        cuboids.extend(chest::closed(kind, infer_props_rot_y(props)));
        return;
    }

    // The press and mill item models include the moving parts in their idle pose.
    if matches!(
        apply.model.as_str(),
        "create:block/mechanical_press/block" | "create:block/millstone/block"
    ) {
        let start = cuboids.len();
        let item = format!("{}/item", apply.model.trim_end_matches("/block"));
        triangles.extend(resolve_model_chain(
            source,
            &item,
            apply.rot_x,
            apply.rot_y,
            cuboids,
            synthesized_from_particle,
        ));
        if cuboids.len() > start {
            if apply.model == "create:block/mechanical_press/block" {
                for c in &mut cuboids[start..] {
                    c.from[1] -= 0.25;
                    c.to[1] -= 0.25;
                    c.rot_origin[1] -= 0.25;
                }
            }
            return;
        }
    }
    let start = cuboids.len();
    let tri_start = triangles.len();
    // Create's crushing wheel blockstates omit axis rotation; the BER applies it.
    let (rot_x, rot_y) = if matches!(
        apply.model.as_str(),
        "create:block/crushing_wheel/block" | "create:block/crushing_wheel/particle"
    ) && apply.rot_x == 0
        && apply.rot_y == 0
    {
        match props.get("axis").map(String::as_str) {
            Some("z") => (90, 0),
            Some("x") => (90, 90),
            _ => (0, 0),
        }
    } else {
        (apply.rot_x, apply.rot_y)
    };
    triangles.extend(resolve_model_chain(
        source,
        &apply.model,
        rot_x,
        rot_y,
        cuboids,
        synthesized_from_particle,
    ));
    if cuboids.len() == start && triangles.len() == tri_start {
        return;
    }
    match apply.model.as_str() {
        "create:block/mechanical_mixer/block" => {
            // ponytail: fixed idle pose; animation would need live kinetic state, not chunk NBT.
            let casing_end = cuboids.len();
            for part in ["pole", "head"] {
                let model = format!("create:block/mechanical_mixer/{part}");
                let before = cuboids.len();
                triangles.extend(resolve_model_chain(
                    source,
                    &model,
                    0,
                    0,
                    cuboids,
                    synthesized_from_particle,
                ));
                if cuboids.len() == before {
                    cuboids.truncate(casing_end);
                    return;
                }
            }
            // The shaftless wheel is OBJ-only; the item's gear elements share the partials' origin.
            let mut item = Vec::new();
            triangles.extend(resolve_model_chain(
                source,
                "create:block/mechanical_mixer/item",
                0,
                0,
                &mut item,
                synthesized_from_particle,
            ));
            cuboids.extend(item.into_iter().filter(|c| {
                c.faces
                    .iter()
                    .flatten()
                    .any(|face| face.tex_id == "create:block/cogwheel")
            }));
            for part in &mut cuboids[casing_end..] {
                part.from[1] -= 7.0 / 16.0;
                part.to[1] -= 7.0 / 16.0;
                part.rot_origin[1] -= 7.0 / 16.0;
                apply_blockstate_rotation(part, apply.rot_x, apply.rot_y);
            }
        }
        "create:block/water_wheel/block" => {
            triangles.extend(resolve_model_chain(
                source,
                "create:block/water_wheel/wheel",
                apply.rot_x,
                apply.rot_y,
                cuboids,
                synthesized_from_particle,
            ));
        }
        "create:block/mechanical_crafter/block" => {
            // arrow.json sits on the west (-X) face pointing +Y; y=90 moves it to the north front.
            let pointing_x = match props.get("pointing").map(String::as_str) {
                Some("right") => 90,
                Some("down") => 180,
                Some("left") => 270,
                _ => 0,
            };
            triangles.extend(resolve_model_chain(
                source,
                "create:block/mechanical_crafter/arrow",
                pointing_x,
                90 + apply.rot_y,
                cuboids,
                synthesized_from_particle,
            ));
        }
        "create:block/gearbox/block"
        | "create:block/gearbox/block_x"
        | "create:block/gearbox/block_z" => {
            // shaft_half.json protrudes toward +Z (south); place one on each open face.
            let dirs: [(i32, i32); 4] = match apply.model.as_str() {
                "create:block/gearbox/block_x" => [(0, 0), (0, 180), (90, 0), (270, 0)],
                "create:block/gearbox/block_z" => [(0, 90), (0, 270), (90, 0), (270, 0)],
                _ => [(0, 0), (0, 90), (0, 180), (0, 270)],
            };
            for (sx, sy) in dirs {
                triangles.extend(resolve_model_chain(
                    source,
                    "create:block/shaft_half",
                    sx,
                    sy,
                    cuboids,
                    synthesized_from_particle,
                ));
            }
        }
        "create:block/deployer/horizontal" | "create:block/deployer/vertical" => {
            let pole_start = cuboids.len();
            triangles.extend(resolve_model_chain(
                source,
                "create:block/deployer/pole",
                apply.rot_x,
                apply.rot_y,
                cuboids,
                synthesized_from_particle,
            ));
            if cuboids.len() == pole_start {
                return;
            }
            triangles.extend(resolve_model_chain(
                source,
                "create:block/deployer/hand_pointing",
                apply.rot_x,
                apply.rot_y,
                cuboids,
                synthesized_from_particle,
            ));
        }
        _ => {}
    }
}

fn finalize_resolved_model(
    mut cuboids: Vec<ResolvedCuboid>,
    triangles: Vec<obj::ObjTriangle>,
    block_id: &str,
    manifest_tint: Option<TintKind>,
    synthesized_from_particle: bool,
) -> ResolvedModel {
    let mut best_y = f32::NEG_INFINITY;
    let mut top_texture = None;
    let mut primary_texture = None;
    let mut has_tinted_face = false;
    let mut uses_water_tex = false;

    for c in &cuboids {
        if let Some(up) = &c.faces[FACE_UP]
            && c.to[1] >= best_y
        {
            best_y = c.to[1];
            top_texture = Some(up.tex_id.clone());
        }
        for face in c.faces.iter().flatten() {
            if primary_texture.is_none() {
                primary_texture = Some(face.tex_id.clone());
            }
            if face.tint {
                has_tinted_face = true;
            }
            if is_water_texture(&face.tex_id) {
                uses_water_tex = true;
            }
        }
    }

    if primary_texture.is_none() && !triangles.is_empty() {
        primary_texture = Some(triangles[0].material.clone());
        if top_texture.is_none() {
            top_texture = Some(triangles[0].material.clone());
        }
    }

    let mut tint_hint = match manifest_tint {
        Some(t) if t != TintKind::None => t,
        _ => infer_block_tint(block_id, has_tinted_face),
    };
    if is_water_fluid_block(block_id, tint_hint, uses_water_tex) {
        if tint_hint == TintKind::None {
            tint_hint = TintKind::Water;
        }
        for c in &mut cuboids {
            for face in c.faces.iter_mut().flatten() {
                face.tint = true;
            }
        }
    } else if tint_hint == TintKind::None || is_submerged_plant_id(block_id) {
        for c in &mut cuboids {
            for face in c.faces.iter_mut().flatten() {
                face.tint = false;
            }
        }
    }

    ResolvedModel {
        cuboids,
        top_texture,
        primary_texture,
        tint_hint,
        triangles,
        synthesized_from_particle,
        hidden: false,
    }
}

fn select_blockstate_applies(
    bs_json: &Value,
    props: &BTreeMap<String, String>,
) -> Vec<VariantApply> {
    if let Some(variants) = bs_json.get("variants").and_then(Value::as_object) {
        if let Some(selected) = select_variant(variants, props) {
            return vec![selected];
        }
        return Vec::new();
    }

    let Some(multipart) = bs_json.get("multipart").and_then(Value::as_array) else {
        return Vec::new();
    };

    let collect_applies = |active_props: &BTreeMap<String, String>| -> Vec<VariantApply> {
        let mut applies = Vec::new();
        for part in multipart {
            let matches = part
                .get("when")
                .is_none_or(|when| eval_multipart_when(when, active_props));
            if matches && let Some(apply) = part.get("apply").and_then(parse_variant_apply) {
                applies.push(apply);
            }
        }
        applies
    };

    let mut out = collect_applies(props);
    if out.is_empty() && props.is_empty() {
        let mut inferred = BTreeMap::new();
        for part in multipart {
            if let Some(when) = part.get("when") {
                collect_default_when_props(when, &mut inferred);
            }
        }
        out = collect_applies(&inferred);
        if out.is_empty()
            && let Some(first) = multipart
                .iter()
                .find_map(|part| part.get("apply").and_then(parse_variant_apply))
        {
            out.push(first);
        }
    }
    out
}

fn select_variant(
    variants: &Map<String, Value>,
    props: &BTreeMap<String, String>,
) -> Option<VariantApply> {
    let mut best_score: Option<usize> = None;
    let mut best_val: Option<&Value> = None;

    for (selector, val) in variants {
        if selector.is_empty() {
            if best_score.is_none() {
                best_score = Some(0);
                best_val = Some(val);
            }
            continue;
        }
        let mut matched = true;
        let mut count = 0usize;
        for pair in selector.split(',') {
            let Some((k, v)) = pair.trim().split_once('=') else {
                matched = false;
                break;
            };
            if props.get(k.trim()).map(String::as_str) != Some(v.trim()) {
                matched = false;
                break;
            }
            count += 1;
        }
        if matched && best_score.is_none_or(|prev| count > prev) {
            best_score = Some(count);
            best_val = Some(val);
        }
    }

    if let Some(val) = best_val {
        return parse_variant_apply(val);
    }

    // If caller queried bare block name without properties, deterministically pick a default-ish variant.
    if props.is_empty() {
        let mut keys: Vec<&String> = variants.keys().collect();
        keys.sort();
        if let Some(first_key) = keys.first() {
            return parse_variant_apply(&variants[*first_key]);
        }
    }
    None
}

fn parse_variant_apply(val: &Value) -> Option<VariantApply> {
    let obj = match val {
        Value::Object(m) => m,
        Value::Array(arr) => arr.first()?.as_object()?,
        _ => return None,
    };
    let model = obj.get("model")?.as_str()?.to_string();
    let rot_x = obj.get("x").and_then(Value::as_i64).unwrap_or(0) as i32;
    let rot_y = obj.get("y").and_then(Value::as_i64).unwrap_or(0) as i32;
    Some(VariantApply {
        model,
        rot_x,
        rot_y,
    })
}

fn eval_multipart_when(when: &Value, props: &BTreeMap<String, String>) -> bool {
    let Some(obj) = when.as_object() else {
        return true;
    };
    if let Some(and_list) = obj.get("AND").and_then(Value::as_array) {
        return and_list.iter().all(|sub| eval_multipart_when(sub, props));
    }
    if let Some(or_list) = obj.get("OR").and_then(Value::as_array) {
        return or_list.iter().any(|sub| eval_multipart_when(sub, props));
    }
    for (k, expected_val) in obj {
        let Some(actual) = props.get(k) else {
            return false;
        };
        let expected_str = match expected_val {
            Value::String(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            _ => return false,
        };
        if !expected_str.split('|').any(|opt| opt == actual) {
            return false;
        }
    }
    true
}

fn collect_default_when_props(when: &Value, props: &mut BTreeMap<String, String>) {
    let Some(obj) = when.as_object() else {
        return;
    };
    if let Some(and_list) = obj.get("AND").and_then(Value::as_array) {
        for sub in and_list {
            collect_default_when_props(sub, props);
        }
        return;
    }
    if let Some(or_list) = obj.get("OR").and_then(Value::as_array) {
        if let Some(first) = or_list.first() {
            collect_default_when_props(first, props);
        }
        return;
    }
    for (k, expected_val) in obj {
        if props.contains_key(k) {
            continue;
        }
        let val = match expected_val {
            Value::String(s) => s.split('|').next().unwrap_or(s).to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            _ => continue,
        };
        props.insert(k.clone(), val);
    }
}

fn extract_item_model_refs(
    item_json: &Value,
    props: &BTreeMap<String, String>,
) -> Option<Vec<String>> {
    let node = item_json.get("model").unwrap_or(item_json);
    let mut out = Vec::new();
    collect_item_model_node(node, props, &mut out, 0);
    if out.is_empty() { None } else { Some(out) }
}

fn collect_item_model_node(
    node: &Value,
    props: &BTreeMap<String, String>,
    out: &mut Vec<String>,
    depth: usize,
) {
    if depth >= MAX_PARENT_DEPTH {
        return;
    }
    if let Some(s) = node.as_str() {
        out.push(s.to_string());
        return;
    }
    let Some(obj) = node.as_object() else {
        return;
    };
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("minecraft:model");
    match kind {
        "minecraft:model" | "model" => {
            if let Some(m) = obj.get("model").and_then(Value::as_str) {
                out.push(m.to_string());
            }
        }
        "minecraft:condition" | "condition" => {
            if let Some(sub) = obj.get("on_false").or_else(|| obj.get("on_true")) {
                collect_item_model_node(sub, props, out, depth + 1);
            }
        }
        "minecraft:select" | "select" => {
            if let Some(prop_name) = obj.get("block_state_property").and_then(Value::as_str)
                && let Some(actual) = props.get(prop_name)
                && let Some(cases) = obj.get("cases").and_then(Value::as_array)
            {
                for case in cases {
                    if case_matches(case.get("when"), actual)
                        && let Some(m) = case.get("model")
                    {
                        collect_item_model_node(m, props, out, depth + 1);
                        return;
                    }
                }
            }
            if let Some(fallback) = obj.get("fallback") {
                collect_item_model_node(fallback, props, out, depth + 1);
            } else if let Some(first_case) = obj
                .get("cases")
                .and_then(Value::as_array)
                .and_then(|c| c.first())
                .and_then(|c| c.get("model"))
            {
                collect_item_model_node(first_case, props, out, depth + 1);
            }
        }
        "minecraft:composite" | "composite" => {
            if let Some(models) = obj.get("models").and_then(Value::as_array) {
                for m in models {
                    collect_item_model_node(m, props, out, depth + 1);
                }
            }
        }
        "minecraft:range_dispatch" | "range_dispatch" => {
            if let Some(fallback) = obj.get("fallback") {
                collect_item_model_node(fallback, props, out, depth + 1);
            } else if let Some(entry_model) = obj
                .get("entries")
                .and_then(Value::as_array)
                .and_then(|entries| {
                    entries.iter().min_by(|a, b| {
                        let ta = a
                            .get("threshold")
                            .and_then(Value::as_f64)
                            .unwrap_or(f64::INFINITY);
                        let tb = b
                            .get("threshold")
                            .and_then(Value::as_f64)
                            .unwrap_or(f64::INFINITY);
                        ta.total_cmp(&tb)
                    })
                })
                .and_then(|e| e.get("model"))
            {
                collect_item_model_node(entry_model, props, out, depth + 1);
            }
        }
        _ => {
            if let Some(m) = obj.get("model") {
                collect_item_model_node(m, props, out, depth + 1);
            }
        }
    }
}

fn case_matches(when: Option<&Value>, actual: &str) -> bool {
    match when {
        Some(Value::String(s)) => s == actual,
        Some(Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some(actual)),
        _ => false,
    }
}

#[derive(Debug, Clone)]
struct TextureEntry {
    value: String,
    force_translucent: bool,
}

fn parse_texture_entry(val: &Value) -> Option<TextureEntry> {
    if let Some(s) = val.as_str() {
        return Some(TextureEntry {
            value: s.to_string(),
            force_translucent: false,
        });
    }
    let obj = val.as_object()?;
    let sprite = obj.get("sprite").and_then(Value::as_str)?;
    let force_translucent = obj
        .get("force_translucent")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Some(TextureEntry {
        value: sprite.to_string(),
        force_translucent,
    })
}

fn resolve_model_chain(
    source: &LayeredAssetSource,
    model_id: &str,
    rot_x: i32,
    rot_y: i32,
    out: &mut Vec<ResolvedCuboid>,
    synthesized_from_particle: &mut bool,
) -> Vec<obj::ObjTriangle> {
    if model_id.ends_with("/particle") {
        let sibling = format!("{}block", model_id.trim_end_matches("particle"));
        if source.contains(&resolve_asset_path("models", &sibling, "json")) {
            return resolve_model_chain(
                source,
                &sibling,
                rot_x,
                rot_y,
                out,
                synthesized_from_particle,
            );
        }
    }
    let mut chain: Vec<(String, Option<Value>)> = Vec::new();
    let mut seen = HashSet::new();
    let mut current = Some(normalize_namespaced_id(model_id));
    while let Some(id) = current {
        if chain.len() >= MAX_PARENT_DEPTH || !seen.insert(id.clone()) {
            break;
        }
        let path = resolve_asset_path("models", &id, "json");
        let json = source.read_json(&path);
        let next = json
            .as_ref()
            .and_then(|v| v.get("parent"))
            .and_then(Value::as_str)
            .map(normalize_namespaced_id);
        chain.push((id, json));
        current = next;
    }
    let mut textures = HashMap::new();
    for (id, maybe_json) in chain.iter().rev() {
        if let Some(json) = maybe_json {
            if let Some(tex_obj) = json.get("textures").and_then(Value::as_object) {
                for (k, v) in tex_obj {
                    if let Some(entry) = parse_texture_entry(v) {
                        textures.insert(k.clone(), entry);
                    }
                }
            }
        } else if let Some(defaults) = builtin_template_default_textures(id) {
            for (k, v) in defaults {
                textures
                    .entry((*k).to_string())
                    .or_insert_with(|| TextureEntry {
                        value: (*v).to_string(),
                        force_translucent: false,
                    });
            }
        }
    }

    if let Some((_, Some(json))) = chain.first()
        && json.get("children").and_then(Value::as_object).is_some()
    {
        let children = json.get("children").and_then(Value::as_object).unwrap();
        let selected =
            if json.get("loader").and_then(Value::as_str) == Some("neoforge:separate_transforms") {
                children
                    .get("base")
                    .and_then(Value::as_object)
                    .unwrap_or(children)
            } else {
                children
            };
        let mut names: Vec<_> = selected.keys().collect();
        if let Some(order) = json.get("item_render_order").and_then(Value::as_array) {
            let order: Vec<_> = order.iter().filter_map(Value::as_str).collect();
            names.sort_by_key(|name| {
                order
                    .iter()
                    .position(|item| *item == name.as_str())
                    .unwrap_or(usize::MAX)
            });
        } else {
            names.sort();
        }
        let mut all = Vec::new();
        for name in names {
            if let Some(child) = selected.get(name) {
                all.extend(resolve_inline_model(
                    source,
                    child,
                    &textures,
                    rot_x,
                    rot_y,
                    out,
                    synthesized_from_particle,
                ));
            }
        }
        return all;
    }

    if let Some((_, Some(json))) = chain.iter().find(|(_, maybe_json)| {
        maybe_json.as_ref().is_some_and(|json| {
            json.get("elements").is_none()
                && matches!(
                    json.get("loader")
                        .or_else(|| json.get("porting_lib:loader"))
                        .and_then(Value::as_str),
                    Some("neoforge:obj" | "forge:obj" | "porting_lib:obj")
                )
        })
    }) {
        return resolve_obj_model(source, json, &textures, rot_x, rot_y);
    }

    let mut cuboids = Vec::new();
    let mut saw_explicit_elements = false;
    for (id, maybe_json) in &chain {
        if let Some(json) = maybe_json {
            if let Some(elements) = json.get("elements").and_then(Value::as_array) {
                saw_explicit_elements = true;
                for el in elements {
                    if let Some(c) = parse_element(el, &textures) {
                        cuboids.push(c);
                    }
                }
                break;
            }
        } else if let Some(template_cuboids) = builtin_parent_cuboids(id, &textures) {
            cuboids = template_cuboids;
            break;
        }
    }
    if !saw_explicit_elements && cuboids.is_empty() && !textures.is_empty() {
        let is_generated = chain
            .iter()
            .any(|(id, _)| id.ends_with("/generated") || id == "minecraft:builtin/generated");
        if is_generated {
            if let Some((tex, ft)) = resolve_texture_ref("#layer0", &textures) {
                cuboids.push(make_flat_item_cuboid(&tex, ft));
            }
        } else {
            let has_structural = has_structural_texture(&textures);
            if !has_structural {
                *synthesized_from_particle = true;
            }
            cuboids = if !has_structural && textures.contains_key("particle") {
                synthesize_particle_cube(&textures).into_iter().collect()
            } else {
                synthesize_cube_from_textures(&textures, false, has_structural)
            };
        }
    }
    for mut c in cuboids {
        if rot_x != 0 || rot_y != 0 {
            apply_blockstate_rotation(&mut c, rot_x, rot_y);
        }
        out.push(c);
    }
    Vec::new()
}

fn resolve_inline_model(
    source: &LayeredAssetSource,
    json: &Value,
    inherited: &HashMap<String, TextureEntry>,
    rot_x: i32,
    rot_y: i32,
    out: &mut Vec<ResolvedCuboid>,
    synthesized_from_particle: &mut bool,
) -> Vec<obj::ObjTriangle> {
    let mut textures = inherited.clone();
    if let Some(map) = json.get("textures").and_then(Value::as_object) {
        for (k, v) in map {
            if let Some(entry) = parse_texture_entry(v) {
                textures.insert(k.clone(), entry);
            }
        }
    }
    if let Some(parent) = json.get("parent").and_then(Value::as_str) {
        let mut chain = Vec::new();
        let mut id = Some(normalize_namespaced_id(parent));
        let mut seen = HashSet::new();
        while let Some(current) = id {
            if chain.len() >= MAX_PARENT_DEPTH || !seen.insert(current.clone()) {
                break;
            }
            let parent_json = source.read_json(&resolve_asset_path("models", &current, "json"));
            id = parent_json
                .as_ref()
                .and_then(|v| v.get("parent"))
                .and_then(Value::as_str)
                .map(normalize_namespaced_id);
            chain.push((current, parent_json));
        }
        for (_, parent_json) in chain.iter().rev() {
            if let Some(map) = parent_json
                .as_ref()
                .and_then(|v| v.get("textures"))
                .and_then(Value::as_object)
            {
                for (k, v) in map {
                    if let Some(entry) = parse_texture_entry(v) {
                        textures.entry(k.clone()).or_insert(entry);
                    }
                }
            }
        }
        let mut all = chain;
        all.insert(0, ("inline".into(), Some(json.clone())));
        return resolve_chain_geometry(
            source,
            &all,
            &textures,
            rot_x,
            rot_y,
            out,
            synthesized_from_particle,
        );
    }
    resolve_chain_geometry(
        source,
        &[("inline".into(), Some(json.clone()))],
        &textures,
        rot_x,
        rot_y,
        out,
        synthesized_from_particle,
    )
}

fn resolve_chain_geometry(
    source: &LayeredAssetSource,
    chain: &[(String, Option<Value>)],
    textures: &HashMap<String, TextureEntry>,
    rot_x: i32,
    rot_y: i32,
    out: &mut Vec<ResolvedCuboid>,
    synthesized_from_particle: &mut bool,
) -> Vec<obj::ObjTriangle> {
    for (id, maybe_json) in chain {
        if let Some(json) = maybe_json {
            if let Some(elements) = json.get("elements").and_then(Value::as_array) {
                for el in elements {
                    if let Some(c) = parse_element(el, textures) {
                        out.push(c);
                    }
                }
                return Vec::new();
            }
            if json.get("elements").is_none()
                && matches!(
                    json.get("loader")
                        .or_else(|| json.get("porting_lib:loader"))
                        .and_then(Value::as_str),
                    Some("neoforge:obj" | "forge:obj" | "porting_lib:obj")
                )
            {
                return resolve_obj_model(source, json, textures, rot_x, rot_y);
            }
        } else if let Some(mut cuboids) = builtin_parent_cuboids(id, textures) {
            for c in &mut cuboids {
                if rot_x != 0 || rot_y != 0 {
                    apply_blockstate_rotation(c, rot_x, rot_y);
                }
            }
            out.extend(cuboids);
            return Vec::new();
        }
    }
    let has_structural = has_structural_texture(textures);
    if !has_structural {
        *synthesized_from_particle = true;
    }
    if !has_structural && textures.contains_key("particle") {
        if let Some(c) = synthesize_particle_cube(textures) {
            out.push(c);
        }
    } else if let Some(c) = synthesize_cube_from_textures(textures, false, has_structural).pop() {
        out.push(c);
    }
    Vec::new()
}

fn resolve_obj_model(
    source: &LayeredAssetSource,
    json: &Value,
    textures: &HashMap<String, TextureEntry>,
    rot_x: i32,
    rot_y: i32,
) -> Vec<obj::ObjTriangle> {
    let Some(model) = json.get("model").and_then(Value::as_str) else {
        return Vec::new();
    };
    let obj_id = model.trim_end_matches(".obj");
    let obj_id = obj_id
        .split_once(":models/")
        .map_or_else(|| obj_id.to_string(), |(ns, path)| format!("{ns}:{path}"));
    let path = resolve_asset_path("models", &obj_id, "obj");
    let Some(bytes) = source.read_bytes(&path) else {
        return Vec::new();
    };
    let flip_v = json
        .get("flip_v")
        .or_else(|| json.get("flip-v"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let parsed = obj::parse_obj(
        std::str::from_utf8(bytes.as_ref()).unwrap_or_default(),
        flip_v,
    );
    let mtl_path = parsed_obj_mtl_path(
        std::str::from_utf8(bytes.as_ref()).unwrap_or_default(),
        &path,
    );
    let materials = mtl_path
        .and_then(|p| source.read_bytes(&p))
        .map(|b| obj::parse_mtl_materials(std::str::from_utf8(b.as_ref()).unwrap_or_default()))
        .unwrap_or_default();
    parsed
        .into_iter()
        .filter_map(|mut tri| {
            let raw = materials
                .get(&tri.material)
                .cloned()
                .or_else(|| textures.get("0").map(|_| "#0".into()))
                .or_else(|| textures.get("particle").map(|_| "#particle".into()))?;
            let (material, _) = resolve_texture_ref(&raw, textures)?;
            tri.material = material;
            for p in &mut tri.pos {
                rotate_triangle(p, rot_x, rot_y);
            }
            Some(tri)
        })
        .collect()
}

fn parsed_obj_mtl_path(text: &str, obj_path: &str) -> Option<String> {
    let mtl = text.lines().find_map(|line| {
        line.split_whitespace()
            .collect::<Vec<_>>()
            .get(1)
            .filter(|_| line.starts_with("mtllib "))
            .map(|v| v.to_string())
    })?;
    let base = obj_path
        .rsplit_once('/')
        .map(|(p, _)| p)
        .unwrap_or(obj_path);
    Some(format!("{base}/{mtl}"))
}

fn rotate_triangle(p: &mut [f32; 3], rot_x: i32, rot_y: i32) {
    for _ in 0..(rot_x.rem_euclid(360) / 90) {
        *p = [p[0], 0.5 + (p[2] - 0.5), 0.5 - (p[1] - 0.5)];
    }
    for _ in 0..(rot_y.rem_euclid(360) / 90) {
        *p = [0.5 - (p[2] - 0.5), p[1], 0.5 + (p[0] - 0.5)];
    }
}

fn parse_element(el: &Value, textures: &HashMap<String, TextureEntry>) -> Option<ResolvedCuboid> {
    let from = parse_vec3(el.get("from")?)?;
    let to = parse_vec3(el.get("to")?)?;
    let faces_obj = el.get("faces")?.as_object()?;

    let mut faces: [Option<ResolvedFace>; 6] = [None, None, None, None, None, None];
    let mut any_face = false;

    for (idx, name) in ["down", "up", "north", "south", "west", "east"]
        .iter()
        .enumerate()
    {
        let Some(face_val) = faces_obj.get(*name) else {
            continue;
        };
        let Some(tex_raw) = face_val.get("texture").and_then(Value::as_str) else {
            continue;
        };
        let Some((tex_id, force_translucent)) = resolve_texture_ref(tex_raw, textures) else {
            continue;
        };
        let [u0, v0, u1, v1] = face_val
            .get("uv")
            .and_then(parse_vec4)
            .unwrap_or_else(|| default_face_uv(idx, from, to));
        let tint = face_val
            .get("tintindex")
            .and_then(Value::as_i64)
            .is_some_and(|i| i >= 0);
        let cull_face = face_val
            .get("cullface")
            .and_then(Value::as_str)
            .and_then(face_name_to_index)
            .unwrap_or(CULL_NONE);

        // HM3D already supports signed extents. Only a swap of the axes needs a second tile.
        let (uv, quarter_turn) = match face_val.get("rotation").and_then(Value::as_i64) {
            Some(90) => ([16.0 - v1, u0, 16.0 - v0, u1], true),
            Some(180) => ([u1, v1, u0, v0], false),
            Some(270) => ([16.0 - v0, u1, 16.0 - v1, u0], true),
            _ => ([u0, v0, u1, v1], false),
        };
        faces[idx] = Some(ResolvedFace {
            tex_id,
            uv,
            quarter_turn,
            tint,
            cull_face,
            force_translucent,
        });
        any_face = true;
    }

    if !any_face {
        return None;
    }

    let (rot_axis, rot_angle, rot_origin) = parse_element_rotation(el.get("rotation"));

    let mut from = [from[0] / 16.0, from[1] / 16.0, from[2] / 16.0];
    let mut to = [to[0] / 16.0, to[1] / 16.0, to[2] / 16.0];
    for axis in 0..3 {
        if from[axis] > to[axis] {
            std::mem::swap(&mut from[axis], &mut to[axis]);
        }
    }

    Some(ResolvedCuboid {
        from,
        to,
        faces,
        rot_axis,
        rot_angle,
        rot_origin,
    })
}

fn parse_element_rotation(rot: Option<&Value>) -> (u8, f32, [f32; 3]) {
    let Some(obj) = rot.and_then(Value::as_object) else {
        return (0, 0.0, [0.5, 0.5, 0.5]);
    };
    let origin = obj
        .get("origin")
        .and_then(parse_vec3)
        .map_or([0.5, 0.5, 0.5], |o| [o[0] / 16.0, o[1] / 16.0, o[2] / 16.0]);

    if let Some(axis_str) = obj.get("axis").and_then(Value::as_str) {
        let axis = match axis_str {
            "x" => 1,
            "y" => 2,
            "z" => 3,
            _ => 0,
        };
        let angle = obj.get("angle").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        return (axis, angle, origin);
    }

    // MC 26.2 / 1.21.11 Euler rotation fallback (`x`, `y`, `z` fields)
    for (idx, key) in [(1u8, "x"), (2u8, "y"), (3u8, "z")] {
        if let Some(angle) = obj.get(key).and_then(Value::as_f64)
            && angle.abs() > 1e-4
        {
            return (idx, angle as f32, origin);
        }
    }
    (0, 0.0, origin)
}

fn resolve_texture_ref(
    raw: &str,
    textures: &HashMap<String, TextureEntry>,
) -> Option<(String, bool)> {
    let mut cur = raw.trim();
    let mut force_translucent = false;
    for _ in 0..MAX_PARENT_DEPTH {
        if let Some(var) = cur.strip_prefix('#') {
            let Some(entry) = textures.get(var) else {
                // polydecorations:wind_chime/base can leave #planks undefined
                if var == "planks" {
                    return Some((
                        "minecraft:block/spruce_planks".to_string(),
                        force_translucent,
                    ));
                }
                return None;
            };
            force_translucent |= entry.force_translucent;
            cur = entry.value.trim();
        } else {
            if let Some(entry) = textures.get(cur) {
                force_translucent |= entry.force_translucent;
                cur = entry.value.trim();
                continue;
            }
            if matches!(cur, "0" | "all") {
                return None;
            }
            return Some((normalize_namespaced_id(cur), force_translucent));
        }
    }
    None
}

fn default_face_uv(face_idx: usize, from: [f32; 3], to: [f32; 3]) -> [f32; 4] {
    match face_idx {
        FACE_DOWN => [from[0], 16.0 - to[2], to[0], 16.0 - from[2]],
        FACE_UP => [from[0], from[2], to[0], to[2]],
        FACE_NORTH => [16.0 - to[0], 16.0 - to[1], 16.0 - from[0], 16.0 - from[1]],
        FACE_SOUTH => [from[0], 16.0 - to[1], to[0], 16.0 - from[1]],
        FACE_WEST => [from[2], 16.0 - to[1], to[2], 16.0 - from[1]],
        _ => [16.0 - to[2], 16.0 - to[1], 16.0 - from[2], 16.0 - from[1]],
    }
}

fn face_name_to_index(name: &str) -> Option<u8> {
    match name {
        "down" => Some(FACE_DOWN as u8),
        "up" => Some(FACE_UP as u8),
        "north" => Some(FACE_NORTH as u8),
        "south" => Some(FACE_SOUTH as u8),
        "west" => Some(FACE_WEST as u8),
        "east" => Some(FACE_EAST as u8),
        _ => None,
    }
}

/// Applies Minecraft blockstate `x` then `y` 90-degree rotations around `[0.5, 0.5, 0.5]`.
pub fn apply_blockstate_rotation(cuboid: &mut ResolvedCuboid, rot_x: i32, rot_y: i32) {
    let steps_x = rot_x.rem_euclid(360) / 90;
    let steps_y = rot_y.rem_euclid(360) / 90;

    for _ in 0..steps_x {
        rotate_cuboid_x90(cuboid);
    }
    for _ in 0..steps_y {
        rotate_cuboid_y90(cuboid);
    }
    for axis in 0..3 {
        if cuboid.from[axis] > cuboid.to[axis] {
            std::mem::swap(&mut cuboid.from[axis], &mut cuboid.to[axis]);
        }
    }
}

fn rotate_cuboid_x90(c: &mut ResolvedCuboid) {
    // Matches vanilla observer.json/piston.json & create shaft/water_wheel/deployer:
    // x=90 maps +Y (up) -> -Z (north) -> -Y (down) -> +Z (south).
    let rot_pt = |p: [f32; 3]| -> [f32; 3] { [p[0], 0.5 + (p[2] - 0.5), 0.5 - (p[1] - 0.5)] };
    c.from = rot_pt(c.from);
    c.to = rot_pt(c.to);
    // Undo only the axis reversal introduced by this turn, not the model's own.
    std::mem::swap(&mut c.from[2], &mut c.to[2]);
    c.rot_origin = rot_pt(c.rot_origin);
    if c.rot_axis == 2 {
        c.rot_axis = 3;
        c.rot_angle = -c.rot_angle;
    } else if c.rot_axis == 3 {
        c.rot_axis = 2;
    }

    let old = std::mem::take(&mut c.faces);
    let [down, up, north, south, west, east] = old;
    c.faces[FACE_NORTH] = up;
    c.faces[FACE_DOWN] = north;
    c.faces[FACE_SOUTH] = down;
    c.faces[FACE_UP] = south;
    c.faces[FACE_WEST] = west;
    c.faces[FACE_EAST] = east;

    for face in c.faces.iter_mut().flatten() {
        face.cull_face = match face.cull_face as usize {
            FACE_UP => FACE_NORTH as u8,
            FACE_NORTH => FACE_DOWN as u8,
            FACE_DOWN => FACE_SOUTH as u8,
            FACE_SOUTH => FACE_UP as u8,
            _ => face.cull_face,
        };
    }
}

fn rotate_cuboid_y90(c: &mut ResolvedCuboid) {
    // y=90 clockwise looking down: -Z (north) -> +X (east) -> +Z (south) -> -X (west)
    let rot_pt = |p: [f32; 3]| -> [f32; 3] { [0.5 - (p[2] - 0.5), p[1], 0.5 + (p[0] - 0.5)] };
    c.from = rot_pt(c.from);
    c.to = rot_pt(c.to);
    std::mem::swap(&mut c.from[0], &mut c.to[0]);
    c.rot_origin = rot_pt(c.rot_origin);
    if c.rot_axis == 1 {
        c.rot_axis = 3;
    } else if c.rot_axis == 3 {
        c.rot_axis = 1;
        c.rot_angle = -c.rot_angle;
    }

    let old = std::mem::take(&mut c.faces);
    let [down, up, north, south, west, east] = old;
    c.faces[FACE_EAST] = north;
    c.faces[FACE_SOUTH] = east;
    c.faces[FACE_WEST] = south;
    c.faces[FACE_NORTH] = west;
    c.faces[FACE_DOWN] = down;
    c.faces[FACE_UP] = up;

    for face in c.faces.iter_mut().flatten() {
        face.cull_face = match face.cull_face as usize {
            FACE_NORTH => FACE_EAST as u8,
            FACE_EAST => FACE_SOUTH as u8,
            FACE_SOUTH => FACE_WEST as u8,
            FACE_WEST => FACE_NORTH as u8,
            _ => face.cull_face,
        };
    }
}

fn parse_vec3(v: &Value) -> Option<[f32; 3]> {
    let arr = v.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}

fn parse_vec4(v: &Value) -> Option<[f32; 4]> {
    let arr = v.as_array()?;
    if arr.len() < 4 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
        arr[3].as_f64()? as f32,
    ])
}

fn split_ns(id: &str) -> (&str, &str) {
    id.split_once(':').unwrap_or(("minecraft", id))
}

#[must_use]
pub fn is_invisible_technical_block(block_id: &str, props: &BTreeMap<String, String>) -> bool {
    let id = normalize_namespaced_id(block_id);
    matches!(
        id.as_str(),
        "create:crushing_wheel_controller" | "create:fake_track" | "railways:casing_collision"
    ) || (id == "create:track" || id.starts_with("railways:track_"))
        && props.get("shape").map(String::as_str) == Some("none")
}

#[must_use]
pub fn is_air_id(block_id: &str) -> bool {
    let (base, _) = parse_canonical_key(block_id);
    matches!(
        normalize_namespaced_id(base).as_str(),
        "minecraft:air"
            | "minecraft:cave_air"
            | "minecraft:void_air"
            | "minecraft:barrier"
            | "minecraft:light"
            | "minecraft:structure_void"
            | "minecraft:moving_piston"
            | "create:water_wheel_structure"
    )
}

pub fn is_fluid_block(block_id: &str) -> bool {
    let (base, _) = parse_canonical_key(block_id);
    matches!(
        normalize_namespaced_id(base).as_str(),
        "minecraft:water"
            | "minecraft:flowing_water"
            | "minecraft:lava"
            | "minecraft:flowing_lava"
            | "minecraft:bubble_column"
    )
}

fn fluid_height(props: &BTreeMap<String, String>) -> f32 {
    match props.get("level").and_then(|v| v.parse::<u8>().ok()) {
        Some(8..=15) => 1.0,
        Some(lvl @ 1..=7) => ((8.0 - f32::from(lvl)) / 9.0).clamp(1.0 / 9.0, 0.875),
        _ => 0.875,
    }
}

pub(crate) fn is_water_texture(tex_id: &str) -> bool {
    let norm = normalize_namespaced_id(tex_id);
    let path = norm.split_once(':').map_or(norm.as_str(), |(_, p)| p);
    let key = path.rsplit('/').next().unwrap_or(path);
    matches!(
        key,
        "water" | "water_still" | "water_flow" | "water_overlay"
    )
}

pub(crate) fn is_submerged_plant_id(block_id: &str) -> bool {
    matches!(
        normalize_namespaced_id(block_id).as_str(),
        "minecraft:kelp"
            | "minecraft:kelp_plant"
            | "minecraft:seagrass"
            | "minecraft:tall_seagrass"
    )
}

pub(crate) fn is_water_fluid_block(block_id: &str, tint: TintKind, uses_water_tex: bool) -> bool {
    let norm = normalize_namespaced_id(block_id);
    matches!(
        norm.as_str(),
        "minecraft:water" | "minecraft:flowing_water" | "minecraft:bubble_column"
    ) || uses_water_tex
        || (tint == TintKind::Water && !is_submerged_plant_id(&norm))
}

#[must_use]
pub fn infer_block_tint(block_id: &str, has_tinted_face: bool) -> TintKind {
    let norm = normalize_namespaced_id(block_id);
    let Some(path) = norm.strip_prefix("minecraft:") else {
        return if has_tinted_face {
            TintKind::Grass
        } else {
            TintKind::None
        };
    };
    match path {
        "grass_block" | "short_grass" | "tall_grass" | "fern" | "large_fern" | "sugar_cane"
        | "potted_fern" | "pink_petals" | "wildflowers" | "bush" => TintKind::Grass,
        "oak_leaves" | "jungle_leaves" | "acacia_leaves" | "dark_oak_leaves"
        | "mangrove_leaves" | "vine" | "lily_pad" => TintKind::Foliage,
        "cherry_leaves" | "azalea_leaves" | "flowering_azalea_leaves" | "pale_oak_leaves" => {
            TintKind::None
        }
        "spruce_leaves" => TintKind::Constant(0x619961),
        "birch_leaves" => TintKind::Constant(0x80A755),
        "leaf_litter" => TintKind::DryFoliage,
        "water" | "flowing_water" | "bubble_column" | "kelp" | "kelp_plant" | "seagrass"
        | "tall_seagrass" => TintKind::Water,
        _ if has_tinted_face => {
            if path.contains("leaves") || path.contains("vine") {
                TintKind::Foliage
            } else {
                TintKind::Grass
            }
        }
        _ => TintKind::None,
    }
}

fn builtin_template_default_textures(id: &str) -> Option<&'static [(&'static str, &'static str)]> {
    match id {
        "minecraft:block/cube_all" | "minecraft:block/leaves" => Some(&[("particle", "#all")]),
        "minecraft:block/cube_column" | "minecraft:block/cube_column_horizontal" => {
            Some(&[("particle", "#side")])
        }
        "minecraft:block/cube_bottom_top" | "minecraft:block/orientable" => {
            Some(&[("particle", "#side")])
        }
        "minecraft:block/orientable_with_bottom" => Some(&[("particle", "#front")]),
        _ => None,
    }
}

fn builtin_parent_cuboids(
    parent_id: &str,
    textures: &HashMap<String, TextureEntry>,
) -> Option<Vec<ResolvedCuboid>> {
    let pick = |keys: &[&str]| -> Option<(String, bool)> {
        for k in keys {
            if let Some(tex) = resolve_texture_ref(&format!("#{k}"), textures) {
                return Some(tex);
            }
        }
        resolve_texture_ref("#all", textures).or_else(|| resolve_texture_ref("#particle", textures))
    };

    match parent_id {
        "minecraft:block/cube_all"
        | "minecraft:block/leaves"
        | "minecraft:block/template_single_face"
        | "minecraft:block/template_glazed_terracotta" => {
            let (tex, ft) = pick(&["all", "texture", "pattern", "particle"])?;
            let tinted = parent_id == "minecraft:block/leaves";
            Some(vec![make_box_ft(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&tex, &tex, &tex, &tex, &tex, &tex],
                [ft; 6],
                tinted,
                true,
            )])
        }
        "minecraft:block/cube_column" | "minecraft:block/cube_column_horizontal" => {
            let (end, eft) = pick(&["end", "top", "side"])?;
            let (side, sft) = pick(&["side", "end"])?;
            let mut c = make_box_ft(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&end, &end, &side, &side, &side, &side],
                [eft, eft, sft, sft, sft, sft],
                false,
                true,
            );
            if parent_id == "minecraft:block/cube_column_horizontal" {
                apply_blockstate_rotation(&mut c, 90, 0);
            }
            Some(vec![c])
        }
        "minecraft:block/cube_bottom_top" => {
            let (bottom, bft) = pick(&["bottom", "side"])?;
            let (top, tft) = pick(&["top", "side"])?;
            let (side, sft) = pick(&["side", "top"])?;
            Some(vec![make_box_ft(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&bottom, &top, &side, &side, &side, &side],
                [bft, tft, sft, sft, sft, sft],
                false,
                true,
            )])
        }
        "minecraft:block/orientable" => {
            let (top, tft) = pick(&["top", "side"])?;
            let (front, fft) = pick(&["front", "side"])?;
            let (side, sft) = pick(&["side", "front"])?;
            Some(vec![make_box_ft(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&top, &top, &front, &side, &side, &side],
                [tft, tft, fft, sft, sft, sft],
                false,
                true,
            )])
        }
        "minecraft:block/orientable_with_bottom" => {
            let (bottom, bft) = pick(&["bottom", "side"])?;
            let (top, tft) = pick(&["top", "side"])?;
            let (front, fft) = pick(&["front", "side"])?;
            let (side, sft) = pick(&["side", "front"])?;
            Some(vec![make_box_ft(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&bottom, &top, &front, &side, &side, &side],
                [bft, tft, fft, sft, sft, sft],
                false,
                true,
            )])
        }
        "minecraft:block/cube" | "minecraft:block/cube_directional" => {
            let (down, dft) = pick(&["down", "bottom", "all"])?;
            let (up, uft) = pick(&["up", "top", "all"])?;
            let (north, nft) = pick(&["north", "front", "side", "all"])?;
            let (south, sft) = pick(&["south", "side", "all"])?;
            let (west, wft) = pick(&["west", "side", "all"])?;
            let (east, eft) = pick(&["east", "side", "all"])?;
            Some(vec![make_box_ft(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&down, &up, &north, &south, &west, &east],
                [dft, uft, nft, sft, wft, eft],
                false,
                true,
            )])
        }
        "minecraft:block/cross" | "minecraft:block/tinted_cross" => {
            let (tex, ft) = pick(&["cross", "plant", "all"])?;
            let tinted = parent_id == "minecraft:block/tinted_cross";
            Some(make_cross_cuboids(&tex, tinted, ft))
        }
        "minecraft:block/slab" | "minecraft:block/slab_top" => {
            let (bottom, bft) = pick(&["bottom", "side"])?;
            let (top, tft) = pick(&["top", "side"])?;
            let (side, sft) = pick(&["side", "top"])?;
            let (y0, y1) = if parent_id.ends_with("_top") {
                (0.5, 1.0)
            } else {
                (0.0, 0.5)
            };
            Some(vec![make_box_ft(
                [0.0, y0, 0.0],
                [1.0, y1, 1.0],
                [&bottom, &top, &side, &side, &side, &side],
                [bft, tft, sft, sft, sft, sft],
                false,
                false,
            )])
        }
        "minecraft:block/stairs"
        | "minecraft:block/inner_stairs"
        | "minecraft:block/outer_stairs" => {
            let (bottom, bft) = pick(&["bottom", "side"])?;
            let (top, tft) = pick(&["top", "side"])?;
            let (side, sft) = pick(&["side", "top"])?;
            let fts = [bft, tft, sft, sft, sft, sft];
            let mut out = vec![make_box_ft(
                [0.0, 0.0, 0.0],
                [1.0, 0.5, 1.0],
                [&bottom, &top, &side, &side, &side, &side],
                fts,
                false,
                false,
            )];
            let upper_to = if parent_id.ends_with("outer_stairs") {
                [1.0, 1.0, 0.5]
            } else {
                [1.0, 1.0, 1.0]
            };
            out.push(make_box_ft(
                [0.5, 0.5, 0.0],
                upper_to,
                [&bottom, &top, &side, &side, &side, &side],
                fts,
                false,
                false,
            ));
            if parent_id.ends_with("inner_stairs") {
                out.push(make_box_ft(
                    [0.0, 0.5, 0.5],
                    [0.5, 1.0, 1.0],
                    [&bottom, &top, &side, &side, &side, &side],
                    fts,
                    false,
                    false,
                ));
            }
            Some(out)
        }
        "minecraft:block/fence_post" | "minecraft:block/wall_post" => {
            let (tex, ft) = pick(&["texture", "wall", "all"])?;
            let r = if parent_id.ends_with("wall_post") {
                0.25
            } else {
                0.125
            };
            Some(vec![make_box_ft(
                [0.5 - r, 0.0, 0.5 - r],
                [0.5 + r, 1.0, 0.5 + r],
                [&tex, &tex, &tex, &tex, &tex, &tex],
                [ft; 6],
                false,
                false,
            )])
        }
        _ => None,
    }
}

/// Particle-only stubs (banners, shulkers, heads, copper chests/statues, decorated pot, conduit)
/// get a particle-textured cube that stays non-occluding and out of the greedy full-cube path.
fn synthesize_particle_cube(textures: &HashMap<String, TextureEntry>) -> Option<ResolvedCuboid> {
    let mut c = synthesize_cube_from_textures(textures, false, true).pop()?;
    // Identity axis (0 deg) fails atlas's `rot_axis == 0` full-cube classification.
    c.rot_axis = 2;
    for face in c.faces.iter_mut().flatten() {
        face.force_translucent = true;
    }
    Some(c)
}

fn has_structural_texture(textures: &HashMap<String, TextureEntry>) -> bool {
    [
        "all", "top", "bottom", "side", "end", "front", "north", "0", "1", "texture",
    ]
    .iter()
    .any(|key| textures.contains_key(*key))
}

fn synthesize_cube_from_textures(
    textures: &HashMap<String, TextureEntry>,
    tinted: bool,
    allow_particle: bool,
) -> Vec<ResolvedCuboid> {
    let resolve_entry = |e: &TextureEntry| {
        resolve_texture_ref(&e.value, textures).map(|(id, ft)| (id, ft || e.force_translucent))
    };
    let fallback = textures
        .get("all")
        .or_else(|| textures.get("top"))
        .or_else(|| textures.get("side"))
        .or_else(|| textures.get("0"))
        .or_else(|| allow_particle.then(|| textures.get("particle")).flatten())
        .or_else(|| allow_particle.then(|| textures.values().next()).flatten())
        .and_then(resolve_entry);
    let Some(fb) = fallback else {
        return Vec::new();
    };
    let get = |keys: &[&str]| -> (String, bool) {
        for k in keys {
            if let Some(e) = textures.get(*k)
                && let Some(r) = resolve_entry(e)
            {
                return r;
            }
        }
        fb.clone()
    };
    let (down, dft) = get(&["down", "bottom", "end", "all"]);
    let (up, uft) = get(&["up", "top", "end", "all"]);
    let (north, nft) = get(&["north", "front", "side", "all"]);
    let (south, sft) = get(&["south", "side", "all"]);
    let (west, wft) = get(&["west", "side", "all"]);
    let (east, eft) = get(&["east", "side", "all"]);
    vec![make_box_ft(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [&down, &up, &north, &south, &west, &east],
        [dft, uft, nft, sft, wft, eft],
        tinted,
        true,
    )]
}

fn make_box(
    from: [f32; 3],
    to: [f32; 3],
    tex_ids: [&str; 6],
    tint: bool,
    cull: bool,
) -> ResolvedCuboid {
    make_box_ft(from, to, tex_ids, [false; 6], tint, cull)
}

fn make_box_ft(
    from: [f32; 3],
    to: [f32; 3],
    tex_ids: [&str; 6],
    force_translucent: [bool; 6],
    tint: bool,
    cull: bool,
) -> ResolvedCuboid {
    let raw_from = [from[0] * 16.0, from[1] * 16.0, from[2] * 16.0];
    let raw_to = [to[0] * 16.0, to[1] * 16.0, to[2] * 16.0];
    let faces = std::array::from_fn(|i| {
        Some(ResolvedFace {
            tex_id: tex_ids[i].to_string(),
            uv: default_face_uv(i, raw_from, raw_to),
            quarter_turn: false,
            tint,
            cull_face: if cull { i as u8 } else { CULL_NONE },
            force_translucent: force_translucent[i],
        })
    });
    ResolvedCuboid {
        from,
        to,
        faces,
        rot_axis: 0,
        rot_angle: 0.0,
        rot_origin: [0.5, 0.5, 0.5],
    }
}

fn make_cross_cuboids(tex_id: &str, tint: bool, force_translucent: bool) -> Vec<ResolvedCuboid> {
    let f = |tex: &str| ResolvedFace {
        tex_id: tex.to_string(),
        uv: [0.0, 0.0, 16.0, 16.0],
        quarter_turn: false,
        tint,
        cull_face: CULL_NONE,
        force_translucent,
    };
    vec![
        ResolvedCuboid {
            from: [0.05, 0.0, 0.5],
            to: [0.95, 1.0, 0.5],
            faces: [None, None, Some(f(tex_id)), Some(f(tex_id)), None, None],
            rot_axis: 2,
            rot_angle: 45.0,
            rot_origin: [0.5, 0.5, 0.5],
        },
        ResolvedCuboid {
            from: [0.5, 0.0, 0.05],
            to: [0.5, 1.0, 0.95],
            faces: [None, None, None, None, Some(f(tex_id)), Some(f(tex_id))],
            rot_axis: 2,
            rot_angle: 45.0,
            rot_origin: [0.5, 0.5, 0.5],
        },
    ]
}

fn make_flat_item_cuboid(tex_id: &str, force_translucent: bool) -> ResolvedCuboid {
    make_box_ft(
        [0.0, 0.0, 0.46875],
        [1.0, 1.0, 0.53125],
        [tex_id; 6],
        [force_translucent; 6],
        false,
        false,
    )
}

fn builtin_block_model(block_id: &str, props: &BTreeMap<String, String>) -> Option<ResolvedModel> {
    let path = block_id.strip_prefix("minecraft:")?;
    let tex = format!("minecraft:block/{path}");
    let tint = infer_block_tint(block_id, false);
    let cuboids = match path {
        "grass_block" => {
            let dirt = "minecraft:block/dirt";
            let top = "minecraft:block/grass_block_top";
            let side = "minecraft:block/grass_block_side";
            let mut base = make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [dirt, top, side, side, side, side],
                false,
                true,
            );
            if let Some(up) = &mut base.faces[FACE_UP] {
                up.tint = true;
            }
            vec![base]
        }
        "short_grass" | "tall_grass" | "fern" | "large_fern" | "sugar_cane" | "dandelion"
        | "poppy" | "blue_orchid" | "allium" | "azure_bluet" | "oxeye_daisy" | "cornflower"
        | "lily_of_the_valley" | "rose_bush" | "peony" | "lilac" | "sunflower" | "seagrass"
        | "tall_seagrass" | "kelp" | "kelp_plant" | "oak_sapling" | "spruce_sapling"
        | "birch_sapling" | "cobweb" | "dead_bush" | "sweet_berry_bush" => make_cross_cuboids(
            &tex,
            tint != TintKind::None && !is_submerged_plant_id(block_id),
            false,
        ),
        "water" | "flowing_water" | "bubble_column" => {
            let water = "minecraft:block/water_still";
            vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, fluid_height(props), 1.0],
                [water; 6],
                true,
                false,
            )]
        }
        "lava" | "flowing_lava" => {
            let lava = "minecraft:block/lava_still";
            vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, fluid_height(props), 1.0],
                [lava; 6],
                false,
                false,
            )]
        }
        "snow" => {
            let layers = props
                .get("layers")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0)
                .clamp(1.0, 8.0);
            let snow = "minecraft:block/snow";
            vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, layers / 8.0, 1.0],
                [snow; 6],
                false,
                layers >= 8.0,
            )]
        }
        "oak_log" | "spruce_log" | "birch_log" | "jungle_log" | "acacia_log" | "dark_oak_log"
        | "mangrove_log" | "cherry_log" | "pale_oak_log" | "crimson_stem" | "warped_stem"
        | "basalt" | "polished_basalt" | "hay_block" | "bone_block" => {
            let top = format!("minecraft:block/{path}_top");
            let mut c = make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&top, &top, &tex, &tex, &tex, &tex],
                false,
                true,
            );
            match props.get("axis").map(String::as_str) {
                Some("z") => apply_blockstate_rotation(&mut c, 90, 0),
                Some("x") => apply_blockstate_rotation(&mut c, 90, 90),
                _ => {}
            }
            vec![c]
        }
        _ if path.ends_with("_slab") => {
            let mat = path.strip_suffix("_slab").unwrap_or(path);
            let plank = format!("minecraft:block/{mat}_planks");
            let t = if mat.contains("oak")
                || mat.contains("spruce")
                || mat.contains("birch")
                || mat.contains("jungle")
                || mat.contains("acacia")
                || mat.contains("cherry")
                || mat.contains("mangrove")
                || mat.contains("bamboo")
                || mat.contains("crimson")
                || mat.contains("warped")
            {
                plank
            } else {
                tex.clone()
            };
            let (y0, y1) = match props.get("type").map(String::as_str) {
                Some("top") => (0.5, 1.0),
                Some("double") => (0.0, 1.0),
                _ => (0.0, 0.5),
            };
            vec![make_box(
                [0.0, y0, 0.0],
                [1.0, y1, 1.0],
                [&t; 6],
                false,
                y1 - y0 >= 1.0,
            )]
        }
        _ if path.ends_with("_stairs") => {
            let mat = path.strip_suffix("_stairs").unwrap_or(path);
            let t = if mat.contains("oak")
                || mat.contains("spruce")
                || mat.contains("birch")
                || mat.contains("jungle")
                || mat.contains("acacia")
                || mat.contains("cherry")
                || mat.contains("mangrove")
            {
                format!("minecraft:block/{mat}_planks")
            } else {
                tex.clone()
            };
            let mut parts = vec![
                make_box([0.0, 0.0, 0.0], [1.0, 0.5, 1.0], [&t; 6], false, false),
                make_box([0.5, 0.5, 0.0], [1.0, 1.0, 1.0], [&t; 6], false, false),
            ];
            let rx = if props.get("half").map(String::as_str) == Some("top") {
                180
            } else {
                0
            };
            let ry = match props.get("facing").map(String::as_str) {
                Some("south") => 90,
                Some("west") => 180,
                Some("north") => 270,
                _ => 0,
            };
            for c in &mut parts {
                apply_blockstate_rotation(c, rx, ry);
            }
            parts
        }
        _ if path.ends_with("_leaves") => {
            vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&tex; 6],
                tint != TintKind::None,
                false,
            )]
        }
        _ if is_known_vanilla_cube(path) => {
            vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&tex; 6],
                tint != TintKind::None,
                !is_non_opaque_vanilla(path),
            )]
        }
        _ => return None,
    };

    Some(finalize_resolved_model(
        cuboids,
        Vec::new(),
        block_id,
        None,
        false,
    ))
}

#[must_use]
pub fn is_non_opaque_vanilla(path: &str) -> bool {
    path.ends_with("_leaves")
        || path.contains("glass")
        || matches!(
            path,
            "air"
                | "cave_air"
                | "void_air"
                | "water"
                | "flowing_water"
                | "lava"
                | "flowing_lava"
                | "bubble_column"
                | "ice"
                | "frosted_ice"
                | "slime_block"
                | "honey_block"
                | "barrier"
                | "spawner"
                | "beacon"
                | "scaffolding"
        )
}

fn is_known_vanilla_cube(path: &str) -> bool {
    matches!(
        path,
        "stone"
            | "granite"
            | "polished_granite"
            | "diorite"
            | "polished_diorite"
            | "andesite"
            | "polished_andesite"
            | "deepslate"
            | "cobbled_deepslate"
            | "cobblestone"
            | "mossy_cobblestone"
            | "dirt"
            | "coarse_dirt"
            | "rooted_dirt"
            | "mud"
            | "clay"
            | "sand"
            | "red_sand"
            | "gravel"
            | "bedrock"
            | "obsidian"
            | "crying_obsidian"
            | "netherrack"
            | "soul_sand"
            | "soul_soil"
            | "blackstone"
            | "nether_bricks"
            | "glowstone"
            | "end_stone"
            | "end_stone_bricks"
            | "purpur_block"
            | "snow_block"
            | "ice"
            | "frosted_ice"
            | "packed_ice"
            | "blue_ice"
            | "glass"
            | "terracotta"
            | "bricks"
            | "stone_bricks"
            | "moss_block"
            | "sculk"
            | "tuff"
            | "calcite"
            | "coal_ore"
            | "iron_ore"
            | "copper_ore"
            | "gold_ore"
            | "diamond_ore"
            | "emerald_ore"
            | "lapis_ore"
            | "redstone_ore"
            | "ancient_debris"
            | "oak_planks"
            | "spruce_planks"
            | "birch_planks"
            | "jungle_planks"
            | "acacia_planks"
            | "dark_oak_planks"
            | "mangrove_planks"
            | "cherry_planks"
            | "pale_oak_planks"
            | "crimson_planks"
            | "warped_planks"
            | "bamboo_planks"
            | "note_block"
            | "sandstone"
            | "red_sandstone"
            | "podzol"
            | "mycelium"
            | "farmland"
            | "crimson_nylium"
            | "warped_nylium"
            | "pumpkin"
            | "melon"
            | "wool"
            | "white_wool"
            | "prismarine"
            | "sea_lantern"
    ) || path.ends_with("_wool")
        || path.ends_with("_concrete")
        || path.ends_with("_terracotta")
        || path.ends_with("_stained_glass")
        || path.ends_with("_planks")
        || path.ends_with("_ore")
        || path.ends_with("_bricks")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_element_normalizes_inverted_bounds() {
        let el = serde_json::json!({
            "from": [16, 16, 16], "to": [0, 0, 0],
            "faces": {"up": {"texture": "demo:block/grid"}}
        });
        let c = parse_element(&el, &HashMap::new()).unwrap();
        assert_eq!(c.from, [0.0, 0.0, 0.0]);
        assert_eq!(c.to, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn blockstate_rotations_keep_normalized_element_extents() {
        let el = serde_json::json!({
            "from": [2, 16, 2], "to": [14, 2, 14],
            "faces": {"up": {"texture": "demo:block/grid"}}
        });
        let mut c = parse_element(&el, &HashMap::new()).unwrap();
        for axis in 0..3 {
            assert!(c.from[axis] <= c.to[axis]);
        }
        let original = c.clone();
        apply_blockstate_rotation(&mut c, 0, 90);
        assert_eq!(c.from, original.from);
        assert_eq!(c.to, original.to);
        apply_blockstate_rotation(&mut c, 90, 0);
        for axis in 0..3 {
            assert!(c.from[axis] <= c.to[axis]);
        }
        assert!(c.faces[FACE_NORTH].is_some());
        apply_blockstate_rotation(&mut c, 270, 270);
        assert_eq!(c, original);
    }

    #[test]
    fn static_block_entities_keep_their_parts_and_orientation() {
        let mut assets = HashMap::new();
        for (block, model) in [
            ("minecraft/chest", "minecraft:block/chest"),
            (
                "create/mechanical_mixer",
                "create:block/mechanical_mixer/block",
            ),
        ] {
            let (ns, name) = block.split_once('/').unwrap();
            assets.insert(
                format!("assets/{ns}/blockstates/{name}.json"),
                serde_json::json!({"variants":{"":{"model":model}}})
                    .to_string()
                    .into_bytes(),
            );
        }
        assets.insert(
            "assets/minecraft/models/block/chest.json".into(),
            br#"{"textures":{"particle":"block/oak_planks"}}"#.to_vec(),
        );
        for part in ["block", "pole", "head"] {
            assets.insert(
                format!("assets/create/models/block/mechanical_mixer/{part}.json"),
                serde_json::json!({"elements":[{"from":[1,0,1],"to":[2,8,2],
                    "faces":{"up":{"texture":format!("create:block/{part}")}}}]})
                .to_string()
                .into_bytes(),
            );
        }
        let src = LayeredAssetSource::from_overlay_map(assets, None);
        let get = |key| resolve_block_model(&src, key, None).unwrap().cuboids;
        let mixer = get("create:mechanical_mixer");
        assert_eq!(mixer.len(), 3);
        assert_eq!(mixer[0].from[1], 0.0);
        for part in &mixer[1..] {
            assert_eq!(part.from[1], -7.0 / 16.0);
            assert_eq!(part.to[1], 1.0 / 16.0);
        }
        let single = get("minecraft:chest[facing=north,type=single]");
        assert_eq!(single.len(), 3);
        assert_eq!(single[0].from[0], 1.0 / 16.0);
        assert_eq!(single[1].to[1], 14.0 / 16.0);
        assert_eq!(single[2].from[2], 0.0);
        let left = get("minecraft:chest[facing=east,type=left,waterlogged=false]");
        let right = get("minecraft:chest[facing=east,type=right,waterlogged=false]");
        for (l, r) in left.iter().zip(&right) {
            assert_eq!(l.to[2], 1.0);
            assert_eq!(r.from[2], 0.0);
            assert!(l.faces[FACE_SOUTH].is_none());
            assert!(r.faces[FACE_NORTH].is_none());
        }
        assert_eq!(left[2].to[0], 1.0);
        assert_eq!(right[2].to[0], 1.0);
    }

    #[test]
    fn resolves_parent_inheritance_var_chaining_variants_and_rotations() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/demo/blockstates/stove.json".into(),
            br#"{
                "variants": {
                    "facing=east,lit=true": { "model": "demo:block/stove_on", "y": 90 },
                    "facing=north,lit=true": { "model": "demo:block/stove_on" }
                }
            }"#
            .to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/base_orientable.json".into(),
            br##"{
                "textures": {
                    "top": "#top_alias",
                    "front": "#front_alias"
                },
                "elements": [{
                    "from": [0, 0, 0],
                    "to": [16, 16, 16],
                    "faces": {
                        "up": { "texture": "#top", "cullface": "up" },
                        "north": { "texture": "#front", "cullface": "north" }
                    }
                }]
            }"##
            .to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/stove_on.json".into(),
            br##"{
                "parent": "demo:block/base_orientable",
                "textures": {
                    "top_alias": "#top_final",
                    "top_final": "demo:block/stove_top_on",
                    "front_alias": "demo:block/stove_front_on"
                }
            }"##
            .to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);

        // Unsorted query properties must match `facing=east,lit=true` and rotate north -> east
        let east = resolve_block_model(&src, "demo:stove[lit=true,facing=east]", None).unwrap();
        assert_eq!(east.cuboids.len(), 1);
        let c = &east.cuboids[0];
        assert!(c.faces[FACE_NORTH].is_none());
        let east_face = c.faces[FACE_EAST].as_ref().unwrap();
        assert_eq!(east_face.tex_id, "demo:block/stove_front_on");
        assert_eq!(east_face.cull_face, FACE_EAST as u8);
        assert_eq!(east.top_texture.as_deref(), Some("demo:block/stove_top_on"));
    }

    #[test]
    fn obj_only_item_wrapper_resolves_as_success() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/demo/items/block/gear.json".into(),
            br#"{"model":{"type":"minecraft:model","model":"demo:block/gear"}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/gear.json".into(),
            br#"{"textures":{"0":"demo:block/gear"},"loader":"neoforge:obj","model":"demo:models/block/gear.obj"}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/gear.obj".into(),
            b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n".to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/gear.mtl".into(),
            b"newmtl 0\nmap_Kd #0\n".to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(&src, "demo:gear", None).unwrap();
        assert!(model.cuboids.is_empty());
        assert_eq!(model.triangles.len(), 1);
        assert_eq!(model.triangles[0].material, "demo:block/gear");
    }

    #[test]
    fn resolves_x90_rotation_and_multipart_and_item_wrappers() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/demo/blockstates/basket.json".into(),
            br#"{
                "variants": {
                    "facing=north": { "model": "demo:block/basket", "x": 90 }
                }
            }"#
            .to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/basket.json".into(),
            br##"{
                "textures": { "0": "demo:block/basket_top" },
                "elements": [{
                    "from": [0, 0, 0],
                    "to": [16, 16, 16],
                    "faces": { "up": { "texture": "#0", "cullface": "up" } }
                }]
            }"##
            .to_vec(),
        );
        overlay.insert(
            "assets/demo/blockstates/fence.json".into(),
            br#"{
                "multipart": [
                    { "apply": { "model": "demo:block/fence_post" } },
                    {
                        "when": { "AND": [{ "north": "true" }, { "OR": [{ "shape": "a|b" }] }] },
                        "apply": { "model": "demo:block/fence_side" }
                    }
                ]
            }"#
            .to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/fence_post.json".into(),
            br#"{"parent":"minecraft:block/fence_post","textures":{"texture":"demo:block/oak"}}"#
                .to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/fence_side.json".into(),
            br##"{"textures":{"t":"demo:block/oak"},"elements":[{"from":[7,0,0],"to":[9,16,8],"faces":{"north":{"texture":"#t"}}}]}"##
                .to_vec(),
        );
        overlay.insert(
            "assets/demo/items/-/block/bench.json".into(),
            br#"{"model":{"type":"minecraft:model","model":"demo:block/fence_post"}}"#.to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);

        // x=90 rotates +Y (up) to -Z (north)
        let basket = resolve_block_model(&src, "demo:basket[facing=north]", None).unwrap();
        assert!(basket.cuboids[0].faces[FACE_UP].is_none());
        let north = basket.cuboids[0].faces[FACE_NORTH].as_ref().unwrap();
        assert_eq!(north.cull_face, FACE_NORTH as u8);

        let fence_match =
            resolve_block_model(&src, "demo:fence[north=true,shape=b]", None).unwrap();
        assert_eq!(fence_match.cuboids.len(), 2);

        let fence_no_side =
            resolve_block_model(&src, "demo:fence[north=false,shape=b]", None).unwrap();
        assert_eq!(fence_no_side.cuboids.len(), 1);

        let bench = resolve_block_model(&src, "demo:bench", None).unwrap();
        assert_eq!(bench.cuboids.len(), 1);
    }

    #[test]
    fn water_wheel_has_blades() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/create/blockstates/water_wheel.json".into(),
            br#"{"variants":{"facing=up":{"model":"create:block/water_wheel/block"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/water_wheel/block.json".into(),
            br#"{"elements":[{"from":[1.95,1,1.95],"to":[14.05,0,14.05],"faces":{"down":{"texture":"demo:block/hub"}}}]}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/water_wheel/wheel.json".into(),
            br#"{"textures":{"log":"demo:block/log"},"loader":"neoforge:obj","model":"create:models/block/water_wheel/wheel.obj"}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/water_wheel/wheel.obj".into(),
            b"mtllib wheel.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl log\nf 1/1 2/2 3/3\n".to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/water_wheel/wheel.mtl".into(),
            b"newmtl log\nmap_Kd #log\n".to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(&src, "create:water_wheel[facing=up]", None).unwrap();
        assert_eq!(model.cuboids.len(), 1);
        assert!(model.cuboids[0].from[1] <= model.cuboids[0].to[1]);
        assert_eq!(model.triangles.len(), 1);
        assert_eq!(model.triangles[0].material, "demo:block/log");
    }

    #[test]
    fn crushing_wheel_axis_rotation_orients_model() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/create/blockstates/crushing_wheel.json".into(),
            br#"{"variants":{
                "axis=x":{"model":"create:block/crushing_wheel/particle"},
                "axis=y":{"model":"create:block/crushing_wheel/particle"},
                "axis=z":{"model":"create:block/crushing_wheel/particle"}
            }}"#
            .to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/crushing_wheel/particle.json".into(),
            br#"{"textures":{"particle":"create:block/andesite"}}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/crushing_wheel/block.json".into(),
            br#"{"elements":[{"from":[-9,0,-9],"to":[25,16,25],"faces":{
                "down":{"texture":"create:block/crushing_wheel"},
                "up":{"texture":"create:block/crushing_wheel"},
                "north":{"texture":"create:block/crushing_wheel"},
                "south":{"texture":"create:block/crushing_wheel"},
                "west":{"texture":"create:block/crushing_wheel"},
                "east":{"texture":"create:block/crushing_wheel"}
            }}]}"#
                .to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay.clone(), None);
        let size = |axis: &str| {
            let model =
                resolve_block_model(&src, &format!("create:crushing_wheel[axis={axis}]"), None)
                    .unwrap();
            let c = &model.cuboids[0];
            [
                c.to[0] - c.from[0],
                c.to[1] - c.from[1],
                c.to[2] - c.from[2],
            ]
        };
        let y = size("y");
        assert!((y[1] - 1.0).abs() < 1e-4, "{y:?}");
        assert!(y[0] > 2.0 && y[2] > 2.0, "{y:?}");
        let x = size("x");
        assert!((x[0] - 1.0).abs() < 1e-4, "{x:?}");
        assert!(x[1] > 2.0 && x[2] > 2.0, "{x:?}");
        let z = size("z");
        assert!((z[2] - 1.0).abs() < 1e-4, "{z:?}");
        assert!(z[0] > 2.0 && z[1] > 2.0, "{z:?}");

        let tmp = std::env::temp_dir().join(format!(
            "hoshisora_crushing_wheel_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pack = tmp.join("pack.zip");
        let file = std::fs::File::create(&pack).unwrap();
        let mut zw = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default();
        for (path, bytes) in &overlay {
            zw.start_file(path, opts).unwrap();
            std::io::Write::write_all(&mut zw, bytes).unwrap();
        }
        zw.finish().unwrap();
        let registry = crate::atlas::AssetRegistry::build(None, Some(&pack), None).unwrap();
        let x_id = registry.lookup_id("create:crushing_wheel[axis=x]");
        let y_id = registry.lookup_id("create:crushing_wheel[axis=y]");
        let z_id = registry.lookup_id("create:crushing_wheel[axis=z]");
        assert!(!registry.is_fallback_model(x_id));
        assert!(!registry.is_fallback_model(y_id));
        assert!(!registry.is_fallback_model(z_id));
        assert_ne!(x_id, y_id);
        assert_ne!(x_id, z_id);
        assert_ne!(y_id, z_id);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn deployer_has_hand() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/create/blockstates/deployer.json".into(),
            br#"{"variants":{"axis_along_first=true,facing=north":{"model":"create:block/deployer/horizontal"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/deployer/horizontal.json".into(),
            br#"{"elements":[{"from":[0,0,0],"to":[16,16,2],"faces":{"north":{"texture":"demo:block/casing"}}}]}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/deployer/pole.json".into(),
            br#"{"elements":[{"from":[6,6,4],"to":[10,10,12],"faces":{"north":{"texture":"demo:block/pole"}}}]}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/deployer/hand_pointing.json".into(),
            br#"{"elements":[{"from":[5,5,12],"to":[11,11,14],"faces":{"north":{"texture":"demo:block/hand"}}}]}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(
            &src,
            "create:deployer[axis_along_first=true,facing=north]",
            None,
        )
        .unwrap();
        assert_eq!(model.cuboids.len(), 3);
        assert_eq!(
            model.cuboids[2].faces[FACE_NORTH].as_ref().unwrap().tex_id,
            "demo:block/hand"
        );
    }

    #[test]
    fn is_air_id_treats_invisible_technical_blocks_as_air() {
        for id in [
            "minecraft:barrier",
            "barrier",
            "minecraft:light",
            "light",
            "minecraft:light[level=15]",
            "minecraft:structure_void",
            "structure_void",
            "minecraft:moving_piston",
            "moving_piston",
            "create:water_wheel_structure[facing=east]",
        ] {
            assert!(is_air_id(id), "{id} should be air");
        }
        assert!(!is_air_id("minecraft:stone"));
        assert!(!is_air_id("stone"));

        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/blockstates/barrier.json".into(),
            br#"{"variants":{"":{"model":"minecraft:block/barrier"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/barrier.json".into(),
            br#"{"textures":{"particle":"minecraft:item/barrier"}}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        assert!(resolve_block_model(&src, "minecraft:barrier", None).is_none());
        assert!(resolve_block_model(&src, "minecraft:light[level=12]", None).is_none());
        assert!(resolve_block_model(&src, "minecraft:structure_void", None).is_none());
        assert!(resolve_block_model(&src, "minecraft:moving_piston", None).is_none());
    }

    #[test]
    fn empty_explicit_elements_does_not_synthesize_cube() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/polymer/models/block/empty.json".into(),
            br#"{"textures":{"particle":"polymer:block/empty"},"elements":[]}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/blockstates/empty_direct.json".into(),
            br#"{"variants":{"":{"model":"polymer:block/empty"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/blockstates/empty_child.json".into(),
            br#"{"variants":{"":{"model":"demo:block/empty_child"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/empty_child.json".into(),
            br#"{"parent":"polymer:block/empty","textures":{"extra":"demo:block/unused"}}"#
                .to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        assert!(resolve_block_model(&src, "demo:empty_direct", None).is_none());
        assert!(resolve_block_model(&src, "demo:empty_child", None).is_none());
    }

    #[test]
    fn partial_overlay_blockstate_falls_back_to_vanilla_json() {
        let base = std::env::temp_dir().join(format!(
            "hoshisora_model_overlay_fallback_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("assets/minecraft/blockstates")).unwrap();
        std::fs::create_dir_all(base.join("assets/minecraft/models/block")).unwrap();
        std::fs::write(
            base.join("assets/minecraft/blockstates/kelp.json"),
            br#"{"variants":{"":{"model":"minecraft:block/kelp"}}}"#,
        )
        .unwrap();
        std::fs::write(
            base.join("assets/minecraft/models/block/kelp.json"),
            br#"{"parent":"minecraft:block/cross","textures":{"cross":"minecraft:block/kelp"}}"#,
        )
        .unwrap();

        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/blockstates/kelp.json".into(),
            br#"{"variants":{"age=25":[{"model":"polymer:block/empty"}]}}"#.to_vec(),
        );
        overlay.insert(
            "assets/polymer/models/block/empty.json".into(),
            br#"{"textures":{"particle":"polymer:block/empty"},"elements":[]}"#.to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, Some(&base));
        for key in [
            "minecraft:kelp[age=3]",
            "minecraft:kelp",
            "minecraft:kelp[age=25]",
        ] {
            let resolved = resolve_block_model(&src, key, None)
                .unwrap_or_else(|| panic!("{key} should fall back to vanilla kelp.json"));
            assert_eq!(resolved.cuboids.len(), 2, "{key} should have cross cuboids");
            assert_eq!(
                resolved.primary_texture.as_deref(),
                Some("minecraft:block/kelp")
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn multipart_bare_block_resolves_default_applies() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/models/block/template_single_face.json".into(),
            br##"{
                "textures":{"particle":"#texture"},
                "elements":[{"from":[0,0,0],"to":[16,16,0],"faces":{"north":{"texture":"#texture","cullface":"north"}}}]
            }"##
            .to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/brown_mushroom_block.json".into(),
            br#"{"parent":"minecraft:block/template_single_face","textures":{"texture":"minecraft:block/brown_mushroom_block"}}"#
                .to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/mushroom_block_inside.json".into(),
            br#"{"parent":"minecraft:block/template_single_face","textures":{"texture":"minecraft:block/mushroom_block_inside"}}"#
                .to_vec(),
        );
        overlay.insert(
            "assets/minecraft/blockstates/brown_mushroom_block.json".into(),
            br#"{
                "multipart": [
                    {"when":{"north":"true"},"apply":{"model":"minecraft:block/brown_mushroom_block"}},
                    {"when":{"east":"true"},"apply":{"model":"minecraft:block/brown_mushroom_block","y":90}},
                    {"when":{"south":"true"},"apply":{"model":"minecraft:block/brown_mushroom_block","y":180}},
                    {"when":{"west":"true"},"apply":{"model":"minecraft:block/brown_mushroom_block","y":270}},
                    {"when":{"up":"true"},"apply":{"model":"minecraft:block/brown_mushroom_block","x":270}},
                    {"when":{"down":"true"},"apply":{"model":"minecraft:block/brown_mushroom_block","x":90}},
                    {"when":{"north":"false"},"apply":{"model":"minecraft:block/mushroom_block_inside"}}
                ]
            }"#
            .to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/vine.json".into(),
            br##"{"textures":{"vine":"minecraft:block/vine"},"elements":[{"from":[0,0,0.8],"to":[16,16,0.8],"faces":{"north":{"texture":"#vine","tintindex":0}}}]}"##
                .to_vec(),
        );
        overlay.insert(
            "assets/minecraft/blockstates/vine.json".into(),
            br#"{
                "multipart": [
                    {"when":{"north":"true"},"apply":{"model":"minecraft:block/vine"}},
                    {"when":{"east":"false","north":"false","south":"false","up":"false","west":"false"},"apply":{"model":"minecraft:block/vine"}}
                ]
            }"#
            .to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let shroom = resolve_block_model(&src, "minecraft:brown_mushroom_block", None).unwrap();
        assert_eq!(shroom.cuboids.len(), 6);
        assert_eq!(
            shroom.top_texture.as_deref(),
            Some("minecraft:block/brown_mushroom_block")
        );

        let vine = resolve_block_model(&src, "minecraft:vine", None).unwrap();
        assert!(!vine.cuboids.is_empty());
        assert_eq!(vine.tint_hint, TintKind::Foliage);
    }

    #[test]
    fn water_model_forces_face_tint_and_water_tint_kind() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/blockstates/water.json".into(),
            br#"{"variants":{"":{"model":"minecraft:block/water"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/water.json".into(),
            br#"{"textures":{"particle":"block/water_still"}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/pool.json".into(),
            br#"{"textures":{"all":"demo:block/pool"}}"#.to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let water = resolve_block_model(&src, "minecraft:water", None).unwrap();
        assert_eq!(water.tint_hint, TintKind::Water);
        assert!(!water.cuboids.is_empty());
        for c in &water.cuboids {
            for face in c.faces.iter().flatten() {
                assert!(face.tint, "water face should force tint=true");
            }
        }

        let manifest_water = BlockAppearanceEntry {
            model_id: Some("demo:block/pool".into()),
            tint: TintKind::Water,
            waterlogged: true,
            ..Default::default()
        };
        let pool = resolve_block_model(&src, "demo:pool", Some(&manifest_water)).unwrap();
        assert_eq!(pool.tint_hint, TintKind::Water);
        for c in &pool.cuboids {
            for face in c.faces.iter().flatten() {
                assert!(face.tint, "TintKind::Water face should force tint=true");
            }
        }

        for plant in [
            "minecraft:kelp",
            "minecraft:kelp_plant",
            "minecraft:seagrass",
            "minecraft:tall_seagrass",
        ] {
            let m = resolve_block_model(&src, plant, None).unwrap();
            assert!(!m.cuboids.is_empty());
            for c in &m.cuboids {
                for face in c.faces.iter().flatten() {
                    assert!(!face.tint, "{plant} face should stay untinted");
                }
            }
        }
    }

    #[test]
    fn object_textures_and_force_translucent_preserve_faces() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/blockstates/glass.json".into(),
            br#"{"variants":{"":{"model":"minecraft:block/glass"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/glass.json".into(),
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":{"force_translucent":true,"sprite":"minecraft:block/glass"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/polydecorations/models/block/wind_chime/base.json".into(),
            br##"{
                "textures":{"1":{"sprite":"polydecorations:block/wind_chime"}},
                "elements":[{
                    "from":[4,11,4],"to":[12,13,12],
                    "faces":{
                        "up":{"texture":"#planks"},
                        "north":{"texture":"#1"}
                    }
                }]
            }"##
            .to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let glass = resolve_block_model(&src, "minecraft:glass", None).unwrap();
        assert_eq!(glass.cuboids.len(), 1);
        for face in glass.cuboids[0].faces.iter().flatten() {
            assert_eq!(face.tex_id, "minecraft:block/glass");
            assert!(face.force_translucent);
        }

        let chime = resolve_block_model(
            &src,
            "polydecorations:wind_chime",
            Some(&BlockAppearanceEntry {
                visual_kind: VisualKind::DisplayEntity,
                client_blockstate: Some("minecraft:barrier".into()),
                model_id: Some("polydecorations:block/wind_chime/base".into()),
                opaque: false,
                ..Default::default()
            }),
        )
        .unwrap();
        let c = &chime.cuboids[0];
        assert_eq!(
            c.faces[FACE_UP].as_ref().unwrap().tex_id,
            "minecraft:block/spruce_planks"
        );
        assert_eq!(
            c.faces[FACE_NORTH].as_ref().unwrap().tex_id,
            "polydecorations:block/wind_chime"
        );
        assert!(!c.faces[FACE_UP].as_ref().unwrap().force_translucent);
    }

    #[test]
    fn untinted_leaves_infer_none_and_clear_face_tint() {
        for id in [
            "minecraft:cherry_leaves",
            "minecraft:azalea_leaves",
            "minecraft:flowering_azalea_leaves",
            "minecraft:pale_oak_leaves",
        ] {
            assert_eq!(infer_block_tint(id, true), TintKind::None, "{id}");
        }
        assert_eq!(
            infer_block_tint("minecraft:oak_leaves", true),
            TintKind::Foliage
        );

        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/models/block/leaves.json".into(),
            br##"{
                "elements":[{
                    "from":[0,0,0],"to":[16,16,16],
                    "faces":{"up":{"texture":"#all","tintindex":0,"cullface":"up"}}
                }]
            }"##
            .to_vec(),
        );
        overlay.insert(
            "assets/minecraft/blockstates/cherry_leaves.json".into(),
            br#"{"variants":{"":{"model":"minecraft:block/cherry_leaves"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/cherry_leaves.json".into(),
            br#"{"parent":"minecraft:block/leaves","textures":{"all":"minecraft:block/cherry_leaves"}}"#.to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let cherry = resolve_block_model(&src, "minecraft:cherry_leaves", None).unwrap();
        assert_eq!(cherry.tint_hint, TintKind::None);
        assert!(!cherry.cuboids[0].faces[FACE_UP].as_ref().unwrap().tint);
    }

    #[test]
    fn polymer_item_prefix_strip_rotation_range_dispatch_and_display_client_blockstate() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/tsa/items/carpentry_table.json".into(),
            br#"{"model":{"type":"minecraft:range_dispatch","entries":[{"threshold":1.0,"model":"tsa:block/carpentry_hi"}],"fallback":{"type":"minecraft:model","model":"tsa:block/carpentry_base"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/tsa/models/block/carpentry_base.json".into(),
            br##"{"textures":{"0":"tsa:block/carpentry"},"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"north":{"texture":"#0"}}}]}"##.to_vec(),
        );
        overlay.insert(
            "assets/demo/items/gauge.json".into(),
            br#"{"model":{"type":"minecraft:range_dispatch","entries":[{"threshold":2.0,"model":"demo:block/high"},{"threshold":0.5,"model":"demo:block/low"}]}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/low.json".into(),
            br##"{"textures":{"0":"demo:block/low"},"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"up":{"texture":"#0"}}}]}"##.to_vec(),
        );
        overlay.insert(
            "assets/polydecorations/models/block/lantern_support.json".into(),
            br##"{"textures":{"0":"polydecorations:block/support"},"elements":[{"from":[7,11,5],"to":[9,13,14],"faces":{"north":{"texture":"#0"}}}]}"##.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/blockstates/lantern.json".into(),
            br#"{"variants":{"hanging=false":{"model":"minecraft:block/lantern"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/lantern.json".into(),
            br##"{"textures":{"l":"minecraft:block/lantern"},"elements":[{"from":[5,0,5],"to":[11,7,11],"faces":{"up":{"texture":"#l"}}}]}"##.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/blockstates/soul_campfire.json".into(),
            br#"{"variants":{"facing=west,lit=false,signal_fire=true":{"model":"polymer:block/empty"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/polymer/models/block/empty.json".into(),
            br#"{"elements":[]}"#.to_vec(),
        );

        let src = LayeredAssetSource::from_overlay_map(overlay, None);

        // `tsa:block/carpentry_table` strips `block/` -> `assets/tsa/items/carpentry_table.json`
        // `rotation=4` rotates north -> east
        let tsa_entry = BlockAppearanceEntry {
            visual_kind: VisualKind::DisplayEntity,
            client_blockstate: Some(
                "minecraft:soul_campfire[facing=west,lit=false,signal_fire=true]".into(),
            ),
            model_id: Some("tsa:block/carpentry_table".into()),
            opaque: false,
            ..Default::default()
        };
        let carpentry =
            resolve_block_model(&src, "tsa:carpentry_table[rotation=4]", Some(&tsa_entry)).unwrap();
        assert_eq!(carpentry.cuboids.len(), 1);
        assert!(carpentry.cuboids[0].faces[FACE_EAST].is_some());
        assert!(carpentry.cuboids[0].faces[FACE_NORTH].is_none());

        // `range_dispatch` without `fallback` picks lowest threshold entry
        let gauge_entry = BlockAppearanceEntry {
            visual_kind: VisualKind::DisplayEntity,
            model_id: Some("demo:item/gauge".into()),
            opaque: false,
            ..Default::default()
        };
        let gauge = resolve_block_model(&src, "demo:gauge", Some(&gauge_entry)).unwrap();
        assert_eq!(gauge.primary_texture.as_deref(), Some("demo:block/low"));

        // `infer_props_rot_y` mapping
        let mut p = BTreeMap::new();
        p.insert("facing".into(), "south".into());
        assert_eq!(infer_props_rot_y(&p), 180);
        p.clear();
        p.insert("rotation".into(), "12".into());
        assert_eq!(infer_props_rot_y(&p), 270);

        // `DisplayEntity` with visible `client_blockstate` appends `lantern` cuboids
        let wall_lantern_entry = BlockAppearanceEntry {
            visual_kind: VisualKind::DisplayEntity,
            client_blockstate: Some("minecraft:lantern[hanging=false]".into()),
            model_id: Some("polydecorations:block/lantern_support".into()),
            light_emission: 15,
            opaque: false,
            ..Default::default()
        };
        let wl = resolve_block_model(
            &src,
            "polydecorations:wall_lantern[facing=west]",
            Some(&wall_lantern_entry),
        )
        .unwrap();
        assert_eq!(wl.cuboids.len(), 2);
        assert!(wl.cuboids[0].faces[FACE_WEST].is_some());
        assert_eq!(
            wl.cuboids[1].faces[FACE_UP].as_ref().unwrap().tex_id,
            "minecraft:block/lantern"
        );
    }

    #[test]
    fn invisible_technical_blocks_have_no_geometry() {
        let src = LayeredAssetSource::from_overlay_map(HashMap::new(), None);
        for key in [
            "create:crushing_wheel_controller",
            "create:fake_track",
            "railways:casing_collision",
            "create:track[shape=none]",
            "railways:track_fancy[shape=none]",
        ] {
            let model = resolve_block_model(&src, key, None).unwrap();
            assert!(model.hidden, "{key}");
            assert!(model.cuboids.is_empty());
            assert!(model.triangles.is_empty());
        }
        let mut overlay = HashMap::new();
        overlay.insert("assets/demo/models/block/x.json".into(), br##"{"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"up":{"texture":"#all"}}}],"textures":{"all":"demo:block/x"}}"##.to_vec());
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let entry = BlockAppearanceEntry {
            model_id: Some("demo:block/x".into()),
            render_shape: Some("INVISIBLE".into()),
            ..Default::default()
        };
        let hidden = resolve_block_model(&src, "demo:x", Some(&entry)).unwrap();
        assert!(hidden.hidden);
        assert!(hidden.cuboids.is_empty());
        let entry = BlockAppearanceEntry {
            model_id: Some("demo:block/x".into()),
            ..Default::default()
        };
        assert!(resolve_block_model(&src, "demo:x", Some(&entry)).is_some());
    }

    #[test]
    fn obj_loader_parses_create_cogwheel() {
        let mut overlay = HashMap::new();
        overlay.insert("assets/create/models/block/cogwheel/block.json".into(), br#"{"parent":"create:block/large_wheels","textures":{"0":"create:block/cogwheel_axis","1":"create:block/axis_top","2":"create:block/cogwheel_1","3":"create:block/cogwheel_2","particle":"minecraft:block/stripped_spruce_log_top"},"loader":"neoforge:obj","flip_v":true,"model":"create:models/block/cogwheel/block.obj"}"#.to_vec());
        overlay.insert(
            "assets/create/models/block/large_wheels.json".into(),
            br#"{"parent":"minecraft:block/block"}"#.to_vec(),
        );
        overlay.insert("assets/create/models/block/cogwheel/block.obj".into(), b"mtllib block.mtl\nv 0 0 0.25\nv 1 0 0.25\nv 1 1 0.25\nv 0 1 0.25\nvt 0 0.25\nvt 1 0.25\nvt 1 0.75\nvt 0 0.75\nusemtl cogwheel_1\nf 1/1 2/2 3/3 4/4\n".to_vec());
        overlay.insert(
            "assets/create/models/block/cogwheel/block.mtl".into(),
            b"newmtl cogwheel_1\nmap_Kd #2\n".to_vec(),
        );
        overlay.insert("assets/create/blockstates/cogwheel.json".into(), br#"{"variants":{"axis=y":{"model":"create:block/cogwheel/block"},"axis=z":{"model":"create:block/cogwheel/block","x":90}}}"#.to_vec());
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(&src, "create:cogwheel[axis=y]", None).unwrap();
        assert!(model.cuboids.is_empty());
        assert_eq!(model.triangles.len(), 2);
        assert!(
            model
                .triangles
                .iter()
                .all(|t| t.material == "create:block/cogwheel_1")
        );
        assert!(
            model
                .triangles
                .iter()
                .flat_map(|t| t.pos)
                .all(|p| p.iter().all(|v| (0.0..=1.0).contains(v)))
        );
        assert_eq!(
            model.triangles[0]
                .uv
                .iter()
                .find(|uv| uv[0] == 0.0)
                .unwrap()[1],
            12.0
        );
        let rotated = resolve_block_model(&src, "create:cogwheel[axis=z]", None).unwrap();
        assert!(
            rotated
                .triangles
                .iter()
                .flat_map(|t| t.pos)
                .all(|p| p.iter().all(|v| *v >= -1e-5 && *v <= 1.0 + 1e-5))
        );
    }

    #[test]
    fn obj_model_without_mtllib_uses_texture_0() {
        let mut overlay = HashMap::new();
        overlay.insert("assets/create/models/block/cogwheel/block.json".into(), br#"{"textures":{"0":"create:block/cogwheel_axis"},"loader":"neoforge:obj","model":"create:models/block/cogwheel/block.obj"}"#.to_vec());
        overlay.insert("assets/create/models/block/cogwheel/block.obj".into(), b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3 4/4\n".to_vec());
        overlay.insert(
            "assets/create/blockstates/cogwheel.json".into(),
            br#"{"variants":{"":{"model":"create:block/cogwheel/block"}}}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(&src, "create:cogwheel", None).unwrap();
        assert_eq!(model.triangles.len(), 2);
        assert!(
            model
                .triangles
                .iter()
                .all(|t| t.material == "create:block/cogwheel_axis")
        );
    }

    #[test]
    fn invisible_blocks_resolve_to_explicit_hidden_model() {
        let src = LayeredAssetSource::from_overlay_map(HashMap::new(), None);
        for key in [
            "create:crushing_wheel_controller",
            "create:fake_track",
            "railways:casing_collision",
            "railways:track_oak[shape=none,turn=true,waterlogged=true]",
        ] {
            let model = resolve_block_model(&src, key, None).unwrap();
            assert!(model.hidden);
            assert!(model.cuboids.is_empty());
            assert!(model.triangles.is_empty());
        }
    }

    #[test]
    fn undefined_texture_variables_are_rejected() {
        let textures = HashMap::from([(
            "particle".into(),
            TextureEntry {
                value: "demo:block/x".into(),
                force_translucent: false,
            },
        )]);
        assert!(resolve_texture_ref("#all", &textures).is_none());
        assert!(resolve_texture_ref("#0", &textures).is_none());
        assert_eq!(
            resolve_texture_ref("#planks", &textures).unwrap().0,
            "minecraft:block/spruce_planks"
        );
    }

    #[test]
    fn bare_texture_name_resolves_from_textures_map() {
        let textures = HashMap::from([(
            "all".into(),
            TextureEntry {
                value: "demo:block/heavy_core".into(),
                force_translucent: false,
            },
        )]);
        assert_eq!(
            resolve_texture_ref("all", &textures).unwrap().0,
            "demo:block/heavy_core"
        );
        assert!(resolve_texture_ref("all", &HashMap::new()).is_none());
        assert!(resolve_texture_ref("0", &HashMap::new()).is_none());
        let el = serde_json::json!({
            "from": [4, 0, 4], "to": [12, 8, 12],
            "faces": {"north": {"texture": "all"}}
        });
        let c = parse_element(&el, &textures).unwrap();
        assert_eq!(
            c.faces[FACE_NORTH].as_ref().unwrap().tex_id,
            "demo:block/heavy_core"
        );
    }

    #[test]
    fn obj_loader_on_parent_with_named_textures() {
        let mut overlay = HashMap::new();
        overlay.insert("assets/demo/models/block/parent.json".into(), br#"{"loader":"neoforge:obj","model":"demo:models/block/parent.obj","parent":"demo:block/textures"}"#.to_vec());
        overlay.insert(
            "assets/demo/models/block/textures.json".into(),
            br#"{"textures":{"axis":"demo:block/axis"}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/parent.obj".into(),
            b"mtllib parent.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl mat\nf 1/1 2/2 3/3\n"
                .to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/parent.mtl".into(),
            b"newmtl mat\nmap_Kd #axis\n".to_vec(),
        );
        overlay.insert(
            "assets/demo/blockstates/parent.json".into(),
            br#"{"variants":{"":{"model":"demo:block/parent"}}}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(&src, "demo:parent", None).unwrap();
        assert_eq!(model.triangles.len(), 1);
        assert_eq!(model.triangles[0].material, "demo:block/axis");
    }

    #[test]
    fn composite_loader_merges_children() {
        let mut overlay = HashMap::new();
        overlay.insert("assets/demo/models/block/comp.json".into(), br##"{"loader":"neoforge:composite","textures":{"a":"demo:block/a"},"children":{"overlay":{"textures":{"a":"demo:block/b"},"elements":[{"from":[0,8,0],"to":[16,16,16],"faces":{"up":{"texture":"#a"}}}]},"base":{"elements":[{"from":[0,0,0],"to":[16,8,16],"faces":{"up":{"texture":"#a"}}}]}}}"##.to_vec());
        overlay.insert(
            "assets/demo/blockstates/comp.json".into(),
            br#"{"variants":{"":{"model":"demo:block/comp"}}}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(&src, "demo:comp", None).unwrap();
        assert_eq!(model.cuboids.len(), 2);
        assert_eq!(
            model.cuboids[0].faces[FACE_UP].as_ref().unwrap().tex_id,
            "demo:block/a"
        );
        assert_eq!(
            model.cuboids[1].faces[FACE_UP].as_ref().unwrap().tex_id,
            "demo:block/b"
        );
    }

    #[test]
    fn particle_only_stub_is_not_a_full_cube() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/demo/models/block/particle.json".into(),
            br#"{"textures":{"particle":"demo:block/x"}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/blockstates/particle.json".into(),
            br#"{"variants":{"":{"model":"demo:block/particle"}}}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let model = resolve_block_model(&src, "demo:particle", None).unwrap();
        assert!(model.synthesized_from_particle);
        assert_eq!(model.cuboids.len(), 1);
        let cuboid = &model.cuboids[0];
        assert_ne!(cuboid.rot_axis, 0);
        assert_eq!(cuboid.rot_angle, 0.0);
        for face in cuboid.faces.iter().flatten() {
            assert_eq!(face.tex_id, "demo:block/x");
            assert!(face.force_translucent);
        }

        // Atlas must classify the particle cube as non-occluding, not a full cube.
        let tmp = std::env::temp_dir().join(format!(
            "hoshisora_particle_stub_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("assets/minecraft/blockstates")).unwrap();
        std::fs::create_dir_all(tmp.join("assets/minecraft/models/block")).unwrap();
        std::fs::write(
            tmp.join("assets/minecraft/blockstates/particle.json"),
            br#"{"variants":{"":{"model":"minecraft:block/particle"}}}"#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("assets/minecraft/models/block/particle.json"),
            br#"{"textures":{"particle":"demo:block/x"}}"#,
        )
        .unwrap();
        let registry = crate::atlas::AssetRegistry::build(Some(&tmp), None, None).unwrap();
        let id = registry.lookup_id("minecraft:particle");
        let def = registry
            .models()
            .models
            .iter()
            .find(|m| m.id == id)
            .unwrap();
        assert!(!def.is_full_cube);
        assert!(!def.opaque);
        assert_eq!(def.pass, hoshisora_protocol::RenderPass::Translucent);
        assert_eq!(def.cuboids.len(), 1);
        let _ = std::fs::remove_dir_all(&tmp);
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/demo/models/block/all.json".into(),
            br#"{"textures":{"all":"demo:block/x"}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/blockstates/all.json".into(),
            br#"{"variants":{"":{"model":"demo:block/all"}}}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        assert_eq!(
            resolve_block_model(&src, "demo:all", None)
                .unwrap()
                .cuboids
                .len(),
            1
        );
    }

    #[test]
    fn only_invisible_render_shape_hides_entityblock_animated_keeps_its_model() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/demo/blockstates/ber.json".into(),
            br#"{"variants":{"":{"model":"demo:block/ber"}}}"#.to_vec(),
        );
        overlay.insert(
            "assets/demo/models/block/ber.json".into(),
            br#"{"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"up":{"texture":"demo:block/ber"}}}]}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let entry = |shape: &str| BlockAppearanceEntry {
            render_shape: Some(shape.to_string()),
            ..Default::default()
        };
        let model = |shape: &str| resolve_block_model(&src, "demo:ber", Some(&entry(shape)));

        let hidden = model("INVISIBLE").unwrap();
        assert!(hidden.hidden);
        assert!(hidden.cuboids.is_empty() && hidden.triangles.is_empty());

        let animated = model("ENTITYBLOCK_ANIMATED").unwrap();
        assert!(!animated.hidden);
        assert_eq!(animated.cuboids.len(), 1);

        let normal = model("MODEL").unwrap();
        assert!(!normal.hidden);
        assert_eq!(normal.cuboids.len(), 1);
    }

    #[test]
    fn water_and_lava_ignore_invisible_render_shape() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/minecraft/models/block/water.json".into(),
            br#"{"textures":{"particle":"minecraft:block/water_still"}}"#.to_vec(),
        );
        overlay.insert(
            "assets/minecraft/models/block/lava.json".into(),
            br#"{"textures":{"particle":"minecraft:block/lava_still"}}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let invisible = BlockAppearanceEntry {
            render_shape: Some("INVISIBLE".into()),
            opaque: false,
            ..Default::default()
        };
        let water0 = resolve_block_model(&src, "minecraft:water[level=0]", Some(&invisible))
            .expect("water[level=0] must not be dropped");
        assert!(!water0.hidden);
        assert_eq!(water0.tint_hint, TintKind::Water);
        assert!((water0.cuboids[0].to[1] - 0.875).abs() < 1e-4);

        let water4 = resolve_block_model(&src, "minecraft:water[level=4]", Some(&invisible))
            .expect("water[level=4] must resolve");
        assert!(water4.cuboids[0].to[1] < 0.5 && water4.cuboids[0].to[1] > 0.4);

        let water8 = resolve_block_model(&src, "minecraft:water[level=8]", Some(&invisible))
            .expect("water[level=8] must resolve");
        assert!((water8.cuboids[0].to[1] - 1.0).abs() < 1e-4);

        let lava0 = resolve_block_model(&src, "minecraft:lava[level=0]", Some(&invisible))
            .expect("lava[level=0] must not be dropped");
        assert!(!lava0.hidden);
        assert!((lava0.cuboids[0].to[1] - 0.875).abs() < 1e-4);

        let modded_fluid = BlockAppearanceEntry {
            render_shape: Some("INVISIBLE".into()),
            is_fluid: true,
            textures: BTreeMap::from([("all".into(), "demo:block/oil".into())]),
            ..Default::default()
        };
        let oil = resolve_block_model(&src, "demo:oil[level=0]", Some(&modded_fluid)).unwrap();
        assert!(!oil.hidden);
        assert!(!oil.cuboids.is_empty());
    }

    #[test]
    fn rotate_cuboid_x90_maps_up_to_north_matching_vanilla() {
        // Matches vanilla observer.json/piston.json: x=90 turns +Y (up) -> -Z (north) and -Z -> -Y (down).
        let mut c = make_box(
            [0.25, 0.75, 0.0],
            [0.75, 1.0, 0.5],
            ["d", "u", "n", "s", "w", "e"],
            false,
            true,
        );
        apply_blockstate_rotation(&mut c, 90, 0);
        assert!((c.from[1] - 0.0).abs() < 1e-4 && (c.to[1] - 0.5).abs() < 1e-4);
        assert!((c.from[2] - 0.0).abs() < 1e-4 && (c.to[2] - 0.25).abs() < 1e-4);
        assert_eq!(c.faces[FACE_NORTH].as_ref().unwrap().tex_id, "u");
        assert_eq!(c.faces[FACE_DOWN].as_ref().unwrap().tex_id, "n");
        assert_eq!(c.faces[FACE_SOUTH].as_ref().unwrap().tex_id, "d");
        assert_eq!(c.faces[FACE_UP].as_ref().unwrap().tex_id, "s");
    }

    #[test]
    fn mechanical_crafter_pointing_distinct_models() {
        let mut overlay = HashMap::new();
        let mut variants = serde_json::Map::new();
        for pointing in ["up", "down", "left", "right"] {
            variants.insert(
                format!("facing=north,pointing={pointing}"),
                serde_json::json!({"model": "create:block/mechanical_crafter/block"}),
            );
        }
        overlay.insert(
            "assets/create/blockstates/mechanical_crafter.json".into(),
            serde_json::to_vec(&serde_json::json!({"variants": variants})).unwrap(),
        );
        overlay.insert(
            "assets/create/models/block/mechanical_crafter/block.json".into(),
            br#"{"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"north":{"texture":"create:block/brass_casing"}}}]}"#.to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/mechanical_crafter/arrow.json".into(),
            br#"{"elements":[{"from":[-1,12,5],"to":[0,16,11],"faces":{"west":{"texture":"create:block/crafter_thingies"}}}]}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let center_of_arrow = |pointing: &str| {
            let m = resolve_block_model(
                &src,
                &format!("create:mechanical_crafter[facing=north,pointing={pointing}]"),
                None,
            )
            .unwrap();
            assert_eq!(m.cuboids.len(), 2);
            let a = &m.cuboids[1];
            [
                (a.from[0] + a.to[0]) * 0.5,
                (a.from[1] + a.to[1]) * 0.5,
                (a.from[2] + a.to[2]) * 0.5,
            ]
        };
        let up = center_of_arrow("up");
        let down = center_of_arrow("down");
        let left = center_of_arrow("left");
        let right = center_of_arrow("right");
        assert!(up[1] > 0.7 && down[1] < 0.3);
        // Matches Pointing.getCombinedDirection(NORTH): LEFT -> -X (west), RIGHT -> +X (east).
        assert!(left[0] < 0.3 && right[0] > 0.7);
        assert!(up[2] < 0.0 && down[2] < 0.0 && left[2] < 0.0 && right[2] < 0.0);
    }

    #[test]
    fn gearbox_attaches_four_half_shafts_perpendicular_to_axis() {
        let mut overlay = HashMap::new();
        overlay.insert(
            "assets/create/blockstates/gearbox.json".into(),
            br#"{"variants":{"axis=x":{"model":"create:block/gearbox/block_x"},"axis=y":{"model":"create:block/gearbox/block"},"axis=z":{"model":"create:block/gearbox/block_z"}}}"#.to_vec(),
        );
        for name in ["block", "block_x", "block_z"] {
            overlay.insert(
                format!("assets/create/models/block/gearbox/{name}.json"),
                br#"{"textures":{"andesite_casing":"create:block/andesite_casing"},"loader":"neoforge:obj","model":"create:models/block/gearbox/casing.obj"}"#.to_vec(),
            );
        }
        overlay.insert(
            "assets/create/models/block/gearbox/casing.obj".into(),
            b"mtllib casing.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl andesite_casing\nf 1/1 2/2 3/3\n".to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/gearbox/casing.mtl".into(),
            b"newmtl andesite_casing\nmap_Kd #andesite_casing\n".to_vec(),
        );
        overlay.insert(
            "assets/create/models/block/shaft_half.json".into(),
            br#"{"elements":[{"from":[6,6,8],"to":[10,10,16],"faces":{"south":{"texture":"create:block/axis_top"}}}]}"#.to_vec(),
        );
        let src = LayeredAssetSource::from_overlay_map(overlay, None);
        let has_axis = |axis: &str, pred: fn(&ResolvedCuboid) -> bool| {
            let m = resolve_block_model(&src, &format!("create:gearbox[axis={axis}]"), None).unwrap();
            assert!(!m.triangles.is_empty(), "gearbox axis={axis} should keep OBJ casing");
            assert_eq!(m.cuboids.len(), 4, "gearbox axis={axis} should attach 4 half-shafts");
            m.cuboids.iter().filter(|c| pred(c)).count()
        };
        assert_eq!(has_axis("y", |c| (c.from[1] - 0.375).abs() < 1e-4 && (c.to[1] - 0.625).abs() < 1e-4), 4);
        assert_eq!(has_axis("x", |c| (c.from[0] - 0.375).abs() < 1e-4 && (c.to[0] - 0.625).abs() < 1e-4), 4);
        assert_eq!(has_axis("z", |c| (c.from[2] - 0.375).abs() < 1e-4 && (c.to[2] - 0.625).abs() < 1e-4), 4);
    }
}
