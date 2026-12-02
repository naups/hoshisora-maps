use crate::pack::{LayeredAssetSource, normalize_namespaced_id, resolve_asset_path};
use hoshisora_protocol::{BlockAppearanceEntry, TintKind, VisualKind};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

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
    pub tint: bool,
    pub cull_face: u8,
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

    let mut cuboids = Vec::new();

    // 1. Direct blockstate JSON (vanilla or Polymer pack override like farmersdelight:stove or minecraft:note_block)
    let bs_path = resolve_asset_path("blockstates", block_id, "json");
    if let Some(bs_json) = source.read_json(&bs_path) {
        apply_blockstate_json(source, &bs_json, &props, &mut cuboids);
    }
    if cuboids.is_empty()
        && let Some(vanilla_json) = source.read_vanilla_json(&bs_path)
    {
        apply_blockstate_json(source, &vanilla_json, &props, &mut cuboids);
    }

    // 2. Manifest explicit model_id (supports PolymerBlock & DisplayEntity item wrappers)
    if cuboids.is_empty()
        && let Some(entry) = manifest_entry
        && let Some(model_ref) = entry.model_id.as_deref()
    {
        resolve_model_or_item_ref(source, model_ref, &props, &mut cuboids);
    }

    // 3. Polymer item-model wrappers (`assets/<ns>/items/-/block/<name>.json`, `assets/<ns>/items/<name>.json`)
    if cuboids.is_empty() {
        let (ns, path) = split_ns(block_id);
        let item_candidates = [
            format!("assets/{ns}/items/-/block/{path}.json"),
            format!("assets/{ns}/items/{path}.json"),
        ];
        for cand in item_candidates {
            if let Some(item_json) = source.read_json(&cand)
                && let Some(refs) = extract_item_model_refs(&item_json, &props)
            {
                for r in refs {
                    resolve_model_chain(source, &r, 0, 0, &mut cuboids);
                }
                if !cuboids.is_empty() {
                    break;
                }
            }
        }
    }

    // 4. Direct model fallback (`assets/<ns>/models/block/<name>.json` or `models/item/<name>.json`)
    if cuboids.is_empty() {
        let (ns, path) = split_ns(block_id);
        for direct in [format!("{ns}:block/{path}"), format!("{ns}:item/{path}")] {
            if source.contains(&resolve_asset_path("models", &direct, "json")) {
                resolve_model_chain(source, &direct, 0, 0, &mut cuboids);
                if !cuboids.is_empty() {
                    break;
                }
            }
        }
    }

    // 5. Manifest explicit `textures` map fallback
    if cuboids.is_empty()
        && let Some(entry) = manifest_entry
        && !entry.textures.is_empty()
    {
        let tex_map: HashMap<String, String> = entry
            .textures
            .iter()
            .map(|(k, v)| (k.clone(), normalize_namespaced_id(v)))
            .collect();
        cuboids.extend(synthesize_cube_from_textures(&tex_map, false));
    }

    // 6. Manifest `client_blockstate` fallback (e.g., Polymer blocks mapped to note_block/vanilla state)
    if cuboids.is_empty()
        && let Some(entry) = manifest_entry
        && let Some(client_bs) = entry.client_blockstate.as_deref()
        && entry.visual_kind != VisualKind::DisplayEntity
        && let Some(resolved) = resolve_block_model_inner(source, client_bs, None, visited_states)
    {
        cuboids = resolved.cuboids;
    }

    // 7. Built-in vanilla fallback geometry when vanilla cache is absent
    if cuboids.is_empty()
        && let Some(builtin) = builtin_block_model(block_id, &props)
    {
        return Some(builtin);
    }

    if cuboids.is_empty() {
        return None;
    }

    Some(finalize_resolved_model(
        cuboids,
        block_id,
        manifest_entry.map(|e| e.tint),
    ))
}

fn resolve_model_or_item_ref(
    source: &LayeredAssetSource,
    model_ref: &str,
    props: &BTreeMap<String, String>,
    out: &mut Vec<ResolvedCuboid>,
) {
    let model_json_path = resolve_asset_path("models", model_ref, "json");
    if source.contains(&model_json_path) {
        resolve_model_chain(source, model_ref, 0, 0, out);
        return;
    }

    let normalized = normalize_namespaced_id(model_ref);
    let (ns, path) = split_ns(&normalized);
    let item_candidates = [
        format!("assets/{ns}/items/{path}.json"),
        format!("assets/{ns}/items/-/block/{path}.json"),
    ];
    for cand in item_candidates {
        if let Some(item_json) = source.read_json(&cand)
            && let Some(refs) = extract_item_model_refs(&item_json, props)
        {
            for r in refs {
                resolve_model_chain(source, &r, 0, 0, out);
            }
            if !out.is_empty() {
                return;
            }
        }
    }

    // Even if JSON wasn't on disk, try model_chain in case `model_ref` is a built-in template
    resolve_model_chain(source, model_ref, 0, 0, out);
}

fn apply_blockstate_json(
    source: &LayeredAssetSource,
    bs_json: &Value,
    props: &BTreeMap<String, String>,
    cuboids: &mut Vec<ResolvedCuboid>,
) {
    for apply in select_blockstate_applies(bs_json, props) {
        resolve_model_chain(source, &apply.model, apply.rot_x, apply.rot_y, cuboids);
    }
}

fn finalize_resolved_model(
    mut cuboids: Vec<ResolvedCuboid>,
    block_id: &str,
    manifest_tint: Option<TintKind>,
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
    }

    ResolvedModel {
        cuboids,
        top_texture,
        primary_texture,
        tint_hint,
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

fn extract_item_model_refs(item_json: &Value, props: &BTreeMap<String, String>) -> Option<Vec<String>> {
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

fn resolve_model_chain(
    source: &LayeredAssetSource,
    model_id: &str,
    rot_x: i32,
    rot_y: i32,
    out: &mut Vec<ResolvedCuboid>,
) {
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

    // Merge textures from root-most parent to child
    let mut textures: HashMap<String, String> = HashMap::new();
    for (id, maybe_json) in chain.iter().rev() {
        if let Some(json) = maybe_json {
            if let Some(tex_obj) = json.get("textures").and_then(Value::as_object) {
                for (k, v) in tex_obj {
                    if let Some(s) = v.as_str() {
                        textures.insert(k.clone(), s.to_string());
                    }
                }
            }
        } else if let Some(defaults) = builtin_template_default_textures(id) {
            for (k, v) in defaults {
                textures
                    .entry((*k).to_string())
                    .or_insert_with(|| (*v).to_string());
            }
        }
    }

    // Find closest elements array (or built-in parent geometry)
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

    // Handle `builtin/generated` / `item/generated` (`layer0`) or texture-only block models
    if !saw_explicit_elements && cuboids.is_empty() && !textures.is_empty() {
        let is_generated = chain
            .iter()
            .any(|(id, _)| id.ends_with("/generated") || id == "minecraft:builtin/generated");
        if is_generated {
            if let Some(tex) = resolve_texture_ref("#layer0", &textures) {
                cuboids.push(make_flat_item_cuboid(&tex));
            }
        } else {
            cuboids = synthesize_cube_from_textures(&textures, false);
        }
    }

    for mut c in cuboids {
        if rot_x != 0 || rot_y != 0 {
            apply_blockstate_rotation(&mut c, rot_x, rot_y);
        }
        out.push(c);
    }
}

fn parse_element(el: &Value, textures: &HashMap<String, String>) -> Option<ResolvedCuboid> {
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
        let Some(tex_id) = resolve_texture_ref(tex_raw, textures) else {
            continue;
        };
        let uv = face_val
            .get("uv")
            .and_then(parse_vec4)
            .unwrap_or_else(|| default_face_uv(idx, from, to));
        let tint = face_val.get("tintindex").and_then(Value::as_i64).is_some_and(|i| i >= 0);
        let cull_face = face_val
            .get("cullface")
            .and_then(Value::as_str)
            .and_then(face_name_to_index)
            .unwrap_or(CULL_NONE);

        faces[idx] = Some(ResolvedFace {
            tex_id,
            uv,
            tint,
            cull_face,
        });
        any_face = true;
    }

    if !any_face {
        return None;
    }

    let (rot_axis, rot_angle, rot_origin) = parse_element_rotation(el.get("rotation"));

    Some(ResolvedCuboid {
        from: [from[0] / 16.0, from[1] / 16.0, from[2] / 16.0],
        to: [to[0] / 16.0, to[1] / 16.0, to[2] / 16.0],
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

fn resolve_texture_ref(raw: &str, textures: &HashMap<String, String>) -> Option<String> {
    let mut cur = raw.trim();
    for _ in 0..MAX_PARENT_DEPTH {
        if let Some(var) = cur.strip_prefix('#') {
            cur = textures.get(var)?.trim();
        } else {
            return Some(normalize_namespaced_id(cur));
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
}

fn rotate_cuboid_x90(c: &mut ResolvedCuboid) {
    // Verified against bamboo_basket.json: x=90 maps +Y (up) -> -Z (north) -> -Y (down) -> +Z (south)
    let rot_pt = |p: [f32; 3]| -> [f32; 3] {
        [p[0], 0.5 + (p[2] - 0.5), 0.5 - (p[1] - 0.5)]
    };
    let p0 = rot_pt(c.from);
    let p1 = rot_pt(c.to);
    for i in 0..3 {
        c.from[i] = p0[i].min(p1[i]);
        c.to[i] = p0[i].max(p1[i]);
    }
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
    let rot_pt = |p: [f32; 3]| -> [f32; 3] {
        [0.5 - (p[2] - 0.5), p[1], 0.5 + (p[0] - 0.5)]
    };
    let p0 = rot_pt(c.from);
    let p1 = rot_pt(c.to);
    for i in 0..3 {
        c.from[i] = p0[i].min(p1[i]);
        c.to[i] = p0[i].max(p1[i]);
    }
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
    )
}

pub(crate) fn is_water_texture(tex_id: &str) -> bool {
    let norm = normalize_namespaced_id(tex_id);
    let path = norm.split_once(':').map_or(norm.as_str(), |(_, p)| p);
    let key = path.rsplit('/').next().unwrap_or(path);
    matches!(key, "water" | "water_still" | "water_flow" | "water_overlay")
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

pub(crate) fn is_water_fluid_block(
    block_id: &str,
    tint: TintKind,
    uses_water_tex: bool,
) -> bool {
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
    textures: &HashMap<String, String>,
) -> Option<Vec<ResolvedCuboid>> {
    let pick = |keys: &[&str]| -> Option<String> {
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
            let tex = pick(&["all", "texture", "pattern", "particle"])?;
            let tinted = parent_id == "minecraft:block/leaves";
            Some(vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&tex, &tex, &tex, &tex, &tex, &tex],
                tinted,
                true,
            )])
        }
        "minecraft:block/cube_column" | "minecraft:block/cube_column_horizontal" => {
            let end = pick(&["end", "top", "side"])?;
            let side = pick(&["side", "end"])?;
            let mut c = make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&end, &end, &side, &side, &side, &side],
                false,
                true,
            );
            if parent_id == "minecraft:block/cube_column_horizontal" {
                apply_blockstate_rotation(&mut c, 90, 0);
            }
            Some(vec![c])
        }
        "minecraft:block/cube_bottom_top" => {
            let bottom = pick(&["bottom", "side"])?;
            let top = pick(&["top", "side"])?;
            let side = pick(&["side", "top"])?;
            Some(vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&bottom, &top, &side, &side, &side, &side],
                false,
                true,
            )])
        }
        "minecraft:block/orientable" => {
            let top = pick(&["top", "side"])?;
            let front = pick(&["front", "side"])?;
            let side = pick(&["side", "front"])?;
            Some(vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&top, &top, &front, &side, &side, &side],
                false,
                true,
            )])
        }
        "minecraft:block/orientable_with_bottom" => {
            let bottom = pick(&["bottom", "side"])?;
            let top = pick(&["top", "side"])?;
            let front = pick(&["front", "side"])?;
            let side = pick(&["side", "front"])?;
            Some(vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&bottom, &top, &front, &side, &side, &side],
                false,
                true,
            )])
        }
        "minecraft:block/cube" | "minecraft:block/cube_directional" => {
            let down = pick(&["down", "bottom", "all"])?;
            let up = pick(&["up", "top", "all"])?;
            let north = pick(&["north", "front", "side", "all"])?;
            let south = pick(&["south", "side", "all"])?;
            let west = pick(&["west", "side", "all"])?;
            let east = pick(&["east", "side", "all"])?;
            Some(vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [&down, &up, &north, &south, &west, &east],
                false,
                true,
            )])
        }
        "minecraft:block/cross" | "minecraft:block/tinted_cross" => {
            let tex = pick(&["cross", "plant", "all"])?;
            let tinted = parent_id == "minecraft:block/tinted_cross";
            Some(make_cross_cuboids(&tex, tinted))
        }
        "minecraft:block/slab" | "minecraft:block/slab_top" => {
            let bottom = pick(&["bottom", "side"])?;
            let top = pick(&["top", "side"])?;
            let side = pick(&["side", "top"])?;
            let (y0, y1) = if parent_id.ends_with("_top") {
                (0.5, 1.0)
            } else {
                (0.0, 0.5)
            };
            Some(vec![make_box(
                [0.0, y0, 0.0],
                [1.0, y1, 1.0],
                [&bottom, &top, &side, &side, &side, &side],
                false,
                false,
            )])
        }
        "minecraft:block/stairs"
        | "minecraft:block/inner_stairs"
        | "minecraft:block/outer_stairs" => {
            let bottom = pick(&["bottom", "side"])?;
            let top = pick(&["top", "side"])?;
            let side = pick(&["side", "top"])?;
            let mut out = vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 0.5, 1.0],
                [&bottom, &top, &side, &side, &side, &side],
                false,
                false,
            )];
            let upper_to = if parent_id.ends_with("outer_stairs") {
                [1.0, 1.0, 0.5]
            } else {
                [1.0, 1.0, 1.0]
            };
            out.push(make_box(
                [0.5, 0.5, 0.0],
                upper_to,
                [&bottom, &top, &side, &side, &side, &side],
                false,
                false,
            ));
            if parent_id.ends_with("inner_stairs") {
                out.push(make_box(
                    [0.0, 0.5, 0.5],
                    [0.5, 1.0, 1.0],
                    [&bottom, &top, &side, &side, &side, &side],
                    false,
                    false,
                ));
            }
            Some(out)
        }
        "minecraft:block/fence_post" | "minecraft:block/wall_post" => {
            let tex = pick(&["texture", "wall", "all"])?;
            let r = if parent_id.ends_with("wall_post") {
                0.25
            } else {
                0.125
            };
            Some(vec![make_box(
                [0.5 - r, 0.0, 0.5 - r],
                [0.5 + r, 1.0, 0.5 + r],
                [&tex, &tex, &tex, &tex, &tex, &tex],
                false,
                false,
            )])
        }
        _ => None,
    }
}

fn synthesize_cube_from_textures(
    textures: &HashMap<String, String>,
    tinted: bool,
) -> Vec<ResolvedCuboid> {
    let fallback = textures
        .get("all")
        .or_else(|| textures.get("top"))
        .or_else(|| textures.get("side"))
        .or_else(|| textures.get("0"))
        .or_else(|| textures.get("particle"))
        .or_else(|| textures.values().next())
        .and_then(|v| resolve_texture_ref(v, textures));
    let Some(fb) = fallback else {
        return Vec::new();
    };
    let get = |keys: &[&str]| -> String {
        for k in keys {
            if let Some(v) = textures.get(*k)
                && let Some(r) = resolve_texture_ref(v, textures)
            {
                return r;
            }
        }
        fb.clone()
    };
    let down = get(&["down", "bottom", "end", "all"]);
    let up = get(&["up", "top", "end", "all"]);
    let north = get(&["north", "front", "side", "all"]);
    let south = get(&["south", "side", "all"]);
    let west = get(&["west", "side", "all"]);
    let east = get(&["east", "side", "all"]);
    vec![make_box(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [&down, &up, &north, &south, &west, &east],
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
    let raw_from = [from[0] * 16.0, from[1] * 16.0, from[2] * 16.0];
    let raw_to = [to[0] * 16.0, to[1] * 16.0, to[2] * 16.0];
    let faces = std::array::from_fn(|i| {
        Some(ResolvedFace {
            tex_id: tex_ids[i].to_string(),
            uv: default_face_uv(i, raw_from, raw_to),
            tint,
            cull_face: if cull { i as u8 } else { CULL_NONE },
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

fn make_cross_cuboids(tex_id: &str, tint: bool) -> Vec<ResolvedCuboid> {
    let f = |tex: &str| ResolvedFace {
        tex_id: tex.to_string(),
        uv: [0.0, 0.0, 16.0, 16.0],
        tint,
        cull_face: CULL_NONE,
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

fn make_flat_item_cuboid(tex_id: &str) -> ResolvedCuboid {
    make_box(
        [0.0, 0.0, 0.46875],
        [1.0, 1.0, 0.53125],
        [tex_id; 6],
        false,
        false,
    )
}

fn builtin_block_model(
    block_id: &str,
    props: &BTreeMap<String, String>,
) -> Option<ResolvedModel> {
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
        | "birch_sapling" | "cobweb" | "dead_bush" | "sweet_berry_bush" => {
            make_cross_cuboids(&tex, tint != TintKind::None)
        }
        "water" | "flowing_water" | "bubble_column" => {
            let water = "minecraft:block/water_still";
            vec![make_box(
                [0.0, 0.0, 0.0],
                [1.0, 0.875, 1.0],
                [water; 6],
                true,
                false,
            )]
        }
        "lava" | "flowing_lava" => {
            let lava = "minecraft:block/lava_still";
            vec![make_box([0.0, 0.0, 0.0], [1.0, 0.875, 1.0], [lava; 6], false, false)]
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
            vec![make_box([0.0, y0, 0.0], [1.0, y1, 1.0], [&t; 6], false, y1 - y0 >= 1.0)]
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

    Some(finalize_resolved_model(cuboids, block_id, None))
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
                | "ice"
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
        assert_eq!(
            east.top_texture.as_deref(),
            Some("demo:block/stove_top_on")
        );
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
        for key in ["minecraft:kelp[age=3]", "minecraft:kelp", "minecraft:kelp[age=25]"] {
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
            visual_kind: VisualKind::Vanilla,
            client_blockstate: None,
            model_id: Some("demo:block/pool".into()),
            textures: BTreeMap::new(),
            tint: TintKind::Water,
            light_emission: 0,
            opaque: true,
            waterlogged: true,
        };
        let pool = resolve_block_model(&src, "demo:pool", Some(&manifest_water)).unwrap();
        assert_eq!(pool.tint_hint, TintKind::Water);
        for c in &pool.cuboids {
            for face in c.faces.iter().flatten() {
                assert!(face.tint, "TintKind::Water face should force tint=true");
            }
        }
    }
}
