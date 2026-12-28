//! Offline dev export: block_lab MANIFEST VANILLA_DIR PACK MODS_DIR OUTPUT [OVERLAYS_DIR]
use hoshisora_protocol::BlockAppearanceManifest;
use polymer_assets::AssetRegistry;
use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufWriter, Write},
    path::PathBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [manifest, vanilla, pack, mods, output, overlays @ ..] = paths.as_slice() else {
        return Err("expected MANIFEST VANILLA_DIR PACK MODS_DIR OUTPUT [OVERLAYS_DIR]".into());
    };
    let mut manifest: BlockAppearanceManifest = serde_json::from_slice(&fs::read(manifest)?)?;
    manifest
        .blocks
        .retain(|key, _| !key.starts_with("minecraft:"));
    let mut registry = AssetRegistry::build_with_sources(
        Some(vanilla),
        Some(pack),
        Some(mods),
        overlays,
        Some(&manifest),
    )?;
    let report = registry.build_report();
    let counts = (
        report.missing_textures.len(),
        report.synthesized_particle_cubes.len(),
        report.fallback_stone_blocks.len(),
        report.placeholder_blocks.len(),
        report.obj_triangle_blocks,
    );
    let report_json = serde_json::to_vec_pretty(report)?;
    registry.release_build_buffers();
    fs::create_dir_all(output)?;
    let mut catalog = BTreeMap::<_, Vec<_>>::new();
    let mut offsets = BTreeMap::new();
    let mut models = BufWriter::new(fs::File::create(output.join("models.dat"))?);
    let mut offset = 0;
    for state in manifest.blocks.keys() {
        let (name, properties) = state.split_once('[').unwrap_or((state, ""));
        let id = if name == "universal_graves:temp_block" {
            hoshisora_protocol::AIR_MODEL_ID
        } else {
            registry.lookup_id(state)
        };
        let status = if id == 0 {
            "hidden"
        } else if registry.is_fallback_model(id) {
            "missing"
        } else {
            "model"
        };
        catalog
            .entry(name)
            .or_default()
            .push((properties.trim_end_matches(']'), id, status));
        if let std::collections::btree_map::Entry::Vacant(entry) = offsets.entry(id) {
            let data = serde_json::to_vec(&registry.models().models[usize::from(id)])?;
            models.write_all(&data)?;
            entry.insert((offset, offset + data.len()));
            offset += data.len();
        }
    }
    models.flush()?;
    assert_eq!(
        catalog.values().map(Vec::len).sum::<usize>(),
        manifest.blocks.len()
    );
    fs::write(output.join("asset-audit-report.json"), report_json)?;
    fs::write(output.join("atlas.webp"), registry.atlas_webp())?;
    fs::write(output.join("catalog.json"), serde_json::to_vec(&catalog)?)?;
    fs::write(output.join("offsets.json"), serde_json::to_vec(&offsets)?)?;
    println!(
        "{} blocks, {} states, {} distinct models, {} missing textures, {} particle cubes, {} stone fallbacks, {} placeholders, {} OBJ blocks",
        catalog.len(),
        manifest.blocks.len(),
        offsets.len(),
        counts.0,
        counts.1,
        counts.2,
        counts.3,
        counts.4
    );
    Ok(())
}
