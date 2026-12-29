use clap::{Parser, Subcommand};
use hoshisora_cli::live_ingest::{LiveStateInner, spawn_uds_listener};
use hoshisora_cli::proxy_gen::{ProxyOptions, ProxyTarget, generate_proxy_config};
use hoshisora_cli::server::{AppState, build_router};
use hoshisora_protocol::{AppConfig, BlockAppearanceManifest, DimensionId};
use polymer_assets::{AssetRegistry, ensure_vanilla_assets};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tile_engine::{RenderOptions, db_path_for_dimension, render_dimension};
use tokio::time::MissedTickBehavior;
use tracing_subscriber::EnvFilter;

type DynError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Parser)]
#[command(
    name = "hoshisora-maps",
    version,
    about = "Hoshisora Maps 2D/3D Minecraft map daemon and CLI"
)]
struct Cli {
    /// Path to TOML configuration file (falls back to defaults if config.toml is absent)
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Download/cache configured Minecraft vanilla assets and build atlas.webp & models.bin
    SetupAssets,
    /// Render 2D map tiles for configured dimensions
    Render {
        /// Re-render all regions ignoring stored timestamps
        #[arg(long)]
        full: bool,
        /// Render only a single dimension (e.g. overworld, minecraft:the_nether)
        #[arg(long)]
        dim: Option<String>,
        /// Render only a single region (rx,rz)
        #[arg(
            long,
            allow_hyphen_values = true,
            value_parser = parse_region_coords,
            value_name = "RX,RZ"
        )]
        region: Option<(i32, i32)>,
        /// Render only regions in an inclusive range (rx1..rx2,rz1..rz2)
        #[arg(
            long,
            allow_hyphen_values = true,
            conflicts_with = "region",
            value_parser = parse_region_range,
            value_name = "RX1..RX2,RZ1..RZ2"
        )]
        region_range: Option<(i32, i32, i32, i32)>,
    },
    /// Start the HTTP/WS/SSE server, UDS live listener, and periodic incremental renderer
    Serve,
    /// Generate reverse proxy or WAF configuration for Caddy, Nginx, or SafeLine
    ProxyConfig {
        #[arg(long, value_enum)]
        target: ProxyTarget,
        #[arg(long)]
        domain: String,
        #[arg(long, default_value_t = 8125)]
        port: u16,
        #[arg(long)]
        waf_port: Option<u16>,
        #[arg(long, default_value = "/")]
        base_path: String,
        #[arg(long)]
        safeline: bool,
    },
    /// Inspect world directories, asset caches, tile DBs, live socket, and available RAM
    Doctor,
    /// Inspect raw blockstates around a world coordinate and their resolved model status
    InspectCoord {
        dim: String,
        #[arg(allow_hyphen_values = true)]
        x: i32,
        #[arg(allow_hyphen_values = true)]
        y: i32,
        #[arg(allow_hyphen_values = true)]
        z: i32,
        #[arg(long, default_value_t = 2)]
        radius: i32,
    },
}

#[tokio::main]
async fn main() -> Result<(), DynError> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    if let Commands::ProxyConfig {
        target,
        domain,
        port,
        waf_port,
        base_path,
        safeline,
    } = cli.command
    {
        let out = generate_proxy_config(&ProxyOptions {
            target,
            domain,
            port,
            waf_port,
            base_path,
            safeline_zone1: safeline,
        });
        print!("{out}");
        return Ok(());
    }

    let cfg = load_config(cli.config.as_deref())?;

    match cli.command {
        Commands::SetupAssets => cmd_setup_assets(&cfg).await,
        Commands::Render {
            full,
            dim,
            region,
            region_range,
        } => cmd_render(&cfg, full, dim, region, region_range).await,
        Commands::Serve => cmd_serve(cfg).await,
        Commands::Doctor => {
            cmd_doctor(&cfg);
            Ok(())
        }
        Commands::InspectCoord {
            dim,
            x,
            y,
            z,
            radius,
        } => cmd_inspect_coord(&cfg, &dim, x, y, z, radius),
        Commands::ProxyConfig { .. } => unreachable!(),
    }
}

fn load_config(explicit_path: Option<&Path>) -> Result<AppConfig, DynError> {
    let path = match explicit_path {
        Some(p) => p,
        None => {
            let default_path = Path::new("config.toml");
            if !default_path.is_file() {
                return Ok(AppConfig::from_toml_str("")?);
            }
            default_path
        }
    };
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
    let cfg = AppConfig::from_toml_str(&raw)
        .map_err(|e| format!("failed to parse config {}: {e}", path.display()))?;
    Ok(cfg)
}

fn build_asset_registry(cfg: &AppConfig, vanilla_override: Option<&Path>) -> Result<AssetRegistry, DynError> {
    let default_vanilla = cfg.server.assets_cache_dir.join(&cfg.minecraft.mc_version);
    let vanilla_dir = vanilla_override
        .map(Path::to_path_buf)
        .or_else(|| default_vanilla.join("assets").is_dir().then_some(default_vanilla));

    let pack_opt = cfg
        .minecraft
        .polymer_pack
        .is_file()
        .then_some(cfg.minecraft.polymer_pack.as_path());

    let mods_opt = cfg
        .minecraft
        .mods_dir
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty() && p.is_dir());

    let manifest: Option<BlockAppearanceManifest> = if cfg.minecraft.manifest_path.is_file() {
        let raw = std::fs::read_to_string(&cfg.minecraft.manifest_path).map_err(|e| {
            format!(
                "failed to read manifest {}: {e}",
                cfg.minecraft.manifest_path.display()
            )
        })?;
        Some(serde_json::from_str(&raw).map_err(|e| {
            format!(
                "failed to parse manifest {}: {e}",
                cfg.minecraft.manifest_path.display()
            )
        })?)
    } else {
        None
    };

    let mut registry = AssetRegistry::build_with_sources(
        vanilla_dir.as_deref(),
        pack_opt,
        mods_opt,
        &cfg.minecraft.extra_asset_dirs,
        manifest.as_ref(),
    )?;
    registry.release_build_buffers();
    Ok(registry)
}

async fn cmd_setup_assets(cfg: &AppConfig) -> Result<(), DynError> {
    let vanilla_dir =
        ensure_vanilla_assets(&cfg.server.assets_cache_dir, &cfg.minecraft.mc_version).await?;
    let cfg_clone = cfg.clone();
    let registry = tokio::task::spawn_blocking(move || {
        build_asset_registry(&cfg_clone, Some(&vanilla_dir))
    })
    .await??;

    let out_dir = cfg.server.data_dir.join("assets");
    tokio::fs::create_dir_all(&out_dir).await?;
    let atlas_path = out_dir.join("atlas.webp");
    let models_path = out_dir.join("models.bin");
    tokio::fs::write(&atlas_path, registry.atlas_webp()).await?;
    tokio::fs::write(&models_path, registry.models_bin()).await?;

    println!(
        "Assets ready (rev {}): {} models -> {} ({} B), {} ({} B)",
        registry.revision_hash(),
        registry.models().models.len(),
        atlas_path.display(),
        registry.atlas_webp().len(),
        models_path.display(),
        registry.models_bin().len(),
    );
    Ok(())
}

async fn cmd_render(
    cfg: &AppConfig,
    full: bool,
    dim_filter: Option<String>,
    region_filter: Option<(i32, i32)>,
    region_range: Option<(i32, i32, i32, i32)>,
) -> Result<(), DynError> {
    let cfg_clone = cfg.clone();
    let registry =
        Arc::new(tokio::task::spawn_blocking(move || build_asset_registry(&cfg_clone, None)).await??);

    let dims: Vec<DimensionId> = match dim_filter {
        Some(d) => vec![DimensionId::from_str_loose(&d)],
        None => cfg.minecraft.dimensions.clone(),
    };

    let opts = RenderOptions {
        worker_threads: cfg.render.worker_threads,
        full,
        region_filter,
        region_range,
    };

    for dim in dims {
        let world_dir = cfg.minecraft.world_dir.clone();
        let data_dir = cfg.server.data_dir.clone();
        let assets = Arc::clone(&registry);
        let hidden_zones = cfg.privacy.hidden_zones.clone();
        let opts_clone = opts.clone();
        let dim_clone = dim.clone();

        let stats = tokio::task::spawn_blocking(move || {
            render_dimension(
                &world_dir,
                &data_dir,
                &dim_clone,
                &assets,
                &hidden_zones,
                &opts_clone,
            )
        })
        .await??;

        println!(
            "{}: scanned={} rendered={} tiles_written={}",
            dim.as_id(),
            stats.regions_scanned,
            stats.regions_rendered,
            stats.tiles_written,
        );
    }
    Ok(())
}

async fn cmd_serve(cfg: AppConfig) -> Result<(), DynError> {
    let cfg_clone = cfg.clone();
    let assets =
        Arc::new(tokio::task::spawn_blocking(move || build_asset_registry(&cfg_clone, None)).await??);
    let live = LiveStateInner::new_shared();

    let uds_handle = if cfg.minecraft.live_socket.as_os_str().is_empty() {
        tracing::info!("live_socket disabled; running without companion mod");
        None
    } else {
        match spawn_uds_listener(cfg.minecraft.live_socket.clone(), Arc::clone(&live)) {
            Ok(h) => {
                tracing::info!(
                    "listening for live companion frames on {}",
                    cfg.minecraft.live_socket.display()
                );
                Some(h)
            }
            Err(e) => {
                tracing::warn!(
                    "failed to bind live UDS socket {}: {e}; live player updates disabled",
                    cfg.minecraft.live_socket.display()
                );
                None
            }
        }
    };

    let state = Arc::new(AppState::new(cfg.clone(), Arc::clone(&assets), live));

    let render_handle = if cfg.render.scan_interval_secs > 0 {
        let r_cfg = cfg.clone();
        let r_assets = Arc::clone(&assets);
        Some(tokio::spawn(async move {
            let mut ticker =
                tokio::time::interval(Duration::from_secs(r_cfg.render.scan_interval_secs));
            ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
            ticker.tick().await; // skip immediate tick at t=0
            loop {
                ticker.tick().await;
                let opts = RenderOptions {
                    worker_threads: r_cfg.render.worker_threads,
                    full: false,
                    region_filter: None,
                    region_range: None,
                };
                for dim in &r_cfg.minecraft.dimensions {
                    let world_dir = r_cfg.minecraft.world_dir.clone();
                    let data_dir = r_cfg.server.data_dir.clone();
                    let assets = Arc::clone(&r_assets);
                    let zones = r_cfg.privacy.hidden_zones.clone();
                    let opts_c = opts.clone();
                    let dim_c = dim.clone();
                    match tokio::task::spawn_blocking(move || {
                        render_dimension(&world_dir, &data_dir, &dim_c, &assets, &zones, &opts_c)
                    })
                    .await
                    {
                        Ok(Ok(stats)) if stats.regions_rendered > 0 => {
                            tracing::info!(
                                "incremental render {}: {} regions, {} tiles",
                                dim.as_id(),
                                stats.regions_rendered,
                                stats.tiles_written
                            );
                        }
                        Ok(Ok(_)) => {}
                        Ok(Err(e)) => {
                            tracing::warn!("incremental render {} failed: {e}", dim.as_id());
                        }
                        Err(e) => {
                            tracing::warn!("incremental render {} join error: {e}", dim.as_id());
                        }
                    }
                }
            }
        }))
    } else {
        None
    };

    let listener = tokio::net::TcpListener::bind(&cfg.server.bind).await?;
    let base_display = if state.base_path.is_empty() {
        "/"
    } else {
        state.base_path.as_str()
    };
    tracing::info!(
        "hoshisora-maps serving on http://{}{} (rev {})",
        cfg.server.bind,
        base_display,
        assets.revision_hash()
    );

    let router = build_router(Arc::clone(&state));
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        shutdown_signal().await;
        state.stop_live_streams();
    })
    .await?;

    if let Some(h) = render_handle {
        h.abort();
    }
    if let Some(h) = uds_handle {
        h.abort();
        let _ = std::fs::remove_file(&cfg.minecraft.live_socket);
    }

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

fn cmd_doctor(cfg: &AppConfig) {
    println!("Hoshisora Maps Doctor");
    println!(
        "  bind={} base_path={} mc_version={}",
        cfg.server.bind, cfg.server.base_path, cfg.minecraft.mc_version
    );
    print_path_check("world_dir", &cfg.minecraft.world_dir, true);

    for dim in &cfg.minecraft.dimensions {
        let rdir = dim.region_dir(&cfg.minecraft.world_dir);
        let count = mc_anvil::list_regions(&cfg.minecraft.world_dir, dim)
            .map(|v| v.len())
            .unwrap_or(0);
        let tag = if rdir.is_dir() { "OK" } else { "MISSING" };
        println!(
            "  [{tag}] region {} ({}): {count} .mca files",
            dim.as_id(),
            rdir.display()
        );
    }

    if cfg.minecraft.polymer_pack.as_os_str().is_empty() {
        println!("  [INFO] polymer_pack: disabled");
    } else {
        print_path_check("polymer_pack", &cfg.minecraft.polymer_pack, false);
    }

    match cfg.minecraft.mods_dir.as_deref() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            if dir.is_dir() {
                let jar_count = std::fs::read_dir(dir)
                    .map(|rd| {
                        rd.filter_map(Result::ok)
                            .filter(|e| {
                                e.path()
                                    .extension()
                                    .and_then(|ext| ext.to_str())
                                    .is_some_and(|ext| ext.eq_ignore_ascii_case("jar"))
                            })
                            .count()
                    })
                    .unwrap_or(0);
                println!("  [OK] mods_dir: {} ({jar_count} .jar files)", dir.display());
            } else {
                println!("  [WARN] mods_dir: {} (missing)", dir.display());
            }
        }
        _ => println!("  [INFO] mods_dir: disabled"),
    }
    if cfg.minecraft.extra_asset_dirs.is_empty() {
        println!("  [INFO] extra_asset_dirs: disabled");
    } else {
        for dir in &cfg.minecraft.extra_asset_dirs {
            let jar_count = std::fs::read_dir(dir)
                .map(|rd| {
                    rd.filter_map(Result::ok)
                        .filter(|e| {
                            e.path()
                                .extension()
                                .and_then(|ext| ext.to_str())
                                .is_some_and(|ext| ext.eq_ignore_ascii_case("jar"))
                        })
                        .count()
                })
                .unwrap_or(0);
            println!(
                "  [{}] extra_asset_dir: {} ({jar_count} .jar files)",
                if dir.is_dir() { "OK" } else { "WARN" },
                dir.display()
            );
        }
    }

    if cfg.minecraft.manifest_path.as_os_str().is_empty() {
        println!("  [INFO] manifest_path: disabled");
    } else if cfg.minecraft.manifest_path.is_file() {
        let detail = match std::fs::read_to_string(&cfg.minecraft.manifest_path)
            .ok()
            .and_then(|s| serde_json::from_str::<BlockAppearanceManifest>(&s).ok())
        {
            Some(m) => format!("{} blocks (mc {})", m.blocks.len(), m.mc_version),
            None => "invalid JSON".to_string(),
        };
        println!(
            "  [OK] manifest_path: {} ({detail})",
            cfg.minecraft.manifest_path.display()
        );
    } else {
        println!(
            "  [WARN] manifest_path: {} (missing)",
            cfg.minecraft.manifest_path.display()
        );
    }

    let mc_ver = &cfg.minecraft.mc_version;
    let vanilla_dir = cfg.server.assets_cache_dir.join(mc_ver);
    let vanilla_ok = vanilla_dir.join(".complete").is_file() || vanilla_dir.join("assets").is_dir();
    println!(
        "  [{}] assets-cache/{mc_ver}: {}",
        if vanilla_ok { "OK" } else { "WARN" },
        vanilla_dir.display()
    );

    print_path_check("data_dir", &cfg.server.data_dir, true);
    for dim in &cfg.minecraft.dimensions {
        let db = db_path_for_dimension(&cfg.server.data_dir, dim);
        if let Ok(meta) = std::fs::metadata(&db) {
            println!(
                "  [OK] tile db {}: {} ({:.2} MiB)",
                dim.slug(),
                db.display(),
                meta.len() as f64 / (1024.0 * 1024.0)
            );
        } else {
            println!("  [WARN] tile db {}: {} (not rendered yet)", dim.slug(), db.display());
        }
    }

    if cfg.minecraft.live_socket.as_os_str().is_empty() {
        println!("  [INFO] live_socket: disabled");
    } else {
        let sock_parent_ok = cfg
            .minecraft
            .live_socket
            .parent()
            .is_some_and(Path::is_dir);
        println!(
            "  [{}] live_socket parent: {} (socket exists: {})",
            if sock_parent_ok { "OK" } else { "WARN" },
            cfg.minecraft.live_socket.display(),
            cfg.minecraft.live_socket.exists()
        );
    }

    if let Some((avail_mib, total_mib)) = read_meminfo_mib() {
        println!("  [INFO] system memory: {avail_mib} MiB available / {total_mib} MiB total");
    } else {
        println!("  [WARN] /proc/meminfo unavailable");
    }
}

fn cmd_inspect_coord(
    cfg: &AppConfig,
    dim_str: &str,
    x: i32,
    y: i32,
    z: i32,
    radius: i32,
) -> Result<(), DynError> {
    let dim = DimensionId::from_str_loose(dim_str);
    let assets = build_asset_registry(cfg, None)?;
    let r = radius.clamp(0, 16);
    let region_dir = dim.region_dir(&cfg.minecraft.world_dir);
    let mut regions: std::collections::HashMap<(i32, i32), Option<mc_anvil::RegionFile>> =
        std::collections::HashMap::new();
    let mut chunks: std::collections::HashMap<(i32, i32), Option<mc_anvil::ChunkData>> =
        std::collections::HashMap::new();
    let mut counts: std::collections::BTreeMap<String, (usize, (i32, i32, i32))> =
        std::collections::BTreeMap::new();

    for wy in (y - r)..=(y + r) {
        for wz in (z - r)..=(z + r) {
            for wx in (x - r)..=(x + r) {
                let cx = wx.div_euclid(16);
                let cz = wz.div_euclid(16);
                let chunk = chunks.entry((cx, cz)).or_insert_with(|| {
                    let rx = cx.div_euclid(32);
                    let rz = cz.div_euclid(32);
                    let region = regions.entry((rx, rz)).or_insert_with(|| {
                        let path = region_dir.join(format!("r.{rx}.{rz}.mca"));
                        mc_anvil::RegionFile::open(&path).ok()
                    });
                    region
                        .as_ref()?
                        .read_chunk(cx.rem_euclid(32) as u8, cz.rem_euclid(32) as u8)
                        .ok()
                        .flatten()
                });
                let key = chunk
                    .as_ref()
                    .map(|c| {
                        let lx = wx.rem_euclid(16) as usize;
                        let lz = wz.rem_euclid(16) as usize;
                        let sy = wy.div_euclid(16) as i8;
                        let ly = wy.rem_euclid(16) as usize;
                        c.sections
                            .iter()
                            .find(|s| s.y == sy)
                            .and_then(|s| {
                                let idx = (ly << 8) | (lz << 4) | lx;
                                let pi = usize::from(*s.block_indices.get(idx)?);
                                s.block_palette.get(pi).map(mc_anvil::BlockStateRef::canonical_key)
                            })
                            .unwrap_or_else(|| "minecraft:air".to_string())
                    })
                    .unwrap_or_else(|| "UNLOADED".to_string());
                if wx == x && wy == y && wz == z {
                    let (id, status) = classify_block(&assets, &key);
                    println!("CENTER ({x},{y},{z}) [{dim}]: {key} -> modelId={id} ({status})", dim = dim.as_id());
                }
                if !matches!(key.as_str(), "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air") {
                    counts.entry(key).and_modify(|(n, _)| *n += 1).or_insert((1, (wx, wy, wz)));
                }
            }
        }
    }

    let mut rows: Vec<_> = counts.into_iter().collect();
    rows.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
    for (key, (count, sample)) in rows {
        let (id, status) = classify_block(&assets, &key);
        let lut = assets.lut_by_id(id);
        println!(
            "{count:4}x {key} -> id={id} status={status} opaque={} water={} e.g. ({},{},{})",
            lut.is_opaque, lut.is_water, sample.0, sample.1, sample.2
        );
    }
    Ok(())
}

fn classify_block(assets: &AssetRegistry, key: &str) -> (u16, &'static str) {
    if key == "UNLOADED" {
        return (0, "unloaded");
    }
    let id = assets.lookup_id(key);
    let status = if id == hoshisora_protocol::AIR_MODEL_ID {
        "hidden"
    } else if id == 1 {
        "fallback_stone"
    } else if assets.is_fallback_model(id) {
        "placeholder"
    } else {
        "model"
    };
    (id, status)
}

fn print_path_check(label: &str, path: &Path, expect_dir: bool) {
    let ok = if expect_dir {
        path.is_dir()
    } else {
        path.is_file()
    };
    let size_note = if !expect_dir && ok {
        std::fs::metadata(path)
            .map(|m| format!(" ({:.2} MiB)", m.len() as f64 / (1024.0 * 1024.0)))
            .unwrap_or_default()
    } else {
        String::new()
    };
    println!(
        "  [{}] {label}: {}{size_note}",
        if ok { "OK" } else { "WARN" },
        path.display()
    );
}

fn read_meminfo_mib() -> Option<(u64, u64)> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail_kb = None;
    let mut total_kb = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        }
    }
    Some((avail_kb? / 1024, total_kb.unwrap_or(0) / 1024))
}

fn parse_region_coords(s: &str) -> Result<(i32, i32), String> {
    let (x, z) = s
        .split_once(',')
        .ok_or_else(|| format!("expected rx,rz (e.g. 0,0 or -1,2), got '{s}'"))?;
    let rx = x
        .trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid rx '{x}': {e}"))?;
    let rz = z
        .trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid rz '{z}': {e}"))?;
    Ok((rx, rz))
}

fn parse_axis_range(raw: &str, axis: &str) -> Result<(i32, i32), String> {
    let s = raw.trim();
    let (lo_s, hi_s) = s
        .split_once("..=")
        .or_else(|| s.split_once(".."))
        .ok_or_else(|| format!("expected {axis} range a..b or a..=b, got '{raw}'"))?;
    let min = lo_s
        .trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid {axis} min '{lo_s}': {e}"))?;
    let max = hi_s
        .trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid {axis} max '{hi_s}': {e}"))?;
    if min > max {
        return Err(format!("invalid {axis} range: min ({min}) > max ({max})"));
    }
    Ok((min, max))
}

fn parse_region_range(raw: &str) -> Result<(i32, i32, i32, i32), String> {
    let (rx_raw, rz_raw) = raw.split_once(',').ok_or_else(|| {
        format!("expected rx1..rx2,rz1..rz2 (e.g. -8..7,-8..7), got '{raw}'")
    })?;
    let (rx_min, rx_max) = parse_axis_range(rx_raw, "rx")?;
    let (rz_min, rz_max) = parse_axis_range(rz_raw, "rz")?;
    Ok((rx_min, rx_max, rz_min, rz_max))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_positive_and_negative_region_coords() {
        assert_eq!(parse_region_coords("0,0").unwrap(), (0, 0));
        assert_eq!(parse_region_coords("-12, 34").unwrap(), (-12, 34));
        assert!(parse_region_coords("12").is_err());
        assert!(parse_region_coords("a,1").is_err());
    }

    #[test]
    fn parses_region_range_inclusive_and_rejects_invalid() {
        assert_eq!(parse_region_range("0..3,1..4").unwrap(), (0, 3, 1, 4));
        assert_eq!(parse_region_range("-8..7,-8..7").unwrap(), (-8, 7, -8, 7));
        assert_eq!(parse_region_range("-2..=1, 0..=0").unwrap(), (-2, 1, 0, 0));
        assert_eq!(parse_region_range("-10..-2, -4..4").unwrap(), (-10, -2, -4, 4));

        // Inverted bounds (min > max)
        assert!(parse_region_range("5..1,0..1").is_err());
        assert!(parse_region_range("0..1,5..1").is_err());
        assert!(parse_region_range("-1..-5,0..1").is_err());
        assert!(parse_region_range("2..=1,0..0").is_err());

        // Malformed strings
        for bad in [
            "",
            "0..1",
            "0,1",
            "..1,0..1",
            "0..,0..1",
            "0...1,0..1",
            "0..==1,0..1",
            "a..1,0..1",
            "0..1,2..3,4..5",
            "0..1..2,0..1",
        ] {
            assert!(parse_region_range(bad).is_err(), "expected error for '{bad}'");
        }
    }

    #[test]
    fn cli_parses_region_range_and_rejects_region_conflict() {
        let parsed = Cli::try_parse_from([
            "hoshisora-maps",
            "render",
            "--region-range",
            "-8..7,-8..7",
        ])
        .unwrap();
        match parsed.command {
            Commands::Render {
                region,
                region_range,
                ..
            } => {
                assert_eq!(region, None);
                assert_eq!(region_range, Some((-8, 7, -8, 7)));
            }
            _ => panic!("expected Render subcommand"),
        }

        assert!(
            Cli::try_parse_from([
                "hoshisora-maps",
                "render",
                "--region",
                "0,0",
                "--region-range",
                "0..1,0..1",
            ])
            .is_err()
        );
    }

    #[test]
    fn explicit_missing_config_fails_while_absent_default_succeeds() {
        let missing = Path::new("/tmp/hoshisora_definitely_missing_config_12345.toml");
        assert!(load_config(Some(missing)).is_err());
        let cfg = load_config(None).unwrap();
        assert_eq!(cfg.server.bind, "127.0.0.1:8125");
    }

    #[test]
    fn cli_parses_inspect_coord_with_negative_values() {
        let parsed = Cli::try_parse_from([
            "hoshisora-maps",
            "inspect-coord",
            "overworld",
            "-175",
            "71",
            "-764",
            "--radius",
            "4",
        ])
        .unwrap();
        match parsed.command {
            Commands::InspectCoord {
                dim,
                x,
                y,
                z,
                radius,
            } => {
                assert_eq!(dim, "overworld");
                assert_eq!((x, y, z, radius), (-175, 71, -764, 4));
            }
            _ => panic!("expected InspectCoord subcommand"),
        }
    }
}
