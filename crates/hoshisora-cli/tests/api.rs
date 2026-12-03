use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use hoshisora_cli::live_ingest::LiveStateInner;
use hoshisora_cli::server::{AppState, build_router};
use hoshisora_protocol::{
    AppConfig, CompanionFrame, DimensionId, LodSection, MapMetaResponse, PublicMarker, SpawnPos,
    WorldBorderInfo,
};
use image::{Rgba, RgbaImage};
use polymer_assets::AssetRegistry;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tile_engine::{
    LAYER_DAY, TileRecord, TileStore, db_path_for_dimension, encode_webp_lossless,
};
use tower::ServiceExt;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hoshisora_cli_api_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn setup_test_config(root: &std::path::Path, base_path: &str) -> AppConfig {
    let world_dir = root.join("world");
    let data_dir = root.join("data");
    let web_dir = root.join("web");
    std::fs::create_dir_all(&world_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(web_dir.join("styles")).unwrap();
    std::fs::create_dir_all(web_dir.join("wasm")).unwrap();

    std::fs::write(
        web_dir.join("index.html"),
        r#"<!DOCTYPE html><html><head><meta name="hoshisora-base" content=""></head><body></body></html>"#,
    )
    .unwrap();
    std::fs::write(web_dir.join("main.js"), b"export const ok = true;").unwrap();
    std::fs::write(web_dir.join("styles/base.css"), b"body{margin:0}").unwrap();
    std::fs::write(web_dir.join("wasm/wasm_3d_bg.wasm"), b"\0asm\x01\0\0\0").unwrap();
    std::fs::write(web_dir.join("favicon.ico"), b"\x00\x00\x01\x00").unwrap();

    let mut cfg = AppConfig::from_toml_str("").unwrap();
    cfg.server.base_path = base_path.to_string();
    cfg.server.web_dir = web_dir;
    cfg.server.data_dir = data_dir;
    cfg.server.assets_cache_dir = root.join("assets-cache");
    cfg.minecraft.world_dir = world_dir;
    cfg.minecraft.live_socket = root.join("live.sock");
    cfg
}

#[tokio::test]
async fn root_api_endpoints_tiles_etag_chunk3d_markers_and_security() {
    let tmp = TempDir::new("root");
    let mut cfg = setup_test_config(&tmp.0, "/");
    cfg.markers.push(PublicMarker {
        id: "spawn".into(),
        label: "Spawn".into(),
        dimension: DimensionId::Overworld,
        x: 0.0,
        y: 64.0,
        z: 0.0,
        kind: "spawn".into(),
    });

    // Write world markers override/supplement file.
    let world_markers = vec![PublicMarker {
        id: "town".into(),
        label: "Sakura Town".into(),
        dimension: DimensionId::Overworld,
        x: 128.0,
        y: 70.0,
        z: -64.0,
        kind: "pin".into(),
    }];
    std::fs::write(
        cfg.minecraft.world_dir.join("hoshisora-maps-markers.json"),
        serde_json::to_string(&world_markers).unwrap(),
    )
    .unwrap();

    // Seed overworld tile DB.
    let (webp, tile_hash) =
        encode_webp_lossless(&RgbaImage::from_pixel(512, 512, Rgba([40, 160, 80, 255]))).unwrap();
    {
        let mut store =
            TileStore::open(&db_path_for_dimension(&cfg.server.data_dir, &DimensionId::Overworld))
                .unwrap();
        store
            .upsert_tiles(&[TileRecord {
                layer: LAYER_DAY,
                z: 0,
                tx: 0,
                tz: 0,
                webp,
                hash: tile_hash,
            }])
            .unwrap();
    }

    let assets = Arc::new(AssetRegistry::build(None, None, None).unwrap());
    let live = LiveStateInner::new_shared();
    live.apply_frame(CompanionFrame::Hello {
        protocol_version: 1,
        world_border: WorldBorderInfo {
            center_x: 0.0,
            center_z: 0.0,
            size: 10000.0,
        },
        spawn: SpawnPos { x: 8, y: 64, z: -8 },
    });

    let state = Arc::new(AppState::new(cfg.clone(), Arc::clone(&assets), live));
    let app = build_router(state);

    // 1. /healthz
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = to_bytes(res.into_body(), 1024 * 1024).await.unwrap();
    let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health["status"], "ok");

    // 2. /api/v1/meta
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/meta")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = to_bytes(res.into_body(), 1024 * 1024).await.unwrap();
    let meta: MapMetaResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(meta.base_path, "");
    assert_eq!(meta.spawn, SpawnPos { x: 8, y: 64, z: -8 });
    assert_eq!(meta.world_border.size, 10000.0);
    assert_eq!(meta.assets_revision, assets.revision_hash());
    assert!(meta.enable_3d_lod);
    assert_eq!(meta.max_3d_lod_level, 3);
    assert!(meta.dimensions.iter().any(|d| d.slug == "the_nether" && d.has_nether_roof));

    // 3. /api/v1/tiles/overworld/0/0/0/0.webp -> 200 + ETag -> 304
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/tiles/overworld/0/0/0/0.webp")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.headers()[header::CONTENT_TYPE], "image/webp");
    assert_eq!(res.headers()[header::CACHE_CONTROL], "public, max-age=60");
    let etag = res.headers()[header::ETAG].to_str().unwrap().to_string();
    assert_eq!(etag, format!("\"{tile_hash:016x}\""));
    let tile_bytes = to_bytes(res.into_body(), 1024 * 1024).await.unwrap();
    assert!(tile_bytes.starts_with(b"RIFF"));

    let res_304 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/tiles/overworld/0/0/0/0.webp")
                .header(header::IF_NONE_MATCH, etag.as_str())
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_304.status(), StatusCode::NOT_MODIFIED);

    // Absent tile -> 204 No Content
    let res_204 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/tiles/overworld/0/0/9/9.webp")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_204.status(), StatusCode::NO_CONTENT);

    // Lazy tile DB opening after server boot (create the_nether.tiles.db now).
    {
        let (nether_webp, _) =
            encode_webp_lossless(&RgbaImage::from_pixel(512, 512, Rgba([160, 40, 40, 255])))
                .unwrap();
        let mut nether_store = TileStore::open(&db_path_for_dimension(
            &cfg.server.data_dir,
            &DimensionId::TheNether,
        ))
        .unwrap();
        nether_store
            .upsert_tiles(&[TileRecord {
                layer: LAYER_DAY,
                z: 0,
                tx: 0,
                tz: 0,
                webp: nether_webp,
                hash: 99,
            }])
            .unwrap();
    }
    let res_lazy = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/tiles/the_nether/0/0/0/0.webp")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_lazy.status(), StatusCode::OK);

    // 4. /api/v1/markers
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/markers")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = to_bytes(res.into_body(), 1024 * 1024).await.unwrap();
    let markers: Vec<PublicMarker> = serde_json::from_slice(&body).unwrap();
    assert_eq!(markers.len(), 2);
    assert!(markers.iter().any(|m| m.id == "spawn"));
    assert!(markers.iter().any(|m| m.id == "town"));

    // 5. /api/v1/avatar/..%2Fetc%2Fpasswd -> 400
    let res_bad_avatar = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/avatar/..%2Fetc%2Fpasswd")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_bad_avatar.status(), StatusCode::BAD_REQUEST);

    // 6. /api/v1/chunk3d/overworld/0/0?r=1 -> 200 zstd
    let res_3d = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/chunk3d/overworld/0/0?r=1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_3d.status(), StatusCode::OK);
    assert_eq!(res_3d.headers()[header::CONTENT_TYPE], "application/octet-stream");
    assert_eq!(res_3d.headers()["x-content-encoding"], "zstd");
    let compressed = to_bytes(res_3d.into_body(), 1024 * 1024).await.unwrap();
    let decompressed = zstd::bulk::decompress(&compressed, 1024 * 1024).unwrap();
    assert_eq!(&decompressed[0..4], b"H3DB");

    // 7. Assets + SSE headers
    let res_atlas = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/assets/atlas.webp")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_atlas.status(), StatusCode::OK);
    assert_eq!(res_atlas.headers()[header::CONTENT_TYPE], "image/webp");
    assert!(
        res_atlas.headers()[header::CACHE_CONTROL]
            .to_str()
            .unwrap()
            .contains("immutable")
    );

    let res_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/live/sse")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_sse.status(), StatusCode::OK);
    assert_eq!(res_sse.headers()["x-accel-buffering"], "no");
    assert_eq!(res_sse.headers()[header::CACHE_CONTROL], "no-store");

    // 8. Static index.html at root
    let res_index = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_index.status(), StatusCode::OK);
    let html = String::from_utf8(
        to_bytes(res_index.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains(r#"<meta name="hoshisora-base" content="">"#));
}

#[tokio::test]
async fn subpath_base_path_nesting_redirects_and_injects_meta() {
    let tmp = TempDir::new("subpath");
    let cfg = setup_test_config(&tmp.0, "/map/");
    let assets = Arc::new(AssetRegistry::build(None, None, None).unwrap());
    let live = LiveStateInner::new_shared();
    let state = Arc::new(AppState::new(cfg, assets, live));
    let app = build_router(state);

    // GET /map -> 308 /map/
    let res_redirect = app
        .clone()
        .oneshot(Request::builder().uri("/map").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_redirect.status(), StatusCode::PERMANENT_REDIRECT);
    assert_eq!(res_redirect.headers()[header::LOCATION], "/map/");

    // GET /map/ -> index.html with injected base path
    let res_index = app
        .clone()
        .oneshot(Request::builder().uri("/map/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_index.status(), StatusCode::OK);
    let html = String::from_utf8(
        to_bytes(res_index.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains(r#"<meta name="hoshisora-base" content="/map">"#));

    // Static MIME checks under /map/
    let res_js = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/map/main.js")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_js.status(), StatusCode::OK);
    assert_eq!(
        res_js.headers()[header::CONTENT_TYPE],
        "text/javascript; charset=utf-8"
    );
    assert_eq!(res_js.headers()[header::CACHE_CONTROL], "no-cache");

    let res_css = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/map/styles/base.css")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_css.status(), StatusCode::OK);
    assert_eq!(
        res_css.headers()[header::CONTENT_TYPE],
        "text/css; charset=utf-8"
    );

    let res_wasm = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/map/wasm/wasm_3d_bg.wasm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_wasm.status(), StatusCode::OK);
    assert_eq!(res_wasm.headers()[header::CONTENT_TYPE], "application/wasm");

    // Nested API routes work under /map and do NOT leak at /
    let res_meta = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/map/api/v1/meta")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_meta.status(), StatusCode::OK);
    let body = to_bytes(res_meta.into_body(), 1024 * 1024).await.unwrap();
    let meta: MapMetaResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(meta.base_path, "/map");

    let res_health = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/map/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_health.status(), StatusCode::OK);

    let res_root_miss = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/meta")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_root_miss.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn http_compression_respects_predicates() {
    let tmp = TempDir::new("compression");
    let cfg = setup_test_config(&tmp.0, "/");

    let (webp, tile_hash) =
        encode_webp_lossless(&RgbaImage::from_pixel(512, 512, Rgba([40, 160, 80, 255]))).unwrap();
    {
        let mut store =
            TileStore::open(&db_path_for_dimension(&cfg.server.data_dir, &DimensionId::Overworld))
                .unwrap();
        store
            .upsert_tiles(&[TileRecord {
                layer: LAYER_DAY,
                z: 0,
                tx: 0,
                tz: 0,
                webp,
                hash: tile_hash,
            }])
            .unwrap();
    }

    let assets = Arc::new(AssetRegistry::build(None, None, None).unwrap());
    let raw_models_len = assets.models_bin().len();
    assert!(raw_models_len >= 32);

    let live = LiveStateInner::new_shared();
    let app = build_router(Arc::new(AppState::new(
        cfg,
        Arc::clone(&assets),
        Arc::clone(&live),
    )));

    // 1. models.bin is compressed with gzip when accepted.
    let res_models = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/assets/models.bin")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_models.status(), StatusCode::OK);
    assert_eq!(res_models.headers()[header::CONTENT_ENCODING], "gzip");
    let models_body = to_bytes(res_models.into_body(), 1024 * 1024).await.unwrap();
    assert!(models_body.starts_with(&[0x1f, 0x8b]));
    assert!(models_body.len() < raw_models_len);

    // 2. SSE stream is never compressed.
    let res_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/live/sse")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_sse.status(), StatusCode::OK);
    assert!(!res_sse.headers().contains_key(header::CONTENT_ENCODING));

    // 3. WebP tiles are skipped by the image/* predicate.
    let res_tile = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/tiles/overworld/0/0/0/0.webp")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_tile.status(), StatusCode::OK);
    assert_eq!(res_tile.headers()[header::CONTENT_TYPE], "image/webp");
    assert!(!res_tile.headers().contains_key(header::CONTENT_ENCODING));

    // 4. chunk3d already uses zstd (x-content-encoding) and is not double-compressed.
    let res_chunk = app
        .oneshot(
            Request::builder()
                .uri("/api/v1/chunk3d/overworld/0/0?r=0")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_chunk.status(), StatusCode::OK);
    assert_eq!(res_chunk.headers()["x-content-encoding"], "zstd");
    assert!(!res_chunk.headers().contains_key(header::CONTENT_ENCODING));

    // 5. Nested base_path branch also applies CompressionLayer.
    let subpath_cfg = setup_test_config(&tmp.0, "/map");
    let subpath_app = build_router(Arc::new(AppState::new(subpath_cfg, assets, live)));
    let res_subpath_models = subpath_app
        .oneshot(
            Request::builder()
                .uri("/map/api/v1/assets/models.bin")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_subpath_models.status(), StatusCode::OK);
    assert_eq!(
        res_subpath_models.headers()[header::CONTENT_ENCODING],
        "gzip"
    );
}

#[tokio::test]
async fn lod3d_endpoint_and_favicon_mime() {
    let tmp = TempDir::new("lod3d");
    let cfg = setup_test_config(&tmp.0, "/");
    let region_dir = cfg
        .minecraft
        .world_dir
        .join("dimensions/minecraft/overworld/region");
    std::fs::create_dir_all(&region_dir).unwrap();
    std::fs::write(region_dir.join("r.0.0.mca"), vec![0u8; 8192]).unwrap();

    let assets = Arc::new(AssetRegistry::build(None, None, None).unwrap());
    let live = LiveStateInner::new_shared();
    let app = build_router(Arc::new(AppState::new(
        cfg.clone(),
        Arc::clone(&assets),
        Arc::clone(&live),
    )));

    // 1. /favicon.ico -> image/x-icon
    let res_ico = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/favicon.ico")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_ico.status(), StatusCode::OK);
    assert_eq!(res_ico.headers()[header::CONTENT_TYPE], "image/x-icon");

    // 2. Existing region -> 200 OK with HLOD zstd payload and no double gzip
    let res_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/lod3d/overworld/1/0/0")
                .header(header::ACCEPT_ENCODING, "gzip")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_ok.status(), StatusCode::OK);
    assert_eq!(
        res_ok.headers()[header::CONTENT_TYPE],
        "application/octet-stream"
    );
    assert_eq!(res_ok.headers()["x-content-encoding"], "zstd");
    assert_eq!(
        res_ok.headers()[header::CACHE_CONTROL],
        "public, max-age=300"
    );
    assert!(!res_ok.headers().contains_key(header::CONTENT_ENCODING));
    let compressed = to_bytes(res_ok.into_body(), 1024 * 1024).await.unwrap();
    let raw = zstd::bulk::decompress(&compressed, 1024 * 1024).unwrap();
    let decoded = LodSection::decode(&raw).unwrap();
    assert_eq!(decoded.level, 1);
    assert_eq!(decoded.sx, 0);
    assert_eq!(decoded.sz, 0);

    // 3. Absent region -> 204 No Content
    let res_absent = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/lod3d/overworld/1/50/50")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_absent.status(), StatusCode::NO_CONTENT);

    // 4. Out-of-range level -> 400 Bad Request; unknown dim -> 404 Not Found
    let res_lvl0 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/lod3d/overworld/0/0/0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_lvl0.status(), StatusCode::BAD_REQUEST);

    let res_lvl4 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/lod3d/overworld/4/0/0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_lvl4.status(), StatusCode::BAD_REQUEST);

    let res_bad_dim = app
        .oneshot(
            Request::builder()
                .uri("/api/v1/lod3d/unknown_dim/1/0/0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_bad_dim.status(), StatusCode::NOT_FOUND);

    // 5. Disabled enable_3d_lod -> 404 Not Found + reflected in /api/v1/meta
    let mut disabled_cfg = cfg;
    disabled_cfg.render.enable_3d_lod = false;
    let disabled_app = build_router(Arc::new(AppState::new(disabled_cfg, assets, live)));
    let res_disabled = disabled_app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/lod3d/overworld/1/0/0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_disabled.status(), StatusCode::NOT_FOUND);

    let res_meta = disabled_app
        .oneshot(
            Request::builder()
                .uri("/api/v1/meta")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(res_meta.into_body(), 1024 * 1024).await.unwrap();
    let meta: MapMetaResponse = serde_json::from_slice(&body).unwrap();
    assert!(!meta.enable_3d_lod);
}
