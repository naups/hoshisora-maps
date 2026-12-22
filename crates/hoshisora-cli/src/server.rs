use crate::live_ingest::SharedLiveState;
use crate::proxy_gen::normalize_base_path;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{ConnectInfo, Extension, Path, Query, State};
use axum::http::{Extensions, HeaderMap, HeaderName, HeaderValue, StatusCode, Uri, Version, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::get;
use axum::{Json, Router};
use chunk_slicer::{ChunkSlicer, LodBuilder};
use futures_util::stream::{self, StreamExt};
use hoshisora_protocol::{
    AppConfig, DimensionId, DimensionMeta, MapMetaResponse, PublicMarker, SurfaceHeightResponse,
    sanitize_marker_color,
};
use image::ExtendedColorType;
use polymer_assets::AssetRegistry;
use serde::Deserialize;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Component, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tile_engine::{ReadOnlyTilePool, db_path_for_dimension};
use tokio::sync::{Semaphore, watch};
use tokio_stream::wrappers::BroadcastStream;
use tower_http::compression::{
    CompressionLayer,
    predicate::{DefaultPredicate, Predicate},
};

const MAX_AVATAR_CACHE_ENTRIES: usize = 256;
const MAX_CHUNK3D_LIMITER_IPS: usize = 4096;
const TILE_POOL_SIZE: usize = 4;

#[derive(Debug, Clone)]
pub struct TokenBucket {
    tokens: f64,
    last_refill: Instant,
}

impl TokenBucket {
    const CAPACITY: f64 = 40.0;
    const REFILL_PER_SEC: f64 = 12.0;
    const LOD3D_CAPACITY: f64 = 96.0;
    const LOD3D_REFILL_PER_SEC: f64 = 32.0;

    #[cfg(test)]
    fn new(now: Instant) -> Self {
        Self::new_with(now, Self::CAPACITY)
    }

    fn new_with(now: Instant, capacity: f64) -> Self {
        Self {
            tokens: capacity,
            last_refill: now,
        }
    }

    #[cfg(test)]
    fn take(&mut self, now: Instant) -> bool {
        self.take_with(now, Self::CAPACITY, Self::REFILL_PER_SEC)
    }

    fn take_with(&mut self, now: Instant, capacity: f64, refill_per_sec: f64) -> bool {
        let elapsed = now.saturating_duration_since(self.last_refill).as_secs_f64();
        self.tokens = (self.tokens + elapsed * refill_per_sec).min(capacity);
        self.last_refill = now;
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

pub struct AppState {
    pub config: Arc<AppConfig>,
    pub base_path: String,
    pub assets: Arc<AssetRegistry>,
    pub atlas_webp: Bytes,
    pub models_bin: Bytes,
    pub slicer: Arc<ChunkSlicer>,
    pub lod_builder: Arc<LodBuilder>,
    pub tile_pools: RwLock<HashMap<String, Arc<ReadOnlyTilePool>>>,
    pub live: SharedLiveState,
    live_stop: watch::Sender<bool>,
    pub avatar_cache: Mutex<HashMap<String, Vec<u8>>>,
    pub chunk3d_limiter: Mutex<HashMap<IpAddr, TokenBucket>>,
    pub lod3d_limiter: Mutex<HashMap<IpAddr, TokenBucket>>,
    pub blocking_semaphore: Arc<Semaphore>,
    pub http_client: reqwest::Client,
}

impl AppState {
    #[must_use]
    pub fn new(
        config: AppConfig,
        assets: Arc<AssetRegistry>,
        live: SharedLiveState,
    ) -> Self {
        let base_path = normalize_base_path(&config.server.base_path);
        let max_cache_bytes = config.render.chunk3d_cache_mb.saturating_mul(1024 * 1024);
        let slicer = Arc::new(ChunkSlicer::with_max_cache_bytes(
            &config.minecraft.world_dir,
            Arc::clone(&assets),
            config.privacy.hidden_zones.clone(),
            config.render.max_3d_chunk_radius,
            max_cache_bytes,
        ));
        let lod_builder = Arc::new(LodBuilder::new(
            &config.minecraft.world_dir,
            &config.server.data_dir,
            Arc::clone(&assets),
            config.privacy.hidden_zones.clone(),
            config.render.max_3d_lod_level,
            config.render.lod_cache_mb,
        ));

        let mut pools = HashMap::new();
        for dim in &config.minecraft.dimensions {
            let db_path = db_path_for_dimension(&config.server.data_dir, dim);
            if db_path.is_file() {
                match ReadOnlyTilePool::open(&db_path, TILE_POOL_SIZE) {
                    Ok(pool) => {
                        pools.insert(dim.slug(), Arc::new(pool));
                    }
                    Err(e) => {
                        tracing::warn!(
                            "failed to open tile db {}: {e}",
                            db_path.display()
                        );
                    }
                }
            }
        }

        let http_client = reqwest::Client::builder()
            .user_agent("hoshisora-maps/0.1")
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();

        let atlas_webp = Bytes::copy_from_slice(assets.atlas_webp());
        let models_bin = Bytes::copy_from_slice(assets.models_bin());
        let blocking_permits = std::thread::available_parallelism()
            .map_or(2, |n| n.get().saturating_mul(2).max(2));

        Self {
            config: Arc::new(config),
            base_path,
            assets,
            atlas_webp,
            models_bin,
            slicer,
            lod_builder,
            tile_pools: RwLock::new(pools),
            live,
            live_stop: watch::Sender::new(false),
            avatar_cache: Mutex::new(HashMap::new()),
            chunk3d_limiter: Mutex::new(HashMap::new()),
            lod3d_limiter: Mutex::new(HashMap::new()),
            blocking_semaphore: Arc::new(Semaphore::new(blocking_permits)),
            http_client,
        }
    }

    pub fn stop_live_streams(&self) {
        self.live_stop.send_replace(true);
    }

    async fn live_stopped(&self) {
        // A request accepted just before shutdown can subscribe after the signal.
        let _ = self.live_stop.subscribe().wait_for(|stopped| *stopped).await;
    }

    fn get_or_open_tile_pool(&self, dim: &DimensionId) -> Option<Arc<ReadOnlyTilePool>> {
        if !self.config.minecraft.dimensions.contains(dim) {
            return None;
        }
        let slug = dim.slug();
        if let Some(pool) = self
            .tile_pools
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&slug)
            .cloned()
        {
            return Some(pool);
        }

        let db_path = db_path_for_dimension(&self.config.server.data_dir, dim);
        if !db_path.is_file() {
            return None;
        }

        let mut guard = self.tile_pools.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = guard.get(&slug) {
            return Some(Arc::clone(pool));
        }
        match ReadOnlyTilePool::open(&db_path, TILE_POOL_SIZE) {
            Ok(pool) => {
                let arc = Arc::new(pool);
                guard.insert(slug, Arc::clone(&arc));
                Some(arc)
            }
            Err(e) => {
                tracing::warn!("lazy open of tile db {} failed: {e}", db_path.display());
                None
            }
        }
    }

    fn check_rate_limit(
        limiter: &Mutex<HashMap<IpAddr, TokenBucket>>,
        ip: IpAddr,
        capacity: f64,
        refill_per_sec: f64,
    ) -> bool {
        let now = Instant::now();
        let mut guard = limiter.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.contains_key(&ip) && guard.len() >= MAX_CHUNK3D_LIMITER_IPS {
            guard.retain(|_, b| {
                now.saturating_duration_since(b.last_refill) < Duration::from_secs(60)
            });
            if guard.len() >= MAX_CHUNK3D_LIMITER_IPS
                && let Some(oldest) = guard
                    .iter()
                    .min_by_key(|(_, b)| b.last_refill)
                    .map(|(k, _)| *k)
            {
                guard.remove(&oldest);
            }
        }
        guard
            .entry(ip)
            .or_insert_with(|| TokenBucket::new_with(now, capacity))
            .take_with(now, capacity, refill_per_sec)
    }

    fn check_chunk3d_rate_limit(&self, ip: IpAddr) -> bool {
        Self::check_rate_limit(
            &self.chunk3d_limiter,
            ip,
            TokenBucket::CAPACITY,
            TokenBucket::REFILL_PER_SEC,
        )
    }

    fn check_lod3d_rate_limit(&self, ip: IpAddr) -> bool {
        Self::check_rate_limit(
            &self.lod3d_limiter,
            ip,
            TokenBucket::LOD3D_CAPACITY,
            TokenBucket::LOD3D_REFILL_PER_SEC,
        )
    }

    async fn acquire_blocking_permit(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        Arc::clone(&self.blocking_semaphore)
            .acquire_owned()
            .await
            .ok()
    }

    fn insert_avatar_cache(&self, key: String, bytes: Vec<u8>) {
        let mut guard = self.avatar_cache.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.contains_key(&key)
            && guard.len() >= MAX_AVATAR_CACHE_ENTRIES
            && let Some(evict) = guard.keys().next().cloned()
        {
            guard.remove(&evict);
        }
        guard.insert(key, bytes);
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let inner = Router::new()
        .route("/healthz", get(healthz))
        .route("/api/v1/meta", get(get_meta))
        .route(
            "/api/v1/tiles/{dim}/{layer}/{z}/{tx}/{tz}",
            get(get_tile),
        )
        .route("/api/v1/chunk3d/{dim}/{cx}/{cz}", get(get_chunk3d))
        .route("/api/v1/chunk3d-tile/{dim}/{tx}/{tz}", get(get_chunk3d_tile))
        .route("/api/v1/lod3d/{dim}/{level}/{sx}/{sz}", get(get_lod3d))
        .route("/api/v1/surface/{dim}/{x}/{z}", get(get_surface))
        .route("/api/v1/assets/atlas.webp", get(get_atlas_webp))
        .route("/api/v1/assets/models.bin", get(get_models_bin))
        .route("/api/v1/avatar/{skin_hash}", get(get_avatar))
        .route("/api/v1/markers", get(get_markers))
        .route("/api/v1/live/ws", get(live_ws))
        .route("/api/v1/live/sse", get(live_sse))
        .fallback(serve_static)
        .with_state(Arc::clone(&state));

    let compression = CompressionLayer::new().compress_when(
        DefaultPredicate::new().and(
            |_status: StatusCode, _ver: Version, headers: &HeaderMap, _ext: &Extensions| {
                !headers.contains_key("x-content-encoding")
            },
        ),
    );

    let router = if state.base_path.is_empty() {
        inner
    } else {
        let base = state.base_path.clone();
        let slash = format!("{base}/");
        let redirect_target = slash.clone();
        Router::new()
            .route(
                &base,
                get(move || async move { Redirect::permanent(&redirect_target) }),
            )
            .route(&slash, get(serve_index).with_state(state))
            .nest(&base, inner)
    };

    router.layer(compression)
}

async fn healthz() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn get_meta(State(state): State<Arc<AppState>>) -> Json<MapMetaResponse> {
    let snap = state.live.snapshot();
    let dimensions = state
        .config
        .minecraft
        .dimensions
        .iter()
        .map(|dim| DimensionMeta {
            id: dim.as_id().to_string(),
            slug: dim.slug(),
            name: dimension_display_name(dim),
            has_nether_roof: *dim == DimensionId::TheNether,
            min_zoom: -6,
            max_zoom: 0,
        })
        .collect();

    Json(MapMetaResponse {
        version: env!("CARGO_PKG_VERSION").to_string(),
        base_path: state.base_path.clone(),
        dimensions,
        spawn: snap.spawn,
        world_border: snap.world_border,
        assets_revision: state.assets.revision_hash().to_string(),
        max_3d_chunk_radius: state.config.render.max_3d_chunk_radius,
        enable_3d_lod: state.config.render.enable_3d_lod,
        max_3d_lod_level: state.config.render.max_3d_lod_level,
        ui: state
            .config
            .ui
            .normalized(state.config.render.max_3d_chunk_radius),
        atlas_meta: state.assets.atlas_meta(),
    })
}

fn dimension_display_name(dim: &DimensionId) -> String {
    match dim {
        DimensionId::Overworld => "Overworld".to_string(),
        DimensionId::TheNether => "The Nether".to_string(),
        DimensionId::TheEnd => "The End".to_string(),
        DimensionId::Custom(id) => id.clone(),
    }
}

async fn get_tile(
    State(state): State<Arc<AppState>>,
    Path((dim_raw, layer, z, tx, tz_raw)): Path<(String, i32, i8, i32, String)>,
    headers: HeaderMap,
) -> Response {
    let tz_str = tz_raw.strip_suffix(".webp").unwrap_or(&tz_raw);
    let Ok(tz) = tz_str.parse::<i32>() else {
        return StatusCode::BAD_REQUEST.into_response();
    };

    let dim = DimensionId::from_str_loose(&dim_raw);
    let Some(pool) = state.get_or_open_tile_pool(&dim) else {
        return StatusCode::NO_CONTENT.into_response();
    };

    let res =
        tokio::task::spawn_blocking(move || pool.get_tile(layer, i32::from(z), tx, tz)).await;
    let Ok(tile_res) = res else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };

    match tile_res {
        Ok(Some((webp, hash))) => {
            let etag = format!("\"{hash:016x}\"");
            if headers
                .get(header::IF_NONE_MATCH)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|val| etag_matches(val, &etag))
            {
                return (
                    StatusCode::NOT_MODIFIED,
                    [
                        (header::ETAG, etag),
                        (header::CACHE_CONTROL, "public, max-age=60".to_string()),
                    ],
                )
                    .into_response();
            }
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, "image/webp".to_string()),
                    (header::ETAG, etag),
                    (header::CACHE_CONTROL, "public, max-age=60".to_string()),
                ],
                webp,
            )
                .into_response()
        }
        Ok(None) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => {
            tracing::warn!("tile query error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

fn etag_matches(if_none_match: &str, etag: &str) -> bool {
    if_none_match
        .split(',')
        .map(|s| s.trim().trim_start_matches("W/"))
        .any(|tag| tag == "*" || tag == etag)
}

#[derive(Deserialize)]
struct Chunk3dQuery {
    r: Option<u8>,
}

fn rate_limit_response() -> Response {
    (
        StatusCode::TOO_MANY_REQUESTS,
        [(header::RETRY_AFTER, "1")],
        "rate limit exceeded",
    )
        .into_response()
}

fn bytes_etag(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("\"{hash:016x}\"")
}

fn if_none_match_header(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
}

fn zstd_binary_response(
    bytes: Vec<u8>,
    cache_control: &'static str,
    if_none_match: Option<&str>,
) -> Response {
    let etag = bytes_etag(&bytes);
    if if_none_match.is_some_and(|val| etag_matches(val, &etag)) {
        return (
            StatusCode::NOT_MODIFIED,
            [
                (header::ETAG, etag),
                (header::CACHE_CONTROL, cache_control.to_string()),
            ],
        )
            .into_response();
    }
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                "application/octet-stream".to_string(),
            ),
            (HeaderName::from_static("x-content-encoding"), "zstd".to_string()),
            (header::CACHE_CONTROL, cache_control.to_string()),
            (header::ETAG, etag),
        ],
        bytes,
    )
        .into_response()
}

async fn get_chunk3d(
    State(state): State<Arc<AppState>>,
    Path((dim_raw, cx, cz)): Path<(String, i32, i32)>,
    Query(query): Query<Chunk3dQuery>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    if state.config.render.max_3d_chunk_radius == 0 {
        return StatusCode::NOT_FOUND.into_response();
    }
    let dim = DimensionId::from_str_loose(&dim_raw);
    if !state.config.minecraft.dimensions.contains(&dim) {
        return StatusCode::NOT_FOUND.into_response();
    }

    let client_ip = extract_client_ip(
        connect_info,
        &headers,
        &state.config.server.trusted_proxies,
    );
    if !state.check_chunk3d_rate_limit(client_ip) {
        return rate_limit_response();
    }

    let radius = query
        .r
        .unwrap_or(2)
        .min(state.config.render.max_3d_chunk_radius);
    let if_none_match = if_none_match_header(&headers);
    let Some(_permit) = state.acquire_blocking_permit().await else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let slicer = Arc::clone(&state.slicer);
    let res = tokio::task::spawn_blocking(move || slicer.slice_area(&dim, cx, cz, radius)).await;
    match res {
        Ok(Ok(bytes)) => {
            zstd_binary_response(bytes, "public, max-age=300", if_none_match.as_deref())
        }
        Ok(Err(e)) => {
            tracing::warn!("chunk3d slice error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(e) => {
            tracing::warn!("chunk3d task join error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

async fn get_chunk3d_tile(
    State(state): State<Arc<AppState>>,
    Path((dim_raw, tx, tz)): Path<(String, i32, i32)>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    if state.config.render.max_3d_chunk_radius == 0 {
        return StatusCode::NOT_FOUND.into_response();
    }
    let dim = DimensionId::from_str_loose(&dim_raw);
    if !state.config.minecraft.dimensions.contains(&dim) {
        return StatusCode::NOT_FOUND.into_response();
    }

    let client_ip = extract_client_ip(
        connect_info,
        &headers,
        &state.config.server.trusted_proxies,
    );
    if !state.check_lod3d_rate_limit(client_ip) {
        return rate_limit_response();
    }

    let if_none_match = if_none_match_header(&headers);
    let Some(_permit) = state.acquire_blocking_permit().await else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let slicer = Arc::clone(&state.slicer);
    let res = tokio::task::spawn_blocking(move || slicer.slice_tile(&dim, tx, tz)).await;
    match res {
        Ok(Ok(Some(bytes))) => {
            zstd_binary_response(bytes, "public, max-age=300", if_none_match.as_deref())
        }
        Ok(Ok(None)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => {
            tracing::warn!("chunk3d-tile slice error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(e) => {
            tracing::warn!("chunk3d-tile task join error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

async fn get_lod3d(
    State(state): State<Arc<AppState>>,
    Path((dim_raw, level, sx, sz)): Path<(String, u8, i32, i32)>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    if !state.config.render.enable_3d_lod {
        return StatusCode::NOT_FOUND.into_response();
    }
    let dim = DimensionId::from_str_loose(&dim_raw);
    if !state.config.minecraft.dimensions.contains(&dim) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let max_level = state.config.render.max_3d_lod_level.min(4);
    if level == 0 || level > max_level {
        return StatusCode::BAD_REQUEST.into_response();
    }

    let client_ip = extract_client_ip(
        connect_info,
        &headers,
        &state.config.server.trusted_proxies,
    );
    if !state.check_lod3d_rate_limit(client_ip) {
        return rate_limit_response();
    }

    let if_none_match = if_none_match_header(&headers);
    let Some(_permit) = state.acquire_blocking_permit().await else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let lod_builder = Arc::clone(&state.lod_builder);
    let res =
        tokio::task::spawn_blocking(move || lod_builder.get_section(&dim, level, sx, sz)).await;
    match res {
        Ok(Ok(Some(bytes))) => {
            zstd_binary_response(bytes, "public, max-age=300", if_none_match.as_deref())
        }
        Ok(Ok(None)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => {
            tracing::warn!("lod3d build error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(e) => {
            tracing::warn!("lod3d task join error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

#[derive(Deserialize)]
struct SurfaceQuery {
    roof: Option<u8>,
}

async fn get_surface(
    State(state): State<Arc<AppState>>,
    Path((dim_raw, x, z)): Path<(String, i32, i32)>,
    Query(query): Query<SurfaceQuery>,
) -> Response {
    let dim = DimensionId::from_str_loose(&dim_raw);
    if !state.config.minecraft.dimensions.contains(&dim) {
        return StatusCode::NOT_FOUND.into_response();
    }

    let cut_nether_roof = query.roof != Some(1);
    let slicer = Arc::clone(&state.slicer);
    let res =
        tokio::task::spawn_blocking(move || slicer.sample_surface_y(&dim, x, z, cut_nether_roof))
            .await;
    match res {
        Ok(Ok(Some(y))) => (
            StatusCode::OK,
            [(header::CACHE_CONTROL, "public, max-age=60")],
            Json(SurfaceHeightResponse { x, y, z }),
        )
            .into_response(),
        Ok(Ok(None)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => {
            tracing::warn!("surface query error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(e) => {
            tracing::warn!("surface task join error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

async fn get_atlas_webp(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/webp".to_string()),
            (
                header::CACHE_CONTROL,
                "public, max-age=31536000, immutable".to_string(),
            ),
            (
                header::ETAG,
                format!("\"{}\"", state.assets.revision_hash()),
            ),
        ],
        state.atlas_webp.clone(),
    )
}

async fn get_models_bin(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/octet-stream".to_string()),
            (
                header::CACHE_CONTROL,
                "public, max-age=31536000, immutable".to_string(),
            ),
            (
                header::ETAG,
                format!("\"{}\"", state.assets.revision_hash()),
            ),
        ],
        state.models_bin.clone(),
    )
}

async fn get_avatar(
    State(state): State<Arc<AppState>>,
    Path(skin_hash): Path<String>,
) -> Response {
    let raw_hash = skin_hash.strip_suffix(".webp").unwrap_or(&skin_hash);
    if !(16..=128).contains(&raw_hash.len()) || !raw_hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let hash = raw_hash.to_ascii_lowercase();

    if let Some(cached) = state
        .avatar_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&hash)
        .cloned()
    {
        return avatar_webp_response(cached);
    }

    let disk_path = state
        .config
        .server
        .data_dir
        .join("avatars")
        .join(format!("{hash}.webp"));
    if let Ok(bytes) = tokio::fs::read(&disk_path).await {
        state.insert_avatar_cache(hash, bytes.clone());
        return avatar_webp_response(bytes);
    }

    let Some(skin_png) = fetch_remote_skin(&state.http_client, &hash).await else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let encoded =
        match tokio::task::spawn_blocking(move || render_avatar_head_webp(&skin_png)).await {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(e)) => {
                tracing::warn!("invalid skin texture for {hash}: {e}");
                return StatusCode::BAD_GATEWAY.into_response();
            }
            Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        };

    if let Some(parent) = disk_path.parent() {
        let _ = tokio::fs::create_dir_all(parent).await;
    }
    let tmp_path = disk_path.with_extension("webp.tmp");
    if tokio::fs::write(&tmp_path, &encoded).await.is_ok() {
        let _ = tokio::fs::rename(&tmp_path, &disk_path).await;
    }
    state.insert_avatar_cache(hash, encoded.clone());
    avatar_webp_response(encoded)
}

fn avatar_webp_response(bytes: Vec<u8>) -> Response {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/webp"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        bytes,
    )
        .into_response()
}

async fn fetch_remote_skin(client: &reqwest::Client, hash: &str) -> Option<Vec<u8>> {
    let urls = [
        format!("https://textures.minecraft.net/texture/{hash}"),
        format!("https://ely.by/storage/skins/{hash}.png"),
    ];
    for url in urls {
        let Ok(resp) = client.get(&url).send().await else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        if let Ok(bytes) = resp.bytes().await
            && !bytes.is_empty()
        {
            return Some(bytes.to_vec());
        }
    }
    None
}

/// Crops the 8x8 face `(8,8)-(16,16)`, alpha-composites the 8x8 hat `(40,8)-(48,16)`,
/// nearest-neighbor upscales to 16x16, and encodes lossless WebP.
pub fn render_avatar_head_webp(skin_bytes: &[u8]) -> Result<Vec<u8>, image::ImageError> {
    let img = image::load_from_memory(skin_bytes)?.to_rgba8();
    if img.width() < 48 || img.height() < 16 {
        return Err(image::ImageError::Limits(
            image::error::LimitError::from_kind(image::error::LimitErrorKind::DimensionError),
        ));
    }

    let mut head = image::imageops::crop_imm(&img, 8, 8, 8, 8).to_image();
    let hat = image::imageops::crop_imm(&img, 40, 8, 8, 8).to_image();
    image::imageops::overlay(&mut head, &hat, 0, 0);

    let upscaled = image::imageops::resize(&head, 16, 16, image::imageops::FilterType::Nearest);
    let mut out = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut out).encode(
        upscaled.as_raw(),
        16,
        16,
        ExtendedColorType::Rgba8,
    )?;
    Ok(out)
}

async fn get_markers(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut merged = state.config.markers.clone();
    let markers_file = state
        .config
        .minecraft
        .world_dir
        .join("hoshisora-maps-markers.json");

    if let Ok(raw) = tokio::fs::read_to_string(&markers_file).await {
        match serde_json::from_str::<Vec<PublicMarker>>(&raw) {
            Ok(file_markers) => {
                for m in file_markers {
                    if let Some(pos) = merged.iter().position(|existing| existing.id == m.id) {
                        merged[pos] = m;
                    } else {
                        merged.push(m);
                    }
                }
            }
            Err(e) => {
                tracing::warn!(
                    "failed to parse {}: {e}",
                    markers_file.display()
                );
            }
        }
    }

    for m in &mut merged {
        let cat = m.category.trim();
        m.category = if cat.is_empty() {
            "general".to_string()
        } else {
            cat.to_string()
        };
        m.color = sanitize_marker_color(m.color.as_deref());
    }

    ([(header::CACHE_CONTROL, "no-cache")], Json(merged))
}

async fn live_ws(
    State(state): State<Arc<AppState>>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| async move {
        tokio::select! {
            () = state.live_stopped() => {},
            () = handle_ws(socket, Arc::clone(&state)) => {},
        }
    })
}

async fn handle_ws(mut socket: WebSocket, state: Arc<AppState>) {
    let mut rx = state.live.subscribe();
    if let Some(ev) = state.live.snapshot().latest_event
        && socket
            .send(Message::binary(ev.encode_ws_binary()))
            .await
            .is_err()
    {
        return;
    }

    loop {
        tokio::select! {
            recv = rx.recv() => {
                match recv {
                    Ok(ev) => {
                        if socket.send(Message::binary(ev.encode_ws_binary())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        if let Some(ev) = state.live.snapshot().latest_event
                            && socket.send(Message::binary(ev.encode_ws_binary())).await.is_err()
                        {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            msg = socket.recv() => {
                match msg {
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    Some(Ok(_)) => {}
                }
            }
        }
    }
}

async fn live_sse(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let rx = state.live.subscribe();
    let initial = state.live.snapshot().latest_event;

    let initial_stream = stream::iter(
        initial
            .into_iter()
            .map(|ev| Event::default().json_data(ev)),
    );
    let live_stream = BroadcastStream::new(rx)
        .filter_map(|res| std::future::ready(res.ok().map(|ev| Event::default().json_data(ev))));

    (
        [
            (header::CACHE_CONTROL, "no-store"),
            (HeaderName::from_static("x-accel-buffering"), "no"),
        ],
        Sse::new(initial_stream.chain(live_stream).take_until(async move {
            state.live_stopped().await;
        }))
        .keep_alive(KeepAlive::default()),
    )
}

async fn serve_index(State(state): State<Arc<AppState>>) -> Response {
    serve_index_html(&state).await
}

async fn serve_static(State(state): State<Arc<AppState>>, uri: Uri) -> Response {
    let rel = uri.path().trim_start_matches('/');
    if rel.is_empty() || rel == "index.html" {
        return serve_index_html(&state).await;
    }
    if rel.contains('\0') || rel.contains('\\') {
        return StatusCode::BAD_REQUEST.into_response();
    }

    let mut clean_rel = PathBuf::new();
    for comp in std::path::Path::new(rel).components() {
        match comp {
            Component::Normal(seg) => clean_rel.push(seg),
            _ => return StatusCode::BAD_REQUEST.into_response(),
        }
    }

    let Ok(web_root) = tokio::fs::canonicalize(&state.config.server.web_dir).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(target) = tokio::fs::canonicalize(web_root.join(&clean_rel)).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !target.starts_with(&web_root) {
        return StatusCode::FORBIDDEN.into_response();
    }

    let Ok(meta) = tokio::fs::metadata(&target).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !meta.is_file() {
        return StatusCode::NOT_FOUND.into_response();
    }

    let Ok(bytes) = tokio::fs::read(&target).await else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let mime = mime_for_path(&target);
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    (StatusCode::OK, headers, bytes).into_response()
}

async fn serve_index_html(state: &AppState) -> Response {
    let path = state.config.server.web_dir.join("index.html");
    let Ok(raw) = tokio::fs::read_to_string(&path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let escaped_base = state
        .base_path
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;");
    let injected = raw.replace(
        r#"<meta name="hoshisora-base" content="">"#,
        &format!(r#"<meta name="hoshisora-base" content="{escaped_base}">"#),
    );

    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        injected,
    )
        .into_response()
}

fn mime_for_path(path: &std::path::Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("webp") => "image/webp",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("svg") => "image/svg+xml",
        Some("json") => "application/json",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn extract_client_ip(
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: &HeaderMap,
    trusted_proxies: &[String],
) -> IpAddr {
    let peer_ip = connect_info
        .map(|Extension(ConnectInfo(addr))| addr.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));

    if is_trusted_proxy(peer_ip, trusted_proxies) {
        if let Some(ip) = headers
            .get("x-real-ip")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<IpAddr>().ok())
        {
            return ip;
        }
        if let Some(ip) = headers
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse::<IpAddr>().ok())
        {
            return ip;
        }
    }
    peer_ip
}

fn is_trusted_proxy(ip: IpAddr, cidrs: &[String]) -> bool {
    cidrs.iter().any(|entry| cidr_contains(entry.trim(), ip))
}

fn cidr_contains(cidr: &str, ip: IpAddr) -> bool {
    let (net_str, prefix_opt) = match cidr.split_once('/') {
        Some((n, p)) => (n, Some(p)),
        None => (cidr, None),
    };
    let Ok(net) = net_str.parse::<IpAddr>() else {
        return false;
    };
    match (net, ip) {
        (IpAddr::V4(n), IpAddr::V4(a)) => {
            let prefix = match prefix_opt {
                Some(p) => match p.parse::<u32>() {
                    Ok(v) if v <= 32 => v,
                    _ => return false,
                },
                None => 32,
            };
            if prefix == 0 {
                return true;
            }
            let mask = u32::MAX << (32 - prefix);
            (u32::from(n) & mask) == (u32::from(a) & mask)
        }
        (IpAddr::V6(n), IpAddr::V6(a)) => {
            let prefix = match prefix_opt {
                Some(p) => match p.parse::<u32>() {
                    Ok(v) if v <= 128 => v,
                    _ => return false,
                },
                None => 128,
            };
            if prefix == 0 {
                return true;
            }
            let mask = u128::MAX << (128 - prefix);
            (u128::from(n) & mask) == (u128::from(a) & mask)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    #[test]
    fn avatar_head_crops_composites_hat_and_upscales_16x16() {
        let mut skin = RgbaImage::new(64, 64);
        // Face region (8,8)..(16,16): solid blue.
        for y in 8..16 {
            for x in 8..16 {
                skin.put_pixel(x, y, Rgba([20, 40, 220, 255]));
            }
        }
        // Hat region (40,8)..(48,16): top-left pixel opaque red, others transparent.
        skin.put_pixel(40, 8, Rgba([240, 30, 30, 255]));

        let mut png = Vec::new();
        skin.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();

        let webp = render_avatar_head_webp(&png).unwrap();
        assert!(webp.starts_with(b"RIFF"));
        let decoded = image::load_from_memory_with_format(&webp, ImageFormat::WebP)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (16, 16));
        // Nearest-neighbor upscaled (0,0) -> (0..2, 0..2) should be red from hat.
        assert_eq!(decoded.get_pixel(0, 0).0, [240, 30, 30, 255]);
        assert_eq!(decoded.get_pixel(1, 1).0, [240, 30, 30, 255]);
        // Adjacent pixel should be blue from face.
        assert_eq!(decoded.get_pixel(2, 0).0, [20, 40, 220, 255]);
    }

    #[test]
    fn cidr_trusted_proxy_matching() {
        let proxies = vec!["127.0.0.1/32".to_string(), "10.0.0.0/8".to_string()];
        assert!(is_trusted_proxy(
            "127.0.0.1".parse().unwrap(),
            &proxies
        ));
        assert!(is_trusted_proxy(
            "10.12.34.56".parse().unwrap(),
            &proxies
        ));
        assert!(!is_trusted_proxy(
            "192.168.1.1".parse().unwrap(),
            &proxies
        ));
    }

    #[test]
    fn token_bucket_enforces_burst_and_refills() {
        let t0 = Instant::now();
        let mut bucket = TokenBucket::new(t0);
        for _ in 0..40 {
            assert!(bucket.take(t0));
        }
        assert!(!bucket.take(t0));
        assert!(bucket.take(t0 + Duration::from_millis(100)));

        let mut lod_bucket = TokenBucket::new_with(t0, TokenBucket::LOD3D_CAPACITY);
        for _ in 0..96 {
            assert!(lod_bucket.take_with(
                t0,
                TokenBucket::LOD3D_CAPACITY,
                TokenBucket::LOD3D_REFILL_PER_SEC
            ));
        }
        assert!(!lod_bucket.take_with(
            t0,
            TokenBucket::LOD3D_CAPACITY,
            TokenBucket::LOD3D_REFILL_PER_SEC
        ));
        assert!(lod_bucket.take_with(
            t0 + Duration::from_millis(50),
            TokenBucket::LOD3D_CAPACITY,
            TokenBucket::LOD3D_REFILL_PER_SEC
        ));
    }
}
