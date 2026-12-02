pub mod pipeline;
pub mod render;
pub mod store;

pub use pipeline::{RenderOptions, RenderStats, render_dimension};
pub use render::{
    LAYER_DAY, LAYER_NETHER_ROOF, LAYER_NIGHT, RenderedRegion, TILE_SIZE, downsample_2x2,
    encode_webp_lossless, render_region_tiles,
};
pub use store::{ReadOnlyTilePool, TileRecord, TileStore, db_path_for_dimension};

use mc_anvil::AnvilError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TileError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("anvil error: {0}")]
    Anvil(#[from] AnvilError),
    #[error("image error: {0}")]
    Image(String),
    #[error("thread pool error: {0}")]
    ThreadPool(String),
}

impl From<image::ImageError> for TileError {
    fn from(err: image::ImageError) -> Self {
        Self::Image(err.to_string())
    }
}

impl From<rayon::ThreadPoolBuildError> for TileError {
    fn from(err: rayon::ThreadPoolBuildError) -> Self {
        Self::ThreadPool(err.to_string())
    }
}
