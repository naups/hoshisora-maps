pub mod atlas;
pub mod lut2d;
pub mod model;
pub mod pack;
pub mod vanilla;

pub use atlas::{AssetRegistry, AtlasBuildReport};
pub use lut2d::{BiomeColormaps, BlockColorInfo};
pub use model::{ObjTriangle, ResolvedCuboid, ResolvedFace, ResolvedModel, resolve_block_model};
pub use pack::{LayeredAssetSource, resolve_asset_path};
pub use vanilla::ensure_vanilla_assets;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AssetError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("http error: {0}")]
    Http(String),
    #[error("zip error: {0}")]
    Zip(String),
    #[error("json error: {0}")]
    Json(String),
    #[error("image error: {0}")]
    Image(String),
    #[error("protocol error: {0}")]
    Protocol(#[from] hoshisora_protocol::ProtocolError),
    #[error("missing asset: {0}")]
    MissingAsset(String),
    #[error("model limit reached: {0}")]
    ModelLimit(String),
}

impl From<reqwest::Error> for AssetError {
    fn from(err: reqwest::Error) -> Self {
        Self::Http(err.to_string())
    }
}

impl From<zip::result::ZipError> for AssetError {
    fn from(err: zip::result::ZipError) -> Self {
        Self::Zip(err.to_string())
    }
}

impl From<serde_json::Error> for AssetError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err.to_string())
    }
}

impl From<image::ImageError> for AssetError {
    fn from(err: image::ImageError) -> Self {
        Self::Image(err.to_string())
    }
}
