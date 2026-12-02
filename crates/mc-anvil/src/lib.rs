pub mod chunk;
pub mod region;

pub use chunk::{BlockStateRef, ChunkData, ChunkSection, Heightmaps, unpack_non_spanning};
pub use region::{RegionFile, list_regions};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AnvilError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid mca header")]
    InvalidHeader,
    #[error("unsupported chunk compression scheme: {0}")]
    InvalidCompression(u8),
    #[error("external chunk files (.mcc) are unsupported")]
    ExternalChunkUnsupported,
    #[error("nbt parse error: {0}")]
    Nbt(String),
    #[error("invalid chunk data: {0}")]
    InvalidChunkData(String),
}
