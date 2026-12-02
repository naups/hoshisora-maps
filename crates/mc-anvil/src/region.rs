use crate::AnvilError;
use crate::chunk::ChunkData;
use flate2::read::{GzDecoder, ZlibDecoder};
use hoshisora_protocol::DimensionId;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

const HEADER_BYTES: usize = 8192;
const TABLE_ENTRIES: usize = 1024;
const SECTOR_BYTES: u64 = 4096;
const MAX_CHUNK_COMPRESSED_BYTES: usize = 16 * 1024 * 1024;
const MAX_CHUNK_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
const LZ4_BLOCK_MAGIC: &[u8; 8] = b"LZ4Block";
const LZ4_FRAME_MAGIC: [u8; 4] = [0x04, 0x22, 0x4D, 0x18];
const LZ4_METHOD_RAW: u8 = 0x10;
const LZ4_METHOD_LZ4: u8 = 0x20;

/// Read-only Anvil `.mca` region reader backed by positional `pread` (`FileExt::read_at`).
pub struct RegionFile {
    file: File,
    locations: [(u32, u8); TABLE_ENTRIES],
    timestamps: [u32; TABLE_ENTRIES],
    timestamp_bytes: [u8; 4096],
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        match file.read_at(&mut buf[done..], offset + done as u64) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected eof while reading region file",
                ));
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_decoder_limited(reader: impl Read, label: &str) -> Result<Vec<u8>, AnvilError> {
    let mut out = Vec::new();
    reader
        .take((MAX_CHUNK_DECOMPRESSED_BYTES + 1) as u64)
        .read_to_end(&mut out)
        .map_err(|e| AnvilError::InvalidChunkData(format!("{label} decode failed: {e}")))?;
    if out.len() > MAX_CHUNK_DECOMPRESSED_BYTES {
        return Err(AnvilError::InvalidChunkData(format!(
            "{label} decompressed payload exceeds limit"
        )));
    }
    Ok(out)
}

fn decompress_lz4_java_blocks(payload: &[u8]) -> Result<Vec<u8>, AnvilError> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < payload.len() {
        if pos + 21 > payload.len() || &payload[pos..pos + 8] != LZ4_BLOCK_MAGIC {
            return Err(AnvilError::InvalidChunkData(
                "truncated or invalid LZ4Block header".into(),
            ));
        }
        let token = payload[pos + 8];
        let compressed_len =
            u32::from_le_bytes(payload[pos + 9..pos + 13].try_into().unwrap()) as usize;
        let decompressed_len =
            u32::from_le_bytes(payload[pos + 13..pos + 17].try_into().unwrap()) as usize;
        // Bytes pos+17..pos+21 are the XXHash32 block checksum.
        pos += 21;

        if compressed_len == 0 {
            if decompressed_len == 0 {
                break;
            }
            return Err(AnvilError::InvalidChunkData(
                "LZ4Block zero compressed_len with non-zero decompressed_len".into(),
            ));
        }
        if decompressed_len > MAX_CHUNK_DECOMPRESSED_BYTES
            || out.len().saturating_add(decompressed_len) > MAX_CHUNK_DECOMPRESSED_BYTES
        {
            return Err(AnvilError::InvalidChunkData(
                "LZ4Block decompressed payload exceeds limit".into(),
            ));
        }
        if pos + compressed_len > payload.len() {
            return Err(AnvilError::InvalidChunkData(
                "truncated LZ4Block payload".into(),
            ));
        }

        let block = &payload[pos..pos + compressed_len];
        pos += compressed_len;

        match token & 0xF0 {
            LZ4_METHOD_RAW => {
                if compressed_len != decompressed_len {
                    return Err(AnvilError::InvalidChunkData(
                        "LZ4Block raw block length mismatch".into(),
                    ));
                }
                out.extend_from_slice(block);
            }
            LZ4_METHOD_LZ4 => {
                let decoded = lz4_flex::block::decompress(block, decompressed_len).map_err(|e| {
                    AnvilError::InvalidChunkData(format!("LZ4Block lz4 decode failed: {e}"))
                })?;
                if decoded.len() != decompressed_len {
                    return Err(AnvilError::InvalidChunkData(
                        "LZ4Block decompressed length mismatch".into(),
                    ));
                }
                out.extend_from_slice(&decoded);
            }
            method => {
                return Err(AnvilError::InvalidChunkData(format!(
                    "unsupported LZ4Block method: {method:#x}"
                )));
            }
        }
    }
    Ok(out)
}

fn decompress_lz4(payload: &[u8]) -> Result<Vec<u8>, AnvilError> {
    if payload.starts_with(LZ4_BLOCK_MAGIC) {
        return decompress_lz4_java_blocks(payload);
    }
    if payload.starts_with(&LZ4_FRAME_MAGIC) {
        return read_decoder_limited(lz4_flex::frame::FrameDecoder::new(payload), "lz4 frame");
    }
    if let Some(len_bytes) = payload.get(0..4) {
        let hinted = u32::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        let ok = (hinted <= MAX_CHUNK_DECOMPRESSED_BYTES)
            .then(|| lz4_flex::block::decompress_size_prepended(payload).ok())
            .flatten();
        if let Some(out) = ok {
            return Ok(out);
        }
    }
    lz4_flex::block::decompress(payload, 1024 * 1024)
        .map_err(|e| AnvilError::InvalidChunkData(format!("lz4 block decode failed: {e}")))
}

fn decompress_payload(compression: u8, payload: &[u8]) -> Result<Vec<u8>, AnvilError> {
    match compression {
        1 => read_decoder_limited(GzDecoder::new(payload), "gzip"),
        2 => read_decoder_limited(ZlibDecoder::new(payload), "zlib"),
        3 => Ok(payload.to_vec()),
        4 => decompress_lz4(payload),
        other => Err(AnvilError::InvalidCompression(other)),
    }
}

impl RegionFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AnvilError> {
        let file = File::open(path)?;
        let mut header = [0u8; HEADER_BYTES];
        if let Err(e) = read_exact_at(&file, &mut header, 0) {
            return if e.kind() == ErrorKind::UnexpectedEof {
                Err(AnvilError::InvalidHeader)
            } else {
                Err(AnvilError::Io(e))
            };
        }

        let mut locations = [(0u32, 0u8); TABLE_ENTRIES];
        let mut timestamps = [0u32; TABLE_ENTRIES];
        for (i, (loc, ts)) in locations.iter_mut().zip(timestamps.iter_mut()).enumerate() {
            let off = i * 4;
            let raw_loc = u32::from_be_bytes(header[off..off + 4].try_into().unwrap());
            *loc = (raw_loc >> 8, (raw_loc & 0xFF) as u8);
            let ts_off = 4096 + off;
            *ts = u32::from_be_bytes(header[ts_off..ts_off + 4].try_into().unwrap());
        }

        let mut timestamp_bytes = [0u8; 4096];
        timestamp_bytes.copy_from_slice(&header[4096..8192]);

        Ok(Self {
            file,
            locations,
            timestamps,
            timestamp_bytes,
        })
    }

    #[inline]
    fn chunk_index(lx: u8, lz: u8) -> Option<usize> {
        if lx < 32 && lz < 32 {
            Some(lx as usize + (lz as usize) * 32)
        } else {
            None
        }
    }

    #[must_use]
    pub fn chunk_present(&self, lx: u8, lz: u8) -> bool {
        Self::chunk_index(lx, lz).is_some_and(|idx| {
            let (offset_sectors, sector_count) = self.locations[idx];
            offset_sectors >= 2 && sector_count > 0
        })
    }

    #[must_use]
    pub fn location(&self, lx: u8, lz: u8) -> Option<(u32, u8)> {
        Self::chunk_index(lx, lz).and_then(|idx| {
            let entry = self.locations[idx];
            (entry.0 >= 2 && entry.1 > 0).then_some(entry)
        })
    }

    #[must_use]
    pub fn chunk_timestamp(&self, lx: u8, lz: u8) -> u32 {
        Self::chunk_index(lx, lz).map_or(0, |idx| self.timestamps[idx])
    }

    #[must_use]
    pub fn timestamps(&self) -> &[u32; TABLE_ENTRIES] {
        &self.timestamps
    }

    #[must_use]
    pub fn timestamp_bytes(&self) -> &[u8; 4096] {
        &self.timestamp_bytes
    }

    pub fn read_chunk_raw(&self, lx: u8, lz: u8) -> Result<Option<Vec<u8>>, AnvilError> {
        let Some(idx) = Self::chunk_index(lx, lz) else {
            return Err(AnvilError::InvalidChunkData(format!(
                "local chunk coords out of range: ({lx}, {lz})"
            )));
        };
        let (offset_sectors, sector_count) = self.locations[idx];
        if offset_sectors == 0 || sector_count == 0 {
            return Ok(None);
        }
        if offset_sectors < 2 {
            return Err(AnvilError::InvalidChunkData(format!(
                "chunk ({lx}, {lz}) offset sector {offset_sectors} overlaps header"
            )));
        }

        let byte_offset = u64::from(offset_sectors) * SECTOR_BYTES;
        let mut chunk_hdr = [0u8; 5];
        read_exact_at(&self.file, &mut chunk_hdr, byte_offset).map_err(|e| {
            if e.kind() == ErrorKind::UnexpectedEof {
                AnvilError::InvalidChunkData(format!("truncated chunk header at ({lx}, {lz})"))
            } else {
                AnvilError::Io(e)
            }
        })?;

        let length = u32::from_be_bytes(chunk_hdr[0..4].try_into().unwrap()) as usize;
        let compression = chunk_hdr[4];
        if compression & 0x80 != 0 {
            return Err(AnvilError::ExternalChunkUnsupported);
        }
        if length == 0 || length > MAX_CHUNK_COMPRESSED_BYTES {
            return Err(AnvilError::InvalidChunkData(format!(
                "invalid chunk payload length {length} at ({lx}, {lz})"
            )));
        }

        let payload_len = length - 1;
        let mut payload = vec![0u8; payload_len];
        read_exact_at(&self.file, &mut payload, byte_offset + 5).map_err(|e| {
            if e.kind() == ErrorKind::UnexpectedEof {
                AnvilError::InvalidChunkData(format!("truncated chunk payload at ({lx}, {lz})"))
            } else {
                AnvilError::Io(e)
            }
        })?;

        decompress_payload(compression, &payload).map(Some)
    }

    pub fn read_chunk(&self, lx: u8, lz: u8) -> Result<Option<ChunkData>, AnvilError> {
        self.read_chunk_raw(lx, lz)?
            .map(|raw| ChunkData::from_nbt_bytes(&raw))
            .transpose()
    }
}

fn parse_region_filename(name: &str) -> Option<(i32, i32)> {
    let stem = name.strip_prefix("r.")?.strip_suffix(".mca")?;
    let (rx_str, rz_str) = stem.split_once('.')?;
    let rx = rx_str.parse::<i32>().ok()?;
    let rz = rz_str.parse::<i32>().ok()?;
    Some((rx, rz))
}

pub fn list_regions(
    world_dir: &Path,
    dim: &DimensionId,
) -> Result<Vec<(i32, i32, PathBuf)>, AnvilError> {
    let dir = dim.region_dir(world_dir);
    let entries = match std::fs::read_dir(&dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(AnvilError::Io(e)),
    };

    let mut regions = Vec::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((rx, rz)) = parse_region_filename(name) else {
            continue;
        };
        if entry.file_type()?.is_file() {
            regions.push((rx, rz, path));
        }
    }
    regions.sort_by_key(|(rx, rz, _)| (*rx, *rz));
    Ok(regions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::{GzEncoder, ZlibEncoder};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "hoshisora_mc_anvil_{prefix}_{}_{seq}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn build_mca(chunks: &[(u8, u8, u32, u8, Vec<u8>)]) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_BYTES];
        for &(lx, lz, ts, compression, ref payload) in chunks {
            let idx = lx as usize + (lz as usize) * 32;
            let sector_offset = (buf.len() / 4096) as u32;
            let length = (1 + payload.len()) as u32;
            let total_bytes = 4 + 1 + payload.len();
            let sector_count = total_bytes.div_ceil(4096) as u8;

            buf.extend_from_slice(&length.to_be_bytes());
            buf.push(compression);
            buf.extend_from_slice(payload);
            let rem = buf.len() % 4096;
            if rem != 0 {
                buf.resize(buf.len() + (4096 - rem), 0);
            }

            let loc = (sector_offset << 8) | u32::from(sector_count);
            buf[idx * 4..idx * 4 + 4].copy_from_slice(&loc.to_be_bytes());
            let ts_off = 4096 + idx * 4;
            buf[ts_off..ts_off + 4].copy_from_slice(&ts.to_be_bytes());
        }
        buf
    }

    fn encode_lz4_java_block(out: &mut Vec<u8>, method: u8, data: &[u8]) {
        let compressed = if method == LZ4_METHOD_RAW {
            data.to_vec()
        } else {
            lz4_flex::block::compress(data)
        };
        out.extend_from_slice(LZ4_BLOCK_MAGIC);
        out.push(method | 0x06);
        out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&compressed);
    }

    #[test]
    fn region_file_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RegionFile>();
    }

    #[test]
    fn synthetic_mca_supports_all_compressions_and_rejects_errors() {
        let dir = TempDir::new("synth");
        let path = dir.0.join("r.0.0.mca");

        let payload_gz = b"hello gzip anvil chunk payload";
        let mut gz_enc = GzEncoder::new(Vec::new(), Compression::default());
        gz_enc.write_all(payload_gz).unwrap();
        let gz_bytes = gz_enc.finish().unwrap();

        let payload_zlib = b"hello zlib anvil chunk payload";
        let mut zlib_enc = ZlibEncoder::new(Vec::new(), Compression::default());
        zlib_enc.write_all(payload_zlib).unwrap();
        let zlib_bytes = zlib_enc.finish().unwrap();

        let payload_raw = b"hello uncompressed anvil chunk payload".to_vec();

        let part1 = b"LZ4Block part one repeated repeated repeated ";
        let part2 = b"part two raw";
        let mut lz4_java = Vec::new();
        encode_lz4_java_block(&mut lz4_java, LZ4_METHOD_LZ4, part1);
        encode_lz4_java_block(&mut lz4_java, LZ4_METHOD_RAW, part2);
        // Standard LZ4BlockOutputStream EOF marker: compressed_len = 0, decompressed_len = 0.
        lz4_java.extend_from_slice(LZ4_BLOCK_MAGIC);
        lz4_java.push(LZ4_METHOD_RAW);
        lz4_java.extend_from_slice(&0u32.to_le_bytes());
        lz4_java.extend_from_slice(&0u32.to_le_bytes());
        lz4_java.extend_from_slice(&0u32.to_le_bytes());

        let payload_frame = b"hello lz4 frame chunk payload";
        let mut frame_bytes = Vec::new();
        {
            let mut enc = lz4_flex::frame::FrameEncoder::new(&mut frame_bytes);
            enc.write_all(payload_frame).unwrap();
            enc.finish().unwrap();
        }

        let mca = build_mca(&[
            (0, 0, 1001, 1, gz_bytes),
            (1, 0, 1002, 2, zlib_bytes),
            (0, 1, 1003, 3, payload_raw.clone()),
            (2, 3, 1004, 4, lz4_java),
            (4, 4, 1005, 4, frame_bytes),
            (6, 6, 1006, 0x82, Vec::new()),
            (7, 7, 1007, 99, vec![1, 2, 3]),
        ]);
        std::fs::write(&path, mca).unwrap();

        let region = RegionFile::open(&path).unwrap();
        assert!(region.chunk_present(0, 0));
        assert!(!region.chunk_present(5, 5));
        assert!(!region.chunk_present(32, 0));
        assert_eq!(region.chunk_timestamp(2, 3), 1004);
        assert_eq!(
            &region.timestamp_bytes()[0..4],
            &1001u32.to_be_bytes()
        );

        assert_eq!(
            region.read_chunk_raw(0, 0).unwrap().as_deref(),
            Some(&payload_gz[..])
        );
        assert_eq!(
            region.read_chunk_raw(1, 0).unwrap().as_deref(),
            Some(&payload_zlib[..])
        );
        assert_eq!(
            region.read_chunk_raw(0, 1).unwrap().as_deref(),
            Some(&payload_raw[..])
        );
        let mut expected_lz4_java = part1.to_vec();
        expected_lz4_java.extend_from_slice(part2);
        assert_eq!(
            region.read_chunk_raw(2, 3).unwrap().as_deref(),
            Some(&expected_lz4_java[..])
        );
        assert_eq!(
            region.read_chunk_raw(4, 4).unwrap().as_deref(),
            Some(&payload_frame[..])
        );
        assert_eq!(region.read_chunk_raw(5, 5).unwrap(), None);

        assert!(matches!(
            region.read_chunk_raw(6, 6),
            Err(AnvilError::ExternalChunkUnsupported)
        ));
        assert!(matches!(
            region.read_chunk_raw(7, 7),
            Err(AnvilError::InvalidCompression(99))
        ));

        let empty_path = dir.0.join("empty.mca");
        std::fs::write(&empty_path, [0u8; 100]).unwrap();
        assert!(matches!(
            RegionFile::open(&empty_path),
            Err(AnvilError::InvalidHeader)
        ));
    }

    #[test]
    fn list_regions_parses_modern_and_legacy_layouts() {
        let dir = TempDir::new("list");
        let ow_dir = dir.0.join("dimensions/minecraft/overworld/region");
        std::fs::create_dir_all(&ow_dir).unwrap();
        std::fs::write(ow_dir.join("r.0.0.mca"), []).unwrap();
        std::fs::write(ow_dir.join("r.-1.2.mca"), []).unwrap();
        std::fs::write(ow_dir.join("r.bad.0.mca"), []).unwrap();
        std::fs::write(ow_dir.join("notes.txt"), []).unwrap();
        std::fs::create_dir_all(ow_dir.join("r.1.1.mca")).unwrap();

        let nether_dir = dir.0.join("DIM-1/region");
        std::fs::create_dir_all(&nether_dir).unwrap();
        std::fs::write(nether_dir.join("r.-2.-3.mca"), []).unwrap();

        let ow = list_regions(&dir.0, &DimensionId::Overworld).unwrap();
        assert_eq!(
            ow,
            vec![
                (-1, 2, ow_dir.join("r.-1.2.mca")),
                (0, 0, ow_dir.join("r.0.0.mca")),
            ]
        );

        let nether = list_regions(&dir.0, &DimensionId::TheNether).unwrap();
        assert_eq!(nether, vec![(-2, -3, nether_dir.join("r.-2.-3.mca"))]);

        let end = list_regions(&dir.0, &DimensionId::TheEnd).unwrap();
        assert!(end.is_empty());
    }

    #[test]
    fn reads_real_hoshisora_overworld_r_0_0() {
        let mca_path = Path::new(
            "/home/nnaup/Server/Game/Hoshisora_26.2/world/dimensions/minecraft/overworld/region/r.0.0.mca",
        );
        if !mca_path.exists() {
            return;
        }
        let region = RegionFile::open(mca_path).unwrap();
        assert!(region.chunk_present(0, 0));
        let chunk = region
            .read_chunk(0, 0)
            .unwrap()
            .expect("chunk (0, 0) should be present");
        assert_eq!(chunk.data_version, 4903);
        assert!(chunk.is_full());
        assert!(!chunk.sections.is_empty());
        assert!(chunk.block_at(0, 62, 0).is_some());
        assert!(chunk.biome_at(0, 62, 0).is_some());
        assert_eq!(chunk.sky_light_at(0, 80, 0), 15);

        let world_dir = Path::new("/home/nnaup/Server/Game/Hoshisora_26.2/world");
        let regions = list_regions(world_dir, &DimensionId::Overworld).unwrap();
        assert!(!regions.is_empty());
    }
}
