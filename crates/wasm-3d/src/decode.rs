use hoshisora_protocol::{FilteredChunkShell, H3D1_MAGIC, LodSection, ProtocolError};
use ruzstd::decoding::StreamingDecoder;
use std::io::Read;
use thiserror::Error;

pub const H3DB_MAGIC: [u8; 4] = *b"H3DB";

#[derive(Debug, Error)]
pub enum Wasm3dError {
    #[error("zstd decode error: {0}")]
    Zstd(String),
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("invalid chunk payload magic")]
    InvalidMagic,
    #[error("unexpected end of chunk payload")]
    UnexpectedEof,
    #[error("LOD section ({level}, {sx}, {sz}) not in cache")]
    LodNotCached { level: u8, sx: i32, sz: i32 },
}

/// Decompresses a Zstandard-compressed frame using pure-Rust `ruzstd`.
pub fn decompress_zstd(bytes: &[u8]) -> Result<Vec<u8>, Wasm3dError> {
    if bytes.is_empty() {
        return Err(Wasm3dError::Zstd("empty zstd payload".into()));
    }
    let mut decoder =
        StreamingDecoder::new(bytes).map_err(|err| Wasm3dError::Zstd(err.to_string()))?;
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|err| Wasm3dError::Zstd(err.to_string()))?;
    Ok(out)
}

/// Decodes either a single `H3D1` chunk shell or an `H3DB` batch of `H3D1` chunk shells.
pub fn decode_chunk_payload(raw: &[u8]) -> Result<Vec<FilteredChunkShell>, Wasm3dError> {
    if raw.len() < 4 {
        return Err(Wasm3dError::UnexpectedEof);
    }
    match &raw[0..4] {
        magic if magic == H3D1_MAGIC => Ok(vec![FilteredChunkShell::decode(raw)?]),
        magic if magic == H3DB_MAGIC => {
            if raw.len() < 6 {
                return Err(Wasm3dError::UnexpectedEof);
            }
            let count = usize::from(u16::from_le_bytes([raw[4], raw[5]]));
            let mut pos = 6usize;
            let mut shells = Vec::with_capacity(count);
            for _ in 0..count {
                if pos + 4 > raw.len() {
                    return Err(Wasm3dError::UnexpectedEof);
                }
                let len = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let end = pos.checked_add(len).ok_or(Wasm3dError::UnexpectedEof)?;
                if end > raw.len() {
                    return Err(Wasm3dError::UnexpectedEof);
                }
                shells.push(FilteredChunkShell::decode(&raw[pos..end])?);
                pos = end;
            }
            Ok(shells)
        }
        _ => Err(Wasm3dError::InvalidMagic),
    }
}

/// Decodes an `HLOD` binary section payload.
pub fn decode_lod_payload(raw: &[u8]) -> Result<LodSection, Wasm3dError> {
    Ok(LodSection::decode(raw)?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use hoshisora_protocol::{FilteredSection, LOD_FLAG_OPAQUE, LOD_SECTION_XZ, LOD_SLICE_Y, LodMaterial, LodSlice};

    /// Wraps `payload` in a valid RFC 8878 Zstandard frame using raw (uncompressed) blocks.
    pub(crate) fn wrap_zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
        const MAX_BLOCK: usize = 128 * 1024;
        let mut out = Vec::with_capacity(payload.len() + 16);
        out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]); // Zstd magic
        out.push(0x00); // FHD: Window Descriptor present, no checksum, no dict
        out.push(0x58); // Window size = 2 MiB

        if payload.is_empty() {
            out.extend_from_slice(&[0x01, 0x00, 0x00]); // last=1, type=raw(0), size=0
            return out;
        }
        let chunks: Vec<&[u8]> = payload.chunks(MAX_BLOCK).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let last = u32::from(idx + 1 == chunks.len());
            let hdr = last | ((chunk.len() as u32) << 3);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(chunk);
        }
        out
    }

    pub(crate) fn encode_h3db(chunks: &[FilteredChunkShell]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&H3DB_MAGIC);
        out.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
        for c in chunks {
            let enc = c.encode().unwrap();
            out.extend_from_slice(&(enc.len() as u32).to_le_bytes());
            out.extend_from_slice(&enc);
        }
        out
    }

    fn sample_shell(cx: i32, cz: i32, fill_id: u16) -> FilteredChunkShell {
        FilteredChunkShell {
            cx,
            cz,
            min_section: 0,
            sections: vec![FilteredSection {
                y: 0,
                palette: vec![0, fill_id],
                block_indices: vec![1; 4096],
                skylight: vec![0xFF; 2048],
                blocklight: Vec::new(),
                biome_tints: vec![0x79C05A; 64],
            }],
        }
    }

    #[test]
    fn decompress_zstd_real_compressed_frame() {
        // Real `zstd -3` compressed payload for `b"H3D1-compressed-test-".repeat(8)`
        const COMPRESSED: &[u8] = &[
            40, 181, 47, 253, 4, 88, 229, 0, 0, 168, 72, 51, 68, 49, 45, 99, 111, 109, 112, 114,
            101, 115, 115, 101, 100, 45, 116, 101, 115, 116, 45, 1, 0, 33, 72, 77, 38, 98, 145,
            158, 162,
        ];
        let decompressed = decompress_zstd(COMPRESSED).unwrap();
        assert_eq!(decompressed, b"H3D1-compressed-test-".repeat(8));
    }

    #[test]
    fn decode_h3d1_and_h3db_over_zstd() {
        let s1 = sample_shell(-3, 7, 2);
        let s2 = sample_shell(-2, 7, 3);

        let z1 = wrap_zstd_raw_frame(&s1.encode().unwrap());
        let raw1 = decompress_zstd(&z1).unwrap();
        assert_eq!(decode_chunk_payload(&raw1).unwrap(), vec![s1.clone()]);

        let zb = wrap_zstd_raw_frame(&encode_h3db(&[s1.clone(), s2.clone()]));
        let rawb = decompress_zstd(&zb).unwrap();
        assert_eq!(decode_chunk_payload(&rawb).unwrap(), vec![s1, s2]);
    }

    #[test]
    fn decode_rejects_bad_and_truncated_inputs() {
        assert!(matches!(decompress_zstd(&[]), Err(Wasm3dError::Zstd(_))));
        assert!(matches!(
            decompress_zstd(b"not-zstd"),
            Err(Wasm3dError::Zstd(_))
        ));
        assert!(matches!(
            decode_chunk_payload(b"BAD!"),
            Err(Wasm3dError::InvalidMagic)
        ));
        assert!(matches!(
            decode_chunk_payload(b"H3D"),
            Err(Wasm3dError::UnexpectedEof)
        ));
        assert!(matches!(
            decode_chunk_payload(b"H3DB\x01\x00\x10\x00\x00\x00abc"),
            Err(Wasm3dError::UnexpectedEof)
        ));
    }

    #[test]
    fn decode_hlod_over_zstd_and_rejects_bad_inputs() {
        let section = LodSection {
            level: 1,
            sx: -2,
            sz: 5,
            materials: vec![LodMaterial {
                top_rgb: [90, 170, 60],
                side_rgb: [110, 80, 50],
                alpha: 255,
                flags: LOD_FLAG_OPAQUE,
            }],
            slices: vec![LodSlice {
                slice_y: 2,
                voxel_indices: vec![2; LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y],
                light: Vec::new(),
                top_heights: vec![1; LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y],
            }],
        };
        let zst = wrap_zstd_raw_frame(&section.encode().unwrap());
        let raw = decompress_zstd(&zst).unwrap();
        assert_eq!(decode_lod_payload(&raw).unwrap(), section);
        assert!(matches!(
            decode_lod_payload(b"BAD!"),
            Err(Wasm3dError::Protocol(ProtocolError::InvalidMagic))
        ));
        assert!(matches!(
            decode_lod_payload(b"HL"),
            Err(Wasm3dError::Protocol(ProtocolError::UnexpectedEof))
        ));
    }
}
