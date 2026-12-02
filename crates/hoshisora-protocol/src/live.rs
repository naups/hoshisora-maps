use crate::{DimensionId, ProtocolError};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const MAX_COMPANION_FRAME_BYTES: usize = 4 * 1024 * 1024;
pub const WS_OPCODE_SNAPSHOT: u8 = 0x01;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct WorldBorderInfo {
    pub center_x: f64,
    pub center_z: f64,
    pub size: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct SpawnPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LivePlayer {
    pub uuid: Uuid,
    pub name: String,
    pub dimension: DimensionId,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32,
    pub pitch: f32,
    #[serde(default)]
    pub skin_hash: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CompanionFrame {
    Hello {
        protocol_version: u32,
        world_border: WorldBorderInfo,
        spawn: SpawnPos,
    },
    TickSnapshot {
        tick: u64,
        players: Vec<LivePlayer>,
        markers_revision: u64,
    },
}

pub fn encode_companion_frame(frame: &CompanionFrame) -> Result<Vec<u8>, ProtocolError> {
    let payload = serde_json::to_vec(frame)?;
    if payload.len() > MAX_COMPANION_FRAME_BYTES {
        return Err(ProtocolError::TooLarge(payload.len()));
    }
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn decode_companion_frame(bytes: &[u8]) -> Result<CompanionFrame, ProtocolError> {
    if bytes.len() > MAX_COMPANION_FRAME_BYTES {
        return Err(ProtocolError::TooLarge(bytes.len()));
    }
    Ok(serde_json::from_slice(bytes)?)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserPlayer {
    pub uuid: Uuid,
    pub name: String,
    pub dimension: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub skin_hash: Option<String>,
}

impl From<&LivePlayer> for BrowserPlayer {
    fn from(p: &LivePlayer) -> Self {
        Self {
            uuid: p.uuid,
            name: p.name.clone(),
            dimension: p.dimension.slug(),
            x: p.x,
            y: p.y,
            z: p.z,
            yaw: p.yaw,
            pitch: p.pitch,
            skin_hash: p.skin_hash.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserLiveEvent {
    pub tick: u64,
    pub markers_revision: u64,
    pub players: Vec<BrowserPlayer>,
}

impl BrowserLiveEvent {
    /// Encodes as compact binary WebSocket frame:
    /// `[opcode: u8][tick: u64 LE][markers_rev: u64 LE][count: u16 LE]`
    /// per player: `[uuid: 16B][dim: u8][x,y,z: 3*f32 LE][yaw_q,pitch_q: 2*i16 LE][name_len: u8][name][hash_len: u8][hash]`
    #[must_use]
    pub fn encode_ws_binary(&self) -> Vec<u8> {
        let count = self.players.len().min(u16::MAX as usize);
        let mut out = Vec::with_capacity(19 + count * 40);
        out.push(WS_OPCODE_SNAPSHOT);
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.markers_revision.to_le_bytes());
        out.extend_from_slice(&(count as u16).to_le_bytes());
        for p in self.players.iter().take(count) {
            out.extend_from_slice(p.uuid.as_bytes());
            out.push(DimensionId::from_str_loose(&p.dimension).wire_code());
            out.extend_from_slice(&p.x.to_le_bytes());
            out.extend_from_slice(&p.y.to_le_bytes());
            out.extend_from_slice(&p.z.to_le_bytes());
            let yaw_q = ((p.yaw.rem_euclid(360.0) / 360.0) * 32767.0).round() as i16;
            let pitch_q = ((p.pitch.clamp(-90.0, 90.0) / 90.0) * 32767.0).round() as i16;
            out.extend_from_slice(&yaw_q.to_le_bytes());
            out.extend_from_slice(&pitch_q.to_le_bytes());
            let name_bytes = p.name.as_bytes();
            let nlen = name_bytes.len().min(u8::MAX as usize);
            out.push(nlen as u8);
            out.extend_from_slice(&name_bytes[..nlen]);
            let hash_bytes = p.skin_hash.as_deref().unwrap_or("").as_bytes();
            let hlen = hash_bytes.len().min(u8::MAX as usize);
            out.push(hlen as u8);
            out.extend_from_slice(&hash_bytes[..hlen]);
        }
        out
    }

    pub fn decode_ws_binary(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < 19 {
            return Err(ProtocolError::UnexpectedEof);
        }
        if buf[0] != WS_OPCODE_SNAPSHOT {
            return Err(ProtocolError::InvalidData(format!("unknown opcode {}", buf[0])));
        }
        let tick = u64::from_le_bytes(buf[1..9].try_into().unwrap());
        let markers_revision = u64::from_le_bytes(buf[9..17].try_into().unwrap());
        let count = u16::from_le_bytes(buf[17..19].try_into().unwrap()) as usize;
        let mut pos = 19usize;
        let mut players = Vec::with_capacity(count);
        for _ in 0..count {
            if pos + 33 > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let uuid = Uuid::from_bytes(buf[pos..pos + 16].try_into().unwrap());
            let dim = DimensionId::from_wire_code(buf[pos + 16]).slug();
            let x = f32::from_le_bytes(buf[pos + 17..pos + 21].try_into().unwrap());
            let y = f32::from_le_bytes(buf[pos + 21..pos + 25].try_into().unwrap());
            let z = f32::from_le_bytes(buf[pos + 25..pos + 29].try_into().unwrap());
            let yaw_q = i16::from_le_bytes(buf[pos + 29..pos + 31].try_into().unwrap());
            let pitch_q = i16::from_le_bytes(buf[pos + 31..pos + 33].try_into().unwrap());
            pos += 33;
            let nlen = *buf.get(pos).ok_or(ProtocolError::UnexpectedEof)? as usize;
            pos += 1;
            if pos + nlen > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let name = String::from_utf8(buf[pos..pos + nlen].to_vec())
                .map_err(|e| ProtocolError::InvalidData(e.to_string()))?;
            pos += nlen;
            let hlen = *buf.get(pos).ok_or(ProtocolError::UnexpectedEof)? as usize;
            pos += 1;
            if pos + hlen > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let skin_hash = if hlen == 0 {
                None
            } else {
                Some(
                    String::from_utf8(buf[pos..pos + hlen].to_vec())
                        .map_err(|e| ProtocolError::InvalidData(e.to_string()))?,
                )
            };
            pos += hlen;
            players.push(BrowserPlayer {
                uuid,
                name,
                dimension: dim,
                x,
                y,
                z,
                yaw: (yaw_q as f32 / 32767.0) * 360.0,
                pitch: (pitch_q as f32 / 32767.0) * 90.0,
                skin_hash,
            });
        }
        Ok(Self {
            tick,
            markers_revision,
            players,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companion_frame_framing_roundtrip() {
        let frame = CompanionFrame::Hello {
            protocol_version: 1,
            world_border: WorldBorderInfo {
                center_x: 0.0,
                center_z: 0.0,
                size: 10000.0,
            },
            spawn: SpawnPos { x: 10, y: 64, z: -20 },
        };
        let framed = encode_companion_frame(&frame).unwrap();
        let len = u32::from_be_bytes(framed[..4].try_into().unwrap()) as usize;
        assert_eq!(len, framed.len() - 4);
        assert_eq!(decode_companion_frame(&framed[4..]).unwrap(), frame);
    }

    #[test]
    fn browser_ws_binary_roundtrip() {
        let ev = BrowserLiveEvent {
            tick: 12345,
            markers_revision: 3,
            players: vec![BrowserPlayer {
                uuid: Uuid::from_u128(0x11223344556677889900aabbccddeeff),
                name: "Nnaup".into(),
                dimension: "the_nether".into(),
                x: 123.5,
                y: 64.0,
                z: -456.25,
                yaw: 180.0,
                pitch: -15.0,
                skin_hash: Some("deadbeef".into()),
            }],
        };
        let bin = ev.encode_ws_binary();
        let dec = BrowserLiveEvent::decode_ws_binary(&bin).unwrap();
        assert_eq!(dec.tick, ev.tick);
        assert_eq!(dec.players.len(), 1);
        assert_eq!(dec.players[0].name, "Nnaup");
        assert_eq!(dec.players[0].dimension, "the_nether");
        assert_eq!(dec.players[0].skin_hash.as_deref(), Some("deadbeef"));
        assert!((dec.players[0].yaw - 180.0).abs() < 0.05);
    }
}
