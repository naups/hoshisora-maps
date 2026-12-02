use hoshisora_protocol::{
    BrowserLiveEvent, BrowserPlayer, CompanionFrame, MAX_COMPANION_FRAME_BYTES, SpawnPos,
    WorldBorderInfo, decode_companion_frame,
};
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

const BROADCAST_CAPACITY: usize = 64;

#[derive(Debug, Clone, Default)]
pub struct LiveSnapshotData {
    pub world_border: WorldBorderInfo,
    pub spawn: SpawnPos,
    pub markers_revision: u64,
    pub latest_event: Option<BrowserLiveEvent>,
}

pub struct LiveStateInner {
    pub snapshot: RwLock<LiveSnapshotData>,
    pub tx: broadcast::Sender<BrowserLiveEvent>,
}

pub type SharedLiveState = Arc<LiveStateInner>;

impl LiveStateInner {
    #[must_use]
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            snapshot: RwLock::new(LiveSnapshotData::default()),
            tx,
        }
    }

    #[must_use]
    pub fn new_shared() -> SharedLiveState {
        Arc::new(Self::new())
    }

    pub fn apply_frame(&self, frame: CompanionFrame) {
        match frame {
            CompanionFrame::Hello {
                protocol_version: _,
                world_border,
                spawn,
            } => {
                let mut guard = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
                guard.world_border = world_border;
                guard.spawn = spawn;
            }
            CompanionFrame::TickSnapshot {
                tick,
                players,
                markers_revision,
            } => {
                let ev = BrowserLiveEvent {
                    tick,
                    markers_revision,
                    players: players.iter().map(BrowserPlayer::from).collect(),
                };
                {
                    let mut guard = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
                    guard.markers_revision = markers_revision;
                    guard.latest_event = Some(ev.clone());
                }
                let _ = self.tx.send(ev);
            }
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> LiveSnapshotData {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<BrowserLiveEvent> {
        self.tx.subscribe()
    }
}

impl Default for LiveStateInner {
    fn default() -> Self {
        Self::new()
    }
}

/// Binds a Unix domain socket listener with `0o600` permissions and ingests length-prefixed
/// companion frames into `state`.
pub fn spawn_uds_listener(
    socket_path: PathBuf,
    state: SharedLiveState,
) -> std::io::Result<JoinHandle<()>> {
    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    match std::fs::remove_file(&socket_path) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let listener = UnixListener::bind(&socket_path)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))?;
    }

    let handle = tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((stream, _)) => {
                    let st = Arc::clone(&state);
                    tokio::spawn(handle_client(stream, st));
                }
                Err(e) => {
                    tracing::warn!("live UDS accept error: {e}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    });

    Ok(handle)
}

async fn handle_client(mut stream: UnixStream, state: SharedLiveState) {
    let mut len_buf = [0u8; 4];
    loop {
        match stream.read_exact(&mut len_buf).await {
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => {
                tracing::debug!("UDS read length error: {e}");
                break;
            }
        }

        let len = u32::from_be_bytes(len_buf) as usize;
        if len == 0 || len > MAX_COMPANION_FRAME_BYTES {
            tracing::warn!("rejecting companion frame with invalid length {len}");
            break;
        }

        let mut payload = vec![0u8; len];
        if let Err(e) = stream.read_exact(&mut payload).await {
            tracing::debug!("UDS read payload error: {e}");
            break;
        }

        match decode_companion_frame(&payload) {
            Ok(frame) => state.apply_frame(frame),
            Err(e) => tracing::warn!("invalid companion frame payload: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hoshisora_protocol::{DimensionId, LivePlayer, encode_companion_frame};
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tokio::io::AsyncWriteExt;
    use uuid::Uuid;

    static SOCK_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "hoshisora_live_ingest_{label}_{}_{seq}",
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

    #[tokio::test]
    async fn uds_framing_roundtrip_and_oversize_rejection() {
        let dir = TempDir::new("roundtrip");
        let sock_path = dir.0.join("sub/live.sock");
        // Create stale file to verify cleanup before bind.
        std::fs::create_dir_all(sock_path.parent().unwrap()).unwrap();
        std::fs::write(&sock_path, b"stale").unwrap();

        let state = LiveStateInner::new_shared();
        let mut rx = state.subscribe();
        let handle = spawn_uds_listener(sock_path.clone(), Arc::clone(&state)).unwrap();

        let mode = std::fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // Oversized frame must be rejected and close that client stream cleanly.
        {
            let mut bad = UnixStream::connect(&sock_path).await.unwrap();
            let oversized = (MAX_COMPANION_FRAME_BYTES as u32 + 1).to_be_bytes();
            bad.write_all(&oversized).await.unwrap();
            let mut eof = [0u8; 1];
            let n = tokio::time::timeout(Duration::from_secs(2), bad.read(&mut eof))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(n, 0);
        }

        // Valid Hello + TickSnapshot round-trip.
        let mut client = UnixStream::connect(&sock_path).await.unwrap();
        let hello = CompanionFrame::Hello {
            protocol_version: 1,
            world_border: WorldBorderInfo {
                center_x: 100.0,
                center_z: -50.0,
                size: 8000.0,
            },
            spawn: SpawnPos {
                x: 12,
                y: 70,
                z: -34,
            },
        };
        client
            .write_all(&encode_companion_frame(&hello).unwrap())
            .await
            .unwrap();

        let snap = CompanionFrame::TickSnapshot {
            tick: 42,
            markers_revision: 7,
            players: vec![LivePlayer {
                uuid: Uuid::from_u128(0x0102030405060708090a0b0c0d0e0f10),
                name: "Nnaup".into(),
                dimension: DimensionId::TheNether,
                x: 10.5,
                y: 64.0,
                z: -20.25,
                yaw: 90.0,
                pitch: 0.0,
                skin_hash: Some("abcdef0123456789".into()),
            }],
        };
        client
            .write_all(&encode_companion_frame(&snap).unwrap())
            .await
            .unwrap();

        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ev.tick, 42);
        assert_eq!(ev.markers_revision, 7);
        assert_eq!(ev.players.len(), 1);
        assert_eq!(ev.players[0].dimension, "the_nether");
        assert_eq!(ev.players[0].name, "Nnaup");

        let st = state.snapshot();
        assert_eq!(st.spawn, SpawnPos { x: 12, y: 70, z: -34 });
        assert_eq!(st.world_border.size, 8000.0);
        assert_eq!(st.markers_revision, 7);
        assert_eq!(st.latest_event, Some(ev));

        handle.abort();
    }
}
