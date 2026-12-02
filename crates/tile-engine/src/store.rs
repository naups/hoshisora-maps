use crate::TileError;
use hoshisora_protocol::DimensionId;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileRecord {
    pub layer: i32,
    pub z: i32,
    pub tx: i32,
    pub tz: i32,
    pub webp: Vec<u8>,
    pub hash: i64,
}

#[must_use]
pub fn db_path_for_dimension(data_dir: &Path, dim: &DimensionId) -> PathBuf {
    data_dir.join(format!("{}.tiles.db", dim.slug()))
}

pub struct TileStore {
    conn: Connection,
}

impl TileStore {
    pub fn open(path: &Path) -> Result<Self, TileError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA page_size = 4096;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;

             CREATE TABLE IF NOT EXISTS meta (
                 key TEXT PRIMARY KEY,
                 val BLOB NOT NULL
             );
             CREATE TABLE IF NOT EXISTS tiles (
                 layer INTEGER NOT NULL,
                 z     INTEGER NOT NULL,
                 tx    INTEGER NOT NULL,
                 tz    INTEGER NOT NULL,
                 webp  BLOB NOT NULL,
                 hash  INTEGER NOT NULL,
                 PRIMARY KEY (layer, z, tx, tz)
             ) WITHOUT ROWID;
             CREATE TABLE IF NOT EXISTS region_state (
                 rx INTEGER NOT NULL,
                 rz INTEGER NOT NULL,
                 chunk_timestamps BLOB NOT NULL,
                 PRIMARY KEY (rx, rz)
             ) WITHOUT ROWID;",
        )?;
        Ok(Self { conn })
    }

    pub fn get_region_timestamps(&self, rx: i32, rz: i32) -> Result<Option<Vec<u8>>, TileError> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT chunk_timestamps FROM region_state WHERE rx = ?1 AND rz = ?2")?;
        Ok(stmt
            .query_row(params![rx, rz], |row| row.get::<_, Vec<u8>>(0))
            .optional()?)
    }

    pub fn upsert_region_tiles(
        &mut self,
        rx: i32,
        rz: i32,
        chunk_timestamps: &[u8],
        tiles: &[TileRecord],
    ) -> Result<(), TileError> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "DELETE FROM tiles WHERE z = 0 AND tx = ?1 AND tz = ?2",
            params![rx, rz],
        )?;
        write_tile_records(&tx, tiles)?;
        tx.execute(
            "INSERT OR REPLACE INTO region_state (rx, rz, chunk_timestamps) VALUES (?1, ?2, ?3)",
            params![rx, rz, chunk_timestamps],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn upsert_tiles(&mut self, tiles: &[TileRecord]) -> Result<(), TileError> {
        self.apply_tile_changes(tiles, &[])
    }

    pub fn apply_tile_changes(
        &mut self,
        upserts: &[TileRecord],
        deletes: &[(i32, i32, i32, i32)],
    ) -> Result<(), TileError> {
        if upserts.is_empty() && deletes.is_empty() {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        if !deletes.is_empty() {
            let mut del_stmt = tx.prepare_cached(
                "DELETE FROM tiles WHERE layer = ?1 AND z = ?2 AND tx = ?3 AND tz = ?4",
            )?;
            for &(layer, z, x, tz) in deletes {
                del_stmt.execute(params![layer, z, x, tz])?;
            }
        }
        write_tile_records(&tx, upserts)?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_tile(
        &self,
        layer: i32,
        z: i32,
        tx: i32,
        tz: i32,
    ) -> Result<Option<(Vec<u8>, i64)>, TileError> {
        query_tile(&self.conn, layer, z, tx, tz)
    }

    pub fn set_meta(&self, key: &str, val: &[u8]) -> Result<(), TileError> {
        self.conn.execute(
            "INSERT OR REPLACE INTO meta (key, val) VALUES (?1, ?2)",
            params![key, val],
        )?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<Vec<u8>>, TileError> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT val FROM meta WHERE key = ?1")?;
        Ok(stmt
            .query_row(params![key], |row| row.get::<_, Vec<u8>>(0))
            .optional()?)
    }
}

pub struct ReadOnlyTilePool {
    conns: Vec<Mutex<Connection>>,
    next: AtomicUsize,
}

impl ReadOnlyTilePool {
    pub fn open(path: &Path, size: usize) -> Result<Self, TileError> {
        let count = size.max(1);
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut conns = Vec::with_capacity(count);
        for _ in 0..count {
            let conn = Connection::open_with_flags(path, flags)?;
            conn.execute_batch(
                "PRAGMA busy_timeout = 2000;
                 PRAGMA query_only = ON;",
            )?;
            conns.push(Mutex::new(conn));
        }
        Ok(Self {
            conns,
            next: AtomicUsize::new(0),
        })
    }

    pub fn get_tile(
        &self,
        layer: i32,
        z: i32,
        tx: i32,
        tz: i32,
    ) -> Result<Option<(Vec<u8>, i64)>, TileError> {
        let idx = self.next.fetch_add(1, Ordering::Relaxed) % self.conns.len();
        let conn = self.conns[idx]
            .lock()
            .map_err(|e| TileError::ThreadPool(format!("tile pool mutex poisoned: {e}")))?;
        query_tile(&conn, layer, z, tx, tz)
    }

    #[must_use]
    pub fn pool_size(&self) -> usize {
        self.conns.len()
    }
}

fn write_tile_records(tx: &rusqlite::Transaction<'_>, tiles: &[TileRecord]) -> Result<(), TileError> {
    if tiles.is_empty() {
        return Ok(());
    }
    let mut stmt = tx.prepare_cached(
        "INSERT OR REPLACE INTO tiles (layer, z, tx, tz, webp, hash) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?;
    for tile in tiles {
        stmt.execute(params![
            tile.layer, tile.z, tile.tx, tile.tz, tile.webp, tile.hash
        ])?;
    }
    Ok(())
}

fn query_tile(
    conn: &Connection,
    layer: i32,
    z: i32,
    tx: i32,
    tz: i32,
) -> Result<Option<(Vec<u8>, i64)>, TileError> {
    let mut stmt = conn.prepare_cached(
        "SELECT webp, hash FROM tiles WHERE layer = ?1 AND z = ?2 AND tx = ?3 AND tz = ?4",
    )?;
    Ok(stmt
        .query_row(params![layer, z, tx, tz], |row| {
            Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, i64>(1)?))
        })
        .optional()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_db_path(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "hoshisora_tile_store_{label}_{}_{seq}/tiles.db",
            std::process::id()
        ))
    }

    #[test]
    fn wal_store_and_readonly_pool_roundtrip() {
        let db_path = temp_db_path("roundtrip");
        let _ = std::fs::remove_dir_all(db_path.parent().unwrap());

        let mut store = TileStore::open(&db_path).unwrap();
        let journal_mode: String = store
            .conn
            .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(journal_mode.to_ascii_lowercase(), "wal");

        store.set_meta("version", b"1").unwrap();
        assert_eq!(store.get_meta("version").unwrap().as_deref(), Some(&b"1"[..]));
        assert_eq!(store.get_meta("missing").unwrap(), None);

        let ts = vec![42u8; 4096];
        let tile = TileRecord {
            layer: 0,
            z: 0,
            tx: -1,
            tz: 2,
            webp: vec![1, 2, 3, 4],
            hash: -123_456_789,
        };
        store
            .upsert_region_tiles(-1, 2, &ts, std::slice::from_ref(&tile))
            .unwrap();
        assert_eq!(
            store.get_region_timestamps(-1, 2).unwrap().as_deref(),
            Some(ts.as_slice())
        );
        assert_eq!(
            store.get_tile(0, 0, -1, 2).unwrap(),
            Some((vec![1, 2, 3, 4], -123_456_789))
        );

        // Concurrent read pool while writer stays open in WAL mode
        let pool = ReadOnlyTilePool::open(&db_path, 4).unwrap();
        assert_eq!(pool.pool_size(), 4);
        for _ in 0..8 {
            assert_eq!(
                pool.get_tile(0, 0, -1, 2).unwrap(),
                Some((vec![1, 2, 3, 4], -123_456_789))
            );
            assert_eq!(pool.get_tile(1, 0, -1, 2).unwrap(), None);
        }

        // Verify ReadOnlyTilePool rejects writes (query_only = ON / READ_ONLY)
        let conn = pool.conns[0].lock().unwrap();
        assert!(conn.execute("INSERT INTO meta (key, val) VALUES ('x', X'00')", []).is_err());

        drop(conn);
        drop(pool);
        drop(store);
        let _ = std::fs::remove_dir_all(db_path.parent().unwrap());
    }
}
