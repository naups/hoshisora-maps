# Hoshisora Maps — Master Execution Plan Phase 2 (`PLAN2.md`)

> **Staging, Visual Polish, Rollout Companion Mod, & Full Production Deployment Plan**
> Melanjutkan [`PLAN.md`](./PLAN.md) setelah seluruh fondasi inti (7 crate Rust 2024, WASM 3D, Web UI, `companion-mod`, dan CI GitHub Actions) selesai dan tervalidasi non-destruktif pada sampel `r.0.0.mca` Hoshisora 26.2.

---

## 1. Baseline Kondisi Awal (Pasca-`PLAN.md`)

| Komponen / Metrik | Status Terverifikasi | Lokasi / Catatan |
| :--- | :--- | :--- |
| **Binary Release & CI** | `hoshisora-maps` (`9.7 MB`) lulus CI `naups/hoshisora-maps` | `dist-ci/hoshisora-maps`, `.github/workflows/build.yml` |
| **WASM 3D & Web Bundle** | `wasm_3d_bg.wasm` (`141 KB`) + `main.js` (`9.8 KB` gzipped) | `dist-ci/web/dist/` |
| **Companion Mod (Java 25)** | `hoshisora-maps-companion.jar` (`26.4 KB`), belum dipasang di server | `companion-mod/build/hoshisora-maps-companion.jar` |
| **Render Sampel (`r.0.0.mca`)** | Overworld `604 KB`, Nether `1.1 MB`, End `64 KB`; tile `~3.3 ms`; RSS `105.5 MB` | `data/*.tiles.db`, `assets-cache/26.2/` (`27 MB`) |
| **Kondisi VPS Saat Ini** | RAM tersedia `~2.5 GiB` (`7.6 GiB` swap terpakai), disk tersisa `18 GB` (`92%`), `target/` lokal `1.2 GB` | Port Caddy SafeLine terakhir: `:19007` (berikutnya `:19008`) |
| **Total Region World** | **14.026** `.mca` (`12.647` Overworld, `1.085` Nether, `294` The End) | `/home/nnaup/Server/Game/Hoshisora_26.2/world` (Read-Only) |

---

## 2. Keputusan Terkunci Hasil `/grill-me`

| Aspek | Keputusan Terkunci | Alasan & Dampak |
| :--- | :--- | :--- |
| **Urutan Eksekusi** | **Staging & Visual Polish dulu** $\rightarrow$ **Rollout Companion Mod + Restart MC terencana** $\rightarrow$ **Promosi Produksi + Full Render** | Memastikan visual 2D/3D, kompresi aset, dan stabilitas browser beres sebelum menyentuh server MC produksi maupun trafik publik. |
| **Akses Staging** | Subdomain preview HTTPS sementara `map.gapin.my.id` di `/etc/caddy/Caddyfile` direct ke `127.0.0.1:8125` + `basic_auth` | Browser mengizinkan **WebGPU** pada konteks HTTPS/localhost dan bisa diuji langsung di desktop maupun HP tanpa langsung membuka akses publik/WAF. |
| **Cakupan Render Staging** | Grid **`±4096` blok** (`16×16` region = `r.-8..7` Overworld + `4×4` region = `r.-2..1` The Nether & The End) | Cukup luas untuk menguji variasi biome, garis pantai/laut dalam, hillshade, Nether auto roof-cut, dan mipmap jauh (`Z = -1..-6`) dalam hitungan menit. |
| **Fokus Visual & Performa** | 1. **Kompresi HTTP (`br`/`zstd`/`gzip`)** untuk `models.bin` (`6.9 MB` $\rightarrow$ `~500 KB`) & static assets + default radius 3D awal `r=2`;<br>2. **True Translucent 3D Pass** (`opaque`+`cutout` depth-write ON, lalu `translucent` alpha-blending `depthWrite: false` + biome water tint);<br>3. **Kalibrasi Visual 2D & Polymer** (`farmersdelight`, `polydecorations`, `tsa`). | Menghemat bandwidth mobile 10× saat membuka 3D, membuat air & kaca 3D transparan akurat, dan memverifikasi warna/model custom mod. |
| **Companion Mod & Live Player** | Salin JAR ke `mods/` dan lakukan **restart terencana server MC 26.2** segera setelah Visual Polish lolos QA | Langsung menguji ekspor nyata `world/hoshisora-maps-manifest.json`, 5 filter privasi (EasyAuth, Vanish, sneaking, `hidden_zones`, `/map hide`), dan skin Mojang/`SkinRestorer`/`Ely.by`. |
| **Marker & `hidden_zones`** | Template `hidden_zones` kosong di `/etc/hoshisora-maps/config.toml` + **1 marker default `Spawn`**; marker komunitas dikelola in-game via `/map marker add\|remove` | Konfigurasi produksi bersih tanpa hardcode koordinat sensitif; admin cukup mengatur marker dari dalam game. |
| **Produksi, Full Render, & Disk Hygiene** | Promosi Caddy ke **Zona 1 SafeLine WAF (`127.0.0.1:19008` fallback `127.0.0.1:8125`)**, pasang `systemd`, bersihkan `target/` lokal (`-1.2 GB`), lalu full render throttled **14.026 region** (`worker_threads = 2`, `nice -n 15 ionice -c3`) | Bebas risiko disk penuh (`≥ 19 GB` free), TPS server Minecraft tetap aman, dan seluruh peta siap diakses publik. |

---

## 3. Aturan Wajib & Protokol Eksekusi

Semua aturan dari [`AGENTS.md`](./AGENTS.md) dan [`PLAN.md`](./PLAN.md) tetap berlaku penuh:
1. **Ponytail Discipline:** Perubahan minimal yang tuntas, tanpa wrapper/opsi spekulatif, setiap logika baru non-trivial disertai unit test deterministik, dan diakhiri `/ponytail-audit`.
2. **Modern Web Guidance:** Jika mengubah HTML/CSS/DOM di `web/`, wajib menjalankan `pnpx modern-web-guidance@latest retrieve ...` terlebih dahulu.
3. **Context7 MCP:** Gunakan `resolve-library-id` + `query-docs` saat menyentuh API crate/library (mis. `tower-http` `CompressionLayer`, WebGPU blend state).
4. **Proteksi RAM & Offload CI (`gh`):**
   - Lokal selalu gunakan `CARGO_BUILD_JOBS=1 nice -n 15 ionice -c3` dan cek `free -m` sebelum menjalankan `cargo`.
   - **Dilarang** menjalankan `cargo build --release` atau kompilasi `wasm32-unknown-unknown` berat di VPS; seluruh release binary & WASM dibangun via GitHub Actions (`.github/workflows/build.yml`) lalu diunduh dengan `gh run download`.
5. **Disjoint File Ownership:** Subagent paralel dilarang menyentuh crate/direktori yang sama dan tidak menjalankan `cargo` secara bersamaan.

---

## 4. Roadmap Eksekusi DAG (`PLAN2`)

```mermaid
flowchart TD
    T7A["Tahap 7A: --region-range Filter<br/>[GEMINI-BIG] tile-engine + cli"]
    T7B["Tahap 7B: HTTP CompressionLayer<br/>[GEMINI-BIG] hoshisora-cli/server.rs"]
    T7C["Tahap 7C: True Translucent 3D Pass & r=2<br/>[GEMINI-BIG] wasm-3d + bridge3d.ts"]
    CI["GitHub Actions Build & Download Artifact"]
    T7D["Tahap 7D: Render Staging ±4096 + Caddy basic_auth Preview"]
    T8["Tahap 8: Kalibrasi Visual 2D/3D & Fix Temuan QA"]
    T9["Tahap 9: Rollout companion-mod + Restart MC + Live Privacy QA"]
    T10["Tahap 10: Disk Hygiene + Systemd + SafeLine :19008 + Full Render 14.026 Region"]

    T7A & T7B & T7C --> CI --> T7D --> T8 --> T9 --> T10
```

---

### Tahap 7 — Infrastruktur Staging, Range Render, & HTTP/3D Polish

- **Task 7A `[GEMINI-BIG]` — Filter Rentang Region (`--region-range`)**
  - **Owned Paths:** `crates/tile-engine/src/pipeline.rs`, `crates/hoshisora-cli/src/main.rs`
  - **Deliverables:**
    - Ubah/lengkapi `RenderOptions` dengan `region_range: Option<(i32, i32, i32, i32)>` (`rx_min..=rx_max, rz_min..=rz_max`) agar `render_dimension` dapat memproses grid `16×16` (`-8..7,-8..7`) atau `4×4` (`-2..1,-2..1`) dalam satu perintah.
    - Tambah argumen CLI `render --region-range <rx1..rx2,rz1..rz2>` (tetap kompatibel dengan `--region rx,rz`).
    - Unit test parser `--region-range` (positif, negatif, terbalik/invalid) dan test filter `RenderOptions`.
  - **Verification Gate:** `CARGO_BUILD_JOBS=1 cargo test -p tile-engine && CARGO_BUILD_JOBS=1 cargo test -p hoshisora-cli`

- **Task 7B `[GEMINI-BIG]` — Kompresi HTTP untuk `models.bin` & Static Assets**
  - **Owned Paths:** `crates/hoshisora-cli/src/server.rs`
  - **Deliverables:**
    - Pasang `tower_http::compression::CompressionLayer` dengan predikat pengecualian untuk respons yang sudah terkompresi/streaming (`text/event-stream`, `image/webp`, dan `X-Content-Encoding: zstd` pada `/api/v1/chunk3d/*`).
    - Pastikan `/api/v1/assets/models.bin` (`6.9 MB` mentah) terkompresi otomatis (`br`/`zstd`/`gzip`) menjadi `~500 KB` di wire.
    - Integration test `oneshot` memverifikasi header `Content-Encoding: gzip` pada `/api/v1/assets/models.bin` dan tidak mengompresi ulang `/api/v1/live/sse` maupun `/api/v1/tiles/...`.
  - **Verification Gate:** `CARGO_BUILD_JOBS=1 cargo test -p hoshisora-cli && CARGO_BUILD_JOBS=1 cargo clippy -p hoshisora-cli --all-targets -- -D warnings`

- **Task 7C `[GEMINI-BIG]` — True Translucent 3D Pass & Default Radius `r=2`**
  - **Owned Paths:** `crates/wasm-3d/**`, `web/src/bridge3d.ts`, `web/src/worker3d.ts`
  - **Deliverables:**
    - Di `crates/wasm-3d`: pisahkan indeks/metadata boundary antara pass `opaque + cutout` dan pass `translucent` (air, kaca, es) melalui `ChunkMesh` (`opaque_index_count` / `translucent_offset`, tetap menjaga urutan `Opaque -> Cutout -> Translucent` dan stride `8 × f32`), serta terapkan `biome_tints` untuk `TintKind::Water`.
    - Di `web/src/bridge3d.ts` & `worker3d.ts`:
      - Render pass 1 (`opaque + cutout`, `depthWriteEnabled: true` / `gl.depthMask(true)`), lalu pass 2 (`translucent`, alpha blending `src-alpha, one-minus-src-alpha` dengan `depthWriteEnabled: false` / `gl.depthMask(false)`).
      - Set radius awal request 3D menjadi `Math.min(2, opts.maxRadius)` agar transfer & meshing awal ringan di perangkat mobile.
    - Build penuh lewat GitHub Actions (`gh`), unduh artifact `hoshisora-dist`, dan pastikan `wasm_3d_bg.wasm < 250 KB` serta `main.js < 50 KB` gzipped.
  - **Verification Gate:** GitHub Actions `ci-and-release` hijau 100%, `wasm-3d` unit tests lulus, `cd web && bunx tsc --noEmit && bun test`.

- **Task 7D — Render Staging `±4096` Blok & Preview HTTPS Caddy (`basic_auth`)**
  - **Scope:**
    - Render Staging menggunakan binary hasil CI (`nice -n 15 ionice -c3`):
      - Overworld: `--region-range -8..7,-8..7` (`256` region = `±4096` blok)
      - The Nether: `--region-range -2..1,-2..1` (`16` region)
      - The End: `--region-range -2..1,-2..1` (`16` region)
    - Jalankan `hoshisora-maps serve` lokal (`127.0.0.1:8125`).
    - Tambahkan blok preview sementara di `/etc/caddy/Caddyfile`:
      ```caddy
      map.gapin.my.id {
          import cf_origin_tls
          basic_auth {
              <user> <bcrypt-hash>
          }
          reverse_proxy 127.0.0.1:8125
      }
      ```
    - Validasi (`caddy validate`) & reload Caddy, lalu verifikasi akses HTTPS `https://map.gapin.my.id/` dari desktop & mobile.

---

### Tahap 8 — Kalibrasi Visual 2D/3D & Perbaikan Temuan QA Staging

Uji langsung di browser nyata melalui `https://map.gapin.my.id/` (Chrome/Edge WebGPU + Firefox/Safari WebGL2 fallback + layar sentuh HP) dan perbaiki seluruh temuan sebelum rollout ke MC server:
1. **Audit Visual 2D:**
   - Cek transisi zoom `Z = 0` hingga `Z = -6` (tidak ada tile pecah/halo gelap di mipmap).
   - Cek kedalaman air (Beer-Lambert), blending bioma `3×3` di perbatasan hutan/gurun/lautan, hillshade tebing, pencahayaan malam (`Night` layer), dan ketajaman potongan rongga **Nether Auto Roof-Cut** vs layer **Nether Roof**.
2. **Audit Visual 3D:**
   - Cek air & kaca transparan (`translucent` pass tidak menutupi blok di belakangnya atau mengalami *z-fighting*).
   - Cek orientasi & tekstur blok custom Polymer (`farmersdelight`, `polydecorations`, `tsa`), *smooth vertex AO*, kontrol orbit/WASD desktop, dan responsivitas sentuh HP.
   - Pastikan **0 error** di DevTools Console & transfer awal halaman `< 1 MB`.
3. **Siklus Fix:** Setiap perbaikan di `tile-engine` / `polymer-assets` / `wasm-3d` / `web/` di-commit, di-build ulang via GitHub Actions, diunduh ke staging, dan diverifikasi ulang hingga lolos QA.

---

### Tahap 9 — Rollout `companion-mod` (Fabric 26.2) & E2E Live Player QA

1. **Pasang Mod ke Server MC:**
   - Salin `companion-mod/build/hoshisora-maps-companion.jar` (`26.4 KB`) ke `/home/nnaup/Server/Game/Hoshisora_26.2/mods/`.
2. **Restart Terencana Server Minecraft 26.2:**
   - Koordinasikan restart server MC pada jam sepi / pengumuman singkat ke pemain, pantau log startup (`tmux` / `logs/latest.log`) hingga server `Done` tanpa error dari Fabric Loader, Polymer, EasyAuth, Vanish, maupun `hoshisora-maps-companion`.
3. **Verifikasi Manifest Polymer Nyata:**
   - Pastikan `/home/nnaup/Server/Game/Hoshisora_26.2/world/hoshisora-maps-manifest.json` terbentuk saat `SERVER_STARTED`.
   - Jalankan ulang `hoshisora-maps setup-assets` dan verifikasi blok *display-entity* & *PolymerTexturedBlock* ter-resolve dari manifest nyata, lalu re-render region yang berisi bangunan modded/Polymer untuk inspeksi visual di staging.
4. **E2E Live Player, Skin, Marker, & Privacy QA:**
   - Uji koneksi Unix Domain Socket (`/run/user/1000/hoshisora-maps.sock`) pada `1 Hz` dan pastikan `Server thread` tetap 0 ms lag.
   - Uji **5 Filter Privasi Wajib** secara nyata in-game:
     1. Belum `/login` (`EasyAuth`) $\rightarrow$ player tersembunyi;
     2. Mode `/vanish` $\rightarrow$ player tersembunyi;
     3. Tekan Shift (*sneaking*) $\rightarrow$ player tersembunyi;
     4. Masuk area uji `hidden_zones` $\rightarrow$ player tersembunyi;
     5. Jalankan `/map hide` lalu `/map show` $\rightarrow$ opt-out tersimpan di `world/hoshisora-maps-optout.json`.
   - Uji avatar kepala skin `16×16` (`/api/v1/avatar/{skin_hash}.webp`) untuk akun Mojang, `SkinRestorer`, dan `Ely.by`.
   - Uji `/map marker add`, `/map marker list`, `/map marker remove` (verifikasi muncul di `/api/v1/markers` & UI peta).
   - Uji fallback otomatis browser **WebSocket $\rightarrow$ SSE** (`< 3 detik`).

---

### Tahap 10 — Promosi Produksi, Full Render 14.026 Region, & Disk/Ops Hygiene

1. **Disk Hygiene (`-1.2 GB`):**
   - Jalankan `cargo clean` di `/home/nnaup/Agentic/hoshisora-maps` untuk menghapus `target/` debug (`1.2 GB`) sehingga ruang disk bebas kembali `≥ 19 GB`. Semua kompilasi lanjutan tetap mengandalkan GitHub Actions (`gh`).
2. **Instalasi Produksi & `systemd`:**
   - Pasang `/usr/local/bin/hoshisora-maps` (dari `dist-ci/hoshisora-maps`) dan aset frontend ke `/var/lib/hoshisora-maps/web/`.
   - Buat `/etc/hoshisora-maps/config.toml` berbasis `config.example.toml` dengan `hidden_zones` kosong (`#` template siap pakai) dan 1 marker default `Spawn`:
     ```toml
     [[markers]]
     id = "spawn"
     label = "Spawn"
     dimension = "minecraft:overworld"
     x = 0.0
     y = 64.0
     z = 0.0
     kind = "spawn"
     ```
   - Pasang dan aktifkan `/etc/systemd/system/hoshisora-maps.service` (`Nice=15`, `IOSchedulingClass=idle`, `CPUQuota=150%`, `MemoryMax=600M`, `MemoryHigh=450M`, `ProtectSystem=strict`, `ReadOnlyPaths=/home/nnaup/Server/Game/Hoshisora_26.2/world`).
3. **Promosi Caddy Zona 1 + SafeLine WAF (`:19008`):**
   - Backup `/etc/caddy/Caddyfile`.
   - Hapus blok `basic_auth` staging dan ganti `map.gapin.my.id` menggunakan generator `hoshisora-maps proxy-config --target caddy --safeline --domain map.gapin.my.id --port 8125 --waf-port 19008`:
     ```caddy
     map.gapin.my.id {
         import cf_origin_tls
         reverse_proxy 127.0.0.1:19008 127.0.0.1:8125 {
             import waf_proxy_settings
             health_uri /healthz
             health_interval 10s
             health_timeout 2s
         }
     }
     ```
   - Daftarkan site `map.gapin.my.id` di **SafeLine WAF** (listen `:19008` $\rightarrow$ upstream `127.0.0.1:8125`, aktifkan WebSocket pass-through, matikan buffering `/api/v1/live/sse`, kecualikan rate-limit pada `/api/v1/tiles/*`).
   - Validasi `caddy validate`, reload Caddy, dan uji simulasi Zero-502 fallback serta akses publik HTTPS.
4. **Full Render Throttled (14.026 Region):**
   - Jalankan render penuh Overworld (`12.647`), Nether (`1.085`), dan The End (`294`) di background menggunakan `nice -n 15 ionice -c3` dengan `worker_threads = 2`.
   - Pantau berkala TPS server MC, RAM RSS daemon (`≤ 256 MB`), dan ukuran akhir `*.tiles.db` (target `~200–450 MB`), serta pastikan scheduler inkremental tiap `300s` berjalan normal.
5. **Audit Akhir (`/ponytail-audit`):**
   - Jalankan `/ponytail-audit` pada perubahan Tahap 7–10, pastikan CI GitHub Actions hijau 100%, dan verifikasi `hoshisora-maps doctor` berstatus `[OK]` seluruhnya.

---

## 5. Checklist Definition of Done (`PLAN2.md`) & Rollback Aman

- [ ] **Staging & Polish (Tahap 7–8):** `--region-range` aktif, `CompressionLayer` aktif (`models.bin` wire `335 KB` br / `630 KB` gzip), 3D translucent water/glass pass aktif, preview HTTPS `https://map.gapin.my.id/` aktif (menunggu QA browser desktop & mobile user sebelum lanjut Tahap 9).
- [ ] **Companion Mod Live (Tahap 9):** `hoshisora-maps-companion.jar` aktif di MC 26.2 tanpa error, `hoshisora-maps-manifest.json` terekspor, 5 filter privasi + skin Mojang/`SkinRestorer`/`Ely.by` + `/map marker` + WS/SSE fallback terverifikasi nyata.
- [ ] **Produksi & Full Render (Tahap 10):** `cargo clean` membebaskan `1.2 GB`, `hoshisora-maps.service` aktif (`RSS ≤ 256 MB`), `map.gapin.my.id` berjalan di balik SafeLine WAF `:19008` (Zero-502 fallback aktif), seluruh `14.026` region ter-render aman tanpa drop TPS MC.

**Prosedur Rollback Aman (0 Dampak ke World MC):**
- **Companion Mod:** hapus `/home/nnaup/Server/Game/Hoshisora_26.2/mods/hoshisora-maps-companion.jar` saat restart berikutnya (tidak memodifikasi chunk/NBT world).
- **Web & Proxy:** `systemctl stop hoshisora-maps` dan pulihkan backup `/etc/caddy/Caddyfile` + `systemctl reload caddy`.
