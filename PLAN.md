# Hoshisora Maps — Master Engineering Plan (`PLAN.md`)

> **Next-Generation, Tiny-Footprint, Bleeding-Edge Rust + WebGPU Minecraft Map Engine**
> Dirancang khusus untuk server **Hoshisora 26.2** (`/home/nnaup/Server/Game/Hoshisora_26.2`), kompatibel penuh dengan **Polymer & polymer-patch**, dilengkapi **Live Player Location**, **Reverse Proxy Zero-Friction (Caddy, Nginx, SafeLine WAF)**, dan disusun untuk **Multi-Agent Orchestration (`[GEMINI-BIG]` + `[GEMINI-SMALL]`)** tanpa bug maupun miskomunikasi kontrak.

---

## 1. Ringkasan Eksekutif & Keputusan Desain Terkunci

Seluruh cabang desain telah dikunci berdasarkan kondisi riil VPS (`6 vCPU`, `11 GiB RAM` dengan ~9,7 GiB terpakai, sisa disk `~21 GB`, world Minecraft `~23 GB` / `12.648` file region Overworld):

| Aspek | Keputusan Arsitektur Terkunci | Alasan & Dampak Nyata |
| :--- | :--- | :--- |
| **Inti Backend** | **Standalone Rust Daemon (Edition 2024)** membaca `.mca` *read-only* langsung dari disk + **Tiny Fabric Companion Mod** (Java 25, MC 26.2). | Crash/restart map server **0% berdampak** ke JVM Minecraft; *live player* tetap presisi 1 detik. |
| **Gaya Render Map** | **Hybrid 2D + 3D On-Demand**: 2D top-down (*hillshade* + *bathymetry* + *biome tint* + *Day/Night*) untuk seluruh world, dan **3D interaktif** untuk area mana pun saat diminta. | Memberi navigasi cepat sekelas Squaremap/Unmined sekaligus inspeksi bangunan 3D sekelas BlueMap. |
| **Strategi "Tiny Maps"** | **Single-file SQLite WAL container** per dimensi (WebP *lossless/near-lossless*) untuk 2D + **Zero-Disk Client-Side 3D Meshing** (server kirim *filtered chunk shell* `zstd` 5–20 KB/chunk dari `.mca` on-the-fly + `64 MB` RAM LRU). | Bebas pemborosan blok `4 KB` ext4 & inode. Total ukuran disk **±150–400 MB** untuk world 23 GB (vs 15–40+ GB di BlueMap). |
| **Anti X-Ray & Privasi** | **Server-side Surface Exposure Flood-Fill**: blok yang tertutup rapat dari udara/cahaya diganti batu generik; ore terpendam, isi chest/shulker, spawner, & NBT dihapus 100% di server + `hidden_zones` di config. | Aman dibuka publik tanpa takut player melakukan x-ray tambang atau mengintip bunker rahasia. |
| **Update & Proteksi TPS** | **Incremental `.mca` Header Timestamp Diff** tiap 5 menit. Render awal dibatasi **maks 2 worker thread**, `Nice=15`, `IOSchedulingClass=idle`, dan batas RAM proses `MemoryMax=600M` (steady-state `≤ 256 MB`). | Server Minecraft tidak akan mengalami lonjakan `Can't keep up!` akibat perebutan CPU/IO/swap. |
| **Polymer & Resourcepack** | Companion mod mengekspor **`block-appearance-manifest.json`** saat server start (memetakan blockstate modded $\rightarrow$ pengganti Polymer & display-entity `polymer-blocks`/`factorytools`); Rust me-resolve tekstur dari `/srv/https/cdn/files/game/minecraft/polymer/resources+pack.zip` + aset vanilla 26.2. | Blok dari `farmersdelight`, `polydecorations`, `tsa`, `illagerexp`, `gofish`, `friendsandfoes` tampil akurat di 2D maupun 3D. |
| **Dimensi & Nether** | **Overworld, The Nether, The End** aktif. Khusus Nether memakai **Auto Roof-Cut Slicer** (scan ruang terbuka pertama di bawah bedrock `Y=127`) + toggle opsional **Nether Roof** + toggle **Day/Night**. | Jalur & bangunan Nether terlihat jelas (bukan hamparan bedrock abu-abu). |
| **Live Player & Privasi** | Stream biner `1 Hz` via WebSocket (auto-fallback SSE), menampilkan kepala skin (mendukung Mojang, `SkinRestorer`, & `Ely.by`), nama, & dimensi. Otomatis menyembunyikan: belum `/login` `EasyAuth`, `vanish`, di dalam `hidden_zones`, `sneaking`, & opt-out `/map hide`. | Real-time & menghormati privasi mekanik survival maupun autentikasi server. |
| **Frontend Stack** | **Framework-free Modern Web Platform** (HTML5 semantik + Native CSS: `<dialog>`, `popover`, Anchor Positioning, Container Queries, View Transitions + TypeScript tipis via `Bun`, initial JS **< 50 KB**) + **Rust $\rightarrow$ WASM + WebGPU** (fallback WebGL2) untuk 3D. | Sangat cepat, ringan di HP maupun desktop, tanpa *framework bloat*, sesuai standar `modern-web-guidance`. |
| **Fitur Navigasi UI** | Shareable URL (`#dim:x:y:z:zoom:mode`), pencarian player/koordinat, Marker publik (TOML/JSON & `/map marker`), **Ruler / Alat Ukur Jarak & Area**, dan **Bookmark Lokal Browser**. | Lengkap untuk kebutuhan komunitas server tanpa membocorkan `home`/`grave` pribadi player. |
| **Reverse Proxy & WAF** | Bind lokal `127.0.0.1:8125`, mendukung root domain (`map.gapin.my.id`) & subpath (`/map`), dilengkapi generator CLI `hoshisora-maps proxy-config` untuk **Caddy (Zona 1 SafeLine WAF + Zero-502 fallback)**, **Nginx**, & **SafeLine WAF**, plus fallback otomatis **WebSocket $\rightarrow$ SSE**. | Langsung klop dengan topologi `/etc/caddy/Caddyfile` di VPS ini maupun deployment standar lainnya. |

---

## 2. Agent Skills & Aturan Wajib di Repositori Ini

Kedua skill utama telah dipasang langsung di dalam repositori agar otomatis aktif bagi semua agent:

1. **Ponytail (`https://github.com/dietrichgebert/ponytail`)**
   - Lokasi: [`AGENTS.md`](./AGENTS.md), [`.agents/rules/ponytail.md`](./.agents/rules/ponytail.md), dan `.agents/skills/ponytail*` (serta plugin global Antigravity).
   - **Kewajiban Agent:**
     - Ikuti tangga Ponytail: jangan buat abstraksi/wrapper/opsi konfigurasi di luar spesifikasi `PLAN.md` ini.
     - Setiap logika non-trivial (percabangan, loop, parser biner/NBT, filter anti-xray, poligon/mesher) **wajib** disertai unit test ringkas yang deterministik.
     - Jangan pernah memangkas validasi batas kepercayaan (*trust boundary*), keamanan anti-xray, penanganan error pencegah korupsi data, maupun aksesibilitas UI.
     - Jalankan prosedur `/ponytail-review` pada setiap akhir fase dan `/ponytail-audit` sebelum rilis final.

2. **Modern Web Guidance (`GoogleChrome/modern-web-guidance`)**
   - Lokasi: [`.agents/skills/modern-web-guidance/SKILL.md`](./.agents/skills/modern-web-guidance/SKILL.md) beserta korpus `guides/`.
   - **Kewajiban Agent (Khusus Semua Task di `web/`):**
     - **DILARANG** menulis kode HTML, CSS, atau DOM/JS di `web/` sebelum menjalankan pencarian panduan:
       ```bash
       npx -y modern-web-guidance@latest search "<2-5 kata kemampuan UI bahasa Inggris>"
       npx -y modern-web-guidance@latest retrieve "<guide-id>"
       ```
     - Contoh query wajib sebelum implementasi `web/`:
       - `"light dismiss dialog"` / `"modal dialog"` (untuk panel pencarian & detail marker)
       - `"popover menu"` / `"anchor positioning"` (untuk menu layer, dimensi, & tooltip player)
       - `"view transitions"` (untuk perpindahan 2D $\leftrightarrow$ 3D & antar-dimensi)
       - `"container queries"` & `"dark mode"` (untuk HUD responsif desktop/mobile)
       - `"canvas performance"` / `"webassembly"` (untuk integrasi kanvas peta & worker WASM)

---

## 3. Arsitektur Sistem & Struktur Monorepo

```mermaid
flowchart LR
    subgraph MC["Minecraft 26.2 Fabric Server (Existing)"]
        MCA["world/.../region/*.mca<br/>(Read-Only Disk)"]
        PACK["Polymer resources+pack.zip<br/>(/srv/https/cdn/...)"]
        MOD["companion-mod (Java 25)<br/>1. Export Polymer Manifest<br/>2. 1Hz Player Pos + Privacy Filter<br/>3. /map hide & /map marker"]
    end

    subgraph RUST["hoshisora-maps Daemon (Rust 2024, ≤256MB RAM)"]
        UDS["Unix Socket / Local Loopback"]
        ANVIL["crates/mc-anvil<br/>Zero-Copy .mca + Timestamp Diff"]
        POLY["crates/polymer-assets<br/>Vanilla + Polymer + Manifest Resolver"]
        TILES["crates/tile-engine<br/>2D Hillshade + Nether Slicer<br/>→ SQLite WAL (*.tiles.db)"]
        SLICER["crates/chunk-slicer<br/>Anti-X-Ray Flood-Fill + zstd<br/>+ 64MB RAM LRU"]
        API["crates/hoshisora-cli (Axum)<br/>REST + WS + SSE Fallback<br/>+ Proxy Config Generator"]
    end

    subgraph EDGE["Reverse Proxy Layer"]
        WAF["Caddy / Nginx / SafeLine WAF<br/>(Zero-502 Fallback)"]
    end

    subgraph BROWSER["Browser Client (<50KB Initial JS)"]
        UI["web/ (Vanilla HTML/CSS/TS)<br/>2D Slippy Map + HUD + Ruler + Bookmarks"]
        WASM["crates/wasm-3d (Web Worker)<br/>zstd Decode + Greedy Mesher + AO<br/>→ WebGPU / WebGL2"]
    end

    MCA -->|pread / header diff| ANVIL
    PACK --> POLY
    MOD -->|manifest JSON| POLY
    MOD -->|1Hz binary frame| UDS --> API
    ANVIL --> TILES --> API
    POLY --> TILES
    POLY -->|atlas.webp + models.bin| API
    ANVIL --> SLICER --> API
    API <--> WAF <--> UI
    WAF -->|chunk shell .zst + atlas| WASM --> UI
```

### Struktur Direktori Target (`~/Agentic/hoshisora-maps`)

```text
hoshisora-maps/
├── AGENTS.md                        # Aturan selalu-aktif Ponytail
├── PLAN.md                          # Dokumen rencana induk & kontrak orkestrasi ini
├── Cargo.toml                       # Cargo Workspace (Rust 2024 edition, resolver = "3")
├── config.example.toml              # Contoh konfigurasi lengkap & terdokumentasi
├── .agents/                         # Skills: ponytail* & modern-web-guidance
├── crates/
│   ├── hoshisora-protocol/          # [SHARED CONTRACT] Tipe data, biner wire format, skema JSON (no IO)
│   ├── mc-anvil/                    # Pembaca .mca (DV 4554..4903), kompresi zlib/lz4, palette section, diff timestamp
│   ├── polymer-assets/              # Extractor vanilla 26.2 + Polymer pack + manifest → 2D LUT & 3D Texture Atlas
│   ├── tile-engine/                 # Renderer 2D (hillshade, biome tint, water depth, Nether roof-cut, Day/Night, SQLite WAL)
│   ├── chunk-slicer/                # Ekstraktor chunk 3D on-demand + filter Anti-X-Ray + hidden zones + zstd + 64MB LRU
│   ├── wasm-3d/                     # Crate Rust → WebAssembly (decoder, greedy mesher + custom model, WebGPU/WebGL2)
│   └── hoshisora-cli/               # Binary utama `hoshisora-maps` (Axum HTTP/WS/SSE server, scheduler, CLI proxy-config)
├── companion-mod/                   # Fabric 26.2 mod ringan (Java 25): Polymer manifest exporter, live player, /map command
├── web/                             # Frontend bebas-framework (HTML5, Baseline CSS, TypeScript tipis, dibundle Bun)
│   ├── index.html
│   ├── src/
│   │   ├── main.ts                  # Entrypoint, URL hash router (#dim:x:y:z:zoom:mode), state ringan
│   │   ├── map2d.ts                 # Canvas 2D/WebGL tile viewer (smooth zoom, Day/Night, Nether roof toggle)
│   │   ├── bridge3d.ts              # Lazy loader wasm-3d + Web Worker + transisi kamera 2D ↔ 3D
│   │   ├── live.ts                  # Klien WebSocket dengan auto-fallback ke EventSource (SSE) + interpolasi 1s
│   │   ├── tools.ts                 # Ruler/measure jarak & luas, bookmark localStorage, pencarian player/koordinat
│   │   └── styles/                  # Native CSS (@layer, container queries, popover, dialog, view-transition)
│   └── package.json                 # Hanya devDependencies: bun-types / typescript (0 runtime UI framework!)
└── deploy/
    ├── systemd/hoshisora-maps.service
    ├── caddy/Caddyfile.safeline.example
    ├── nginx/hoshisora-maps.conf.example
    └── safeline/WAF-SETUP.md
```

---

## 4. Kontrak Antarmuka & Spesifikasi Teknis (Single Source of Truth)

Bagian ini mengunci kontrak antar-komponen sehingga beberapa agent dapat bekerja paralel **tanpa salah asumsi format data**.

### 4.1. `crates/hoshisora-protocol` (Kontrak Terkunci)

Semua pertukaran data antar-bahasa (Java $\leftrightarrow$ Rust $\leftrightarrow$ TypeScript $\leftrightarrow$ WASM) didefinisikan di `crates/hoshisora-protocol`:

1. **Skema `block-appearance-manifest.json` (Java Mod $\rightarrow$ `polymer-assets`):**
   ```json
   {
     "schema_version": 1,
     "mc_version": "26.2",
     "generated_at": 1796130000,
     "blocks": {
       "farmersdelight:stove[facing=north,lit=true]": {
         "visual_kind": "polymer_block | display_entity | vanilla",
         "client_blockstate": "minecraft:bricks",
         "model_id": "farmersdelight:block/stove_on",
         "textures": {
           "top": "farmersdelight:block/stove_top_on",
           "north": "farmersdelight:block/stove_front_on",
           "side": "farmersdelight:block/stove_side"
         },
         "tint": "none | grass | foliage | dry_foliage | water | constant:#RRGGBB",
         "light_emission": 13,
         "opaque": true,
         "waterlogged": false
       }
     }
   }
   ```
   - Untuk blok `polymer-blocks` / `factorytools` berbasis *Item Display Entity* (seperti `tsa:acacia_bench`, `polydecorations:*`), companion mod menginspeksi `PolymerBlock` & model elemen item penggantinya sehingga `model_id` dan `textures` terekam utuh meskipun di `.mca` hanya tertulis ID blok modded.

2. **Protokol Live Player Socket (Java Mod $\rightarrow$ Rust Daemon via Unix Socket / TCP `127.0.0.1`):**
   - Framing: `u32 big-endian length` + JSON/MessagePack baris tunggal per detik (`1 Hz`):
     - `Hello { protocol_version: 1, world_border: { center_x, center_z, size }, spawn: { x, y, z } }`
     - `TickSnapshot { tick: u64, players: Vec<LivePlayer>, markers_revision: u64 }`
     - `LivePlayer { uuid: Uuid, name: String, dimension: DimensionId, x: f32, y: f32, z: f32, yaw: f32, pitch: f32, skin_hash: Option<String> }`
   - **Aturan Privasi Wajib di Sisi Java Mod (sebelum keluar JVM):** Player **tidak dimasukkan** ke `players` apabila salah satu terpenuhi:
     1. Belum terautentikasi di `EasyAuth` (`((AuthPlayer) player).isAuthenticated() == false`);
     2. Sedang *vanished* (cek API/tag `melius-vanish` / `vanish`);
     3. `player.isShiftKeyDown()` (*sneaking*);
     4. Berada di dalam koordinat `hidden_zones` dari konfigurasi bersama;
     5. Mengaktifkan `/map hide` (disimpan di `world/hoshisora-maps-optout.json`).
   - **Resolusi Kepala Skin (`skin_hash`):** Diekstrak langsung dari Base64 property `textures` milik `ServerPlayer.getGameProfile()` di memori server. Dengan cara ini, skin dari **Mojang**, **SkinRestorer**, maupun **Ely.by** semuanya langsung terbaca tanpa perlu query ulang ke API Mojang yang bisa 404 untuk akun offline! Rust men-cache avatar kepala `16×16` WebP di RAM/disk kecil (`/api/v1/avatar/{skin_hash}.webp`).

3. **Protokol Browser Live Stream (Rust Daemon $\rightarrow$ Browser `web/`):**
   - Primary: `GET /api/v1/live/ws` (WebSocket biner kompak: header `1 byte` opcode + daftar delta posisi kuantisasi `f32`/`i16`).
   - Fallback Otomatis WAF: `GET /api/v1/live/sse` (`text/event-stream` dengan header `X-Accel-Buffering: no`, `Cache-Control: no-store`). Jika koneksi WS gagal dalam `2500 ms` atau ditutup paksa oleh proxy/WAF dengan kode abnormal, `live.ts` otomatis beralih ke SSE tanpa intervensi user.

4. **Format Paket Chunk 3D Terfilter (`GET /api/v1/chunk3d/{dim}/{cx}/{cz}?r=2`):**
   - Header `H3D1` (`4 byte` magic + `u8` version) dikompresi `zstd` level 3.
   - Berisi kolom section `Y = min_section .. max_section` yang tidak kosong:
     - Palette lokal `Vec<u16>` (merujuk ke ID `atlas-models.bin` milik `polymer-assets`);
     - Bit-packed block indices (`4/5/6/8/12-bit` sesuai panjang palette);
     - Packed skylight (`4-bit`) & blocklight (`4-bit`) hanya untuk blok yang berbatasan dengan blok non-opaque.
   - **Jaminan Keamanan Anti-X-Ray (`crates/chunk-slicer`):**
     - Flood-fill/ketetanggaan 6-arah: setiap voxel `(x, y, z)` yang ke-6 tetangganya adalah blok *opaque* penuh (tidak terpapar udara, air, kaca, daun, atau batas luar permukaan) **wajib** diganti menjadi ID `0xFFFF` (*Hidden Solid Interior*) sehingga:
       1. Semua ore terpendam, dungeon tertutup, ruang rahasia tanpa akses luar, serta koordinat `hidden_zones` **mustahil** dilihat meskipun user membedah paket jaringan di DevTools;
       2. *Greedy mesher* di WASM otomatis membuang semua *face* antar sesama *Hidden Solid*, memangkas ukuran payload `zstd` menjadi hanya **±4–15 KB per chunk**!

### 4.2. Penyimpanan Tile 2D (`*.tiles.db` — SQLite WAL Container)

Setiap dimensi memiliki 1 file SQLite mandiri di `data/{dim}.tiles.db`:
```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA page_size = 4096;

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, val BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS tiles (
    layer INTEGER NOT NULL, -- 0 = day, 1 = night, 2 = nether_roof
    z     INTEGER NOT NULL, -- 0 (1:1 block, 512x512 px per region) .. -6 (overview)
    tx    INTEGER NOT NULL,
    tz    INTEGER NOT NULL,
    webp  BLOB NOT NULL,
    hash  INTEGER NOT NULL, -- xxhash64 untuk HTTP ETag instan
    PRIMARY KEY (layer, z, tx, tz)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS region_state (
    rx INTEGER NOT NULL,
    rz INTEGER NOT NULL,
    chunk_timestamps BLOB NOT NULL, -- 4096 bytes salinan tabel timestamp header .mca terakhir
    PRIMARY KEY (rx, rz)
) WITHOUT ROWID;
```
- **Mengapa sangat kecil?** Tile lautan/void kosong memiliki deduplikasi/kompresi WebP lossless `512×512` yang hanya berukuran beberapa ratus byte–KB dan dikemas rapat di halaman B-Tree `WITHOUT ROWID` tanpa *slack* 4 KB ext4.

### 4.3. Konfigurasi Tunggal & Reverse Proxy (`config.toml`)

```toml
[server]
bind = "127.0.0.1:8125"
base_path = "/" # Bisa diubah ke "/map" untuk deployment subpath
trusted_proxies = ["127.0.0.1/32", "::1/128"]

[minecraft]
world_dir = "/home/nnaup/Server/Game/Hoshisora_26.2/world"
polymer_pack = "/srv/https/cdn/files/game/minecraft/polymer/resources+pack.zip"
manifest_path = "/home/nnaup/Server/Game/Hoshisora_26.2/world/hoshisora-maps-manifest.json"
live_socket = "/run/user/1000/hoshisora-maps.sock"
dimensions = ["minecraft:overworld", "minecraft:the_nether", "minecraft:the_end"]

[render]
worker_threads = 2
scan_interval_secs = 300
chunk3d_cache_mb = 64
max_3d_chunk_radius = 4 # Maks 9x9 chunk (144x144 blok) sekali inspeksi 3D

[[privacy.hidden_zones]]
# Contoh menyembunyikan area tertentu dari 2D, 3D, dan Live Player:
# dimension = "minecraft:overworld"
# min_x = 10000
# max_x = 10500
# min_z = -5000
# max_z = -4500
```

Subcommand `hoshisora-maps proxy-config --target <caddy|nginx|safeline> --domain map.gapin.my.id --port 8125 --waf-port 19008` langsung mencetak konfigurasi siap tempel:
- **Caddy + SafeLine WAF (Pola Zona 1 VPS Hoshisora):** Menggunakan `import cf_origin_tls` dan `reverse_proxy 127.0.0.1:19008 127.0.0.1:8125 { import waf_proxy_settings }` sehingga bila SafeLine sedang restart, trafik otomatis fallback ke `:8125` tanpa error 502.
- **Nginx:** Lengkap dengan `proxy_http_version 1.1`, map `Connection $connection_upgrade`, `proxy_buffering off` khusus `/api/v1/live/*`, dan cache statis agresif untuk `/assets/*`.
- **SafeLine WAF:** Panduan port upstream aplikasi, aktivasi WebSocket pass-through, serta pengecualian *false-positive* rate-limit pada tile endpoint `/api/v1/tiles/*`.

---

## 5. Protokol Orkestrasi Multi-Agent (`[GEMINI-BIG]` & `[GEMINI-SMALL]`)

Agar pengerjaan dengan banyak agent berjalan **tanpa miss, tanpa konflik file, dan tanpa bug regresi**, orkestrator wajib mematuhi 5 hukum berikut:

1. **Hukum Kontrak Terkunci (Contract-First):**
   Tidak ada agent yang boleh mengerjakan Fase 2–5 sebelum **Fase 1 (`crates/hoshisora-protocol` & workspace skeleton)** selesai ditulis oleh `[GEMINI-BIG]` dan lulus `cargo test -p hoshisora-protocol`.
2. **Hukum Kepemilikan Direktori Eksklusif (Disjoint File Ownership):**
   Saat beberapa subagent berjalan paralel pada fase yang sama, **dua agent dilarang keras menyentuh crate/folder yang sama**. Setiap task di bawah memiliki daftar `Owned Paths` yang ketat. Jika agent menemukan kebutuhan mengubah `hoshisora-protocol`, ia harus melapor ke koordinator (`[GEMINI-BIG]`), bukan mengedit diam-diam.
3. **Hukum Pembagian Model (`[GEMINI-BIG]` vs `[GEMINI-SMALL]`):**
   - **`[GEMINI-BIG]` (Pro / High-Reasoning Model):** Bertanggung jawab atas arsitektur lintas-crate, kontrak `hoshisora-protocol`, parser `.mca` & NBT (`mc-anvil`), algoritma keamanan Anti-X-Ray (`chunk-slicer`), pipeline tekstur/model Polymer (`polymer-assets`), greedy mesher + WebGPU (`wasm-3d`), integrasi akhir, serta menjalankan `/ponytail-review` & `/ponytail-audit`.
   - **`[GEMINI-SMALL]` (Flash / Fast Execution Model):** Bertanggung jawab atas modul dengan spesifikasi input-output terisolasi dan deterministik: generator konfigurasi reverse proxy & systemd (`deploy/` + subcommand `proxy-config`), ekstraktor manifest & listener socket di `companion-mod` sesuai skema JSON yang sudah dikunci, komponen UI HTML/CSS/TS di `web/` (wajib mengikuti hasil `retrieve` dari `modern-web-guidance`), serta penulisan test suite & fixture.
4. **Hukum Verification Gate Keras:**
   Sebuah task belum dianggap `DONE` hanya karena kode selesai ditulis; agent pelaksana wajib menjalankan perintah `Gate` pada task tersebut hingga exit code `0` tanpa warning.
5. **Hukum Ponytail Discipline:**
   Semua agent otomatis membaca [`AGENTS.md`](./AGENTS.md): tulis kode paling ringkas yang menyelesaikan seluruh spesifikasi, sertakan unit test untuk setiap cabang/loop/parser, tanpa menambah dependensi atau abstraksi liar.

---

## 6. Roadmap Eksekusi Berbasis DAG (Fase demi Fase)

```mermaid
flowchart TD
    P1["Fase 1: Workspace & Locked Protocol<br/>[GEMINI-BIG]"]
    P2A["Fase 2A: mc-anvil (.mca Reader)<br/>[GEMINI-BIG]"]
    P2B["Fase 2B: companion-mod (Fabric 26.2)<br/>[GEMINI-SMALL]"]
    P2C["Fase 2C: Proxy Generator & Deploy Templates<br/>[GEMINI-SMALL]"]
    P3A["Fase 3A: polymer-assets (Atlas & 2D LUT)<br/>[GEMINI-BIG]"]
    P3B["Fase 3B: chunk-slicer (Anti-X-Ray & 3D Shell)<br/>[GEMINI-BIG]"]
    P4A["Fase 4A: tile-engine (2D Hillshade + SQLite WAL)<br/>[GEMINI-BIG]"]
    P4B["Fase 4B: wasm-3d (Greedy Mesher + WebGPU/WebGL2)<br/>[GEMINI-BIG]"]
    P4C["Fase 4C: web/ Shell & Tools (Modern Web Guidance)<br/>[GEMINI-SMALL]"]
    P5["Fase 5: hoshisora-cli Server Integration (Axum WS/SSE)<br/>[GEMINI-BIG] + [GEMINI-SMALL]"]
    P6["Fase 6: End-to-End Test on Hoshisora 26.2 + Ponytail Audit<br/>[GEMINI-BIG]"]

    P1 --> P2A & P2B & P2C
    P2A & P2B --> P3A
    P2A & P3A --> P3B & P4A
    P3B --> P4B
    P1 --> P4C
    P2C & P3B & P4A & P4B & P4C --> P5 --> P6
```

---

### Fase 1 — Fondasi Workspace & Kontrak Protokol Terkunci
*Prerequisite: Tidak ada (mulai dari repo ini).*

- **Task 1.1 `[GEMINI-BIG]` — Cargo Workspace & `crates/hoshisora-protocol`**
  - **Owned Paths:** `Cargo.toml`, `rust-toolchain.toml`, `config.example.toml`, `crates/hoshisora-protocol/**`, stub `Cargo.toml` + `src/lib.rs` kosong untuk crate lainnya agar workspace valid.
  - **Deliverables:**
    - Definisi tipe lengkap: `DimensionId`, `BlockAppearanceManifest`, `LivePlayer`, `CompanionFrame`, `BrowserLiveEvent`, `FilteredChunkShell` (`H3D1` binary codec), `PublicMarker`, `AppConfig`, dan `HiddenZone` (beserta helper `HiddenZone::contains(dim, x, z)`).
    - Unit test round-trip serialisasi biner & JSON + test batas `HiddenZone`.
  - **Verification Gate:** `cargo test --workspace && cargo clippy --workspace -- -D warnings`

---

### Fase 2 — Pembaca Dunia, Companion Mod, & Infrastruktur Proxy (Paralel 3 Agent)
*Prerequisite: Fase 1 lulus gate.*

- **Task 2A `[GEMINI-BIG]` — `crates/mc-anvil` (Zero-Copy Anvil `.mca` Reader)**
  - **Owned Paths:** `crates/mc-anvil/**`
  - **Deliverables:**
    - Pembaca header `.mca` (`8192 bytes`: tabel offset + tabel timestamp `1024 × u32`) via `pread` (`std::os::unix::fs::FileExt::read_at`) sehingga thread-safe dan tidak pernah mengunci file milik server Minecraft.
    - Dekompresi sektor chunk (`zlib`, `gzip`, `lz4`, `uncompressed`) + parser NBT cepat (`simdnbt` / `fastnbt`) yang mendukung format chunk Minecraft `1.21.8` (`DV=4554`) hingga `26.2` (`DV=4903`): `sections[].block_states.{palette, data}`, `biomes`, `SkyLight`, `BlockLight`, `Heightmaps`, dan `Status` (hanya merender chunk berstatus `minecraft:full` / setara).
    - Penanganan benar *bit-unpacking* `data` array MC 1.16+ (tidak melintasi batas `u64` — *non-spanning*).
    - Unit test menggunakan fixture chunk sintetik & sampel read-only 1 file `.mca` dari `/home/nnaup/Server/Game/Hoshisora_26.2/world/dimensions/minecraft/overworld/region/`.
  - **Verification Gate:** `cargo test -p mc-anvil && cargo clippy -p mc-anvil -- -D warnings`

- **Task 2B `[GEMINI-SMALL]` — `companion-mod/` (Fabric 26.2 Java 25 Companion Mod)**
  - **Owned Paths:** `companion-mod/**`
  - **Deliverables:**
    - Proyek Gradle/Java ringan mengacu ke JAR lokal `/home/nnaup/Server/Game/Hoshisora_26.2/versions/26.2/server-26.2.jar` + `mods/fabric-api-*.jar` + `mods/polymer-bundled-*.jar` + `mods/easyauth-*.jar` + `mods/vanish-*.jar` (compileOnly, tanpa membundel dependensi besar; target ukuran `.jar` `< 50 KB`).
    - Eksporter `hoshisora-maps-manifest.json` saat `ServerLifecycleEvents.SERVER_STARTED` sesuai skema `BlockAppearanceManifest` di Seksi 4.1 (mencakup vanilla, `PolymerBlock`, `PolymerTexturedBlock`, dan blok display-entity `polymer-blocks`).
    - Pengirim snapshot player `1 Hz` non-blocking (di background thread agar `Server thread` 0 ms lag) ke Unix Domain Socket (`java.net.UnixDomainSocketAddress`, fitur standar Java 16+) dengan 5 filter privasi wajib (EasyAuth, Vanish, Sneaking, Hidden Zones, `/map hide`) + ekstraksi `skin_hash` dari Base64 textures `GameProfile`.
    - Command Brigadier `/map hide`, `/map show`, dan `/map marker <add|remove|list>` (permission level 2+ untuk marker).
  - **Verification Gate:** `cd companion-mod && ./gradlew build` (atau build script kompilasi bersih melawan MC 26.2 lokal) + unit test parser Base64 `skin_hash` & filter privasi.

- **Task 2C `[GEMINI-SMALL]` — Generator Konfigurasi Proxy & Template Deployment**
  - **Owned Paths:** `deploy/**`, `crates/hoshisora-cli/src/proxy_gen.rs`
  - **Deliverables:**
    - Modul murni penghasil konfigurasi untuk `--target caddy` (mendukung mode standar maupun mode **SafeLine WAF Zona 1 + Zero-502 Fallback** sesuai `/etc/caddy/Caddyfile`), `--target nginx`, dan `--target safeline`, baik untuk root domain maupun subpath (`base_path = "/map"`).
    - Unit file `deploy/systemd/hoshisora-maps.service` dengan `Nice=15`, `IOSchedulingClass=idle`, `CPUQuota=150%`, `MemoryMax=600M`, `MemoryHigh=450M`, dan hardening keamanan (`ProtectSystem=strict`, `ReadOnlyPaths=/home/nnaup/Server/Game/Hoshisora_26.2/world`).
    - Unit test snapshot memastikan output Caddy/Nginx/SafeLine valid untuk root `/` maupun subpath `/map`.
  - **Verification Gate:** `cargo test -p hoshisora-cli proxy_gen`

---

### Fase 3 — Pipeline Aset Polymer & Security Chunk Slicer (Paralel 2 Agent)
*Prerequisite: Task 2A & 2B lulus gate.*

- **Task 3A `[GEMINI-BIG]` — `crates/polymer-assets` (Vanilla + Polymer Resourcepack Resolver)**
  - **Owned Paths:** `crates/polymer-assets/**`
  - **Deliverables:**
    - Sub-modul pengunduh/pencache sekali jalan aset tekstur & blockstates/models client resmi Minecraft `26.2` dari manifest Mojang ke `assets-cache/26.2/` (hanya folder `assets/minecraft/{blockstates,models,textures/block,textures/colormap}`, membuang suara/class sehingga hemat disk `< 25 MB`).
    - Overlay layer yang menumpuk `/srv/https/cdn/files/game/minecraft/polymer/resources+pack.zip` di atas aset vanilla, lalu menggabungkan `hoshisora-maps-manifest.json`.
    - Output 1 (**2D LUT**): warna rata-rata gamma-correct (`OKLab`/`sRGB linear`) per blockstate, flag *biome tint* (`grass.png`, `foliage.png`, air), opasitas/translucent, dan emisi cahaya.
    - Output 2 (**3D GPU Atlas**): `atlas.webp` (power-of-two sprite sheet seluruh tekstur blok aktif) + `models.bin` (definisi cuboid elemen model untuk blok penuh, slab, tangga, pagar, tanaman silang, serta furnitur custom Polymer seperti `tsa:acacia_bench` / `polydecorations` / `farmersdelight`).
  - **Verification Gate:** `cargo test -p polymer-assets && cargo clippy -p polymer-assets -- -D warnings` (termasuk test resolusi terhadap `/srv/https/cdn/files/game/minecraft/polymer/resources+pack.zip` asli!).

- **Task 3B `[GEMINI-BIG]` — `crates/chunk-slicer` (On-Demand 3D Extractor + Anti-X-Ray)**
  - **Owned Paths:** `crates/chunk-slicer/**`
  - **Deliverables:**
    - Ekstraktor area `(dim, center_cx, center_cz, radius)` langsung dari `.mca` via `mc-anvil`.
    - Implementasi **Anti-X-Ray Surface Exposure Filter** + masking `HiddenZone`:
      - Menghapus seluruh NBT block entity (chest, sign pribadi, barrel, shulker) — nol kebocoran inventori;
      - Menandai blok yang tidak memiliki tetangga non-opaque di 6 arah mata angin sebagai `HIDDEN_SOLID` (sehingga semua ore terpendam & ruang bawah tanah tertutup hilang total dari payload).
    - Kompresor ke format biner `H3D1` + `zstd` level 3 + cache RAM berbasis berat byte (`64 MB` maksimum ketat).
    - **Mandatory Security Test:** Unit test membuat chunk tiruan berisi `minecraft:diamond_ore`, `minecraft:ancient_debris`, dan `minecraft:chest` yang terkubur di bawah tanah serta di dalam `HiddenZone`, lalu memverifikasi **0 byte** referensi blok tersebut muncul di output `FilteredChunkShell`!
  - **Verification Gate:** `cargo test -p chunk-slicer && cargo clippy -p chunk-slicer -- -D warnings`

---

### Fase 4 — Engine 2D, Engine WASM WebGPU 3D, & Modern Web UI (Paralel 3 Agent)
*Prerequisite: Task 3A & 3B lulus gate (Task 4C dapat mulai paralel sejak Fase 1).*

- **Task 4A `[GEMINI-BIG]` — `crates/tile-engine` (2D Incremental Renderer & SQLite WAL Store)**
  - **Owned Paths:** `crates/tile-engine/**`
  - **Deliverables:**
    - Scanner inkremental yang membandingkan header `4096 byte` timestamp `.mca` terhadap tabel `region_state` di SQLite; hanya me-render chunk yang berubah dan meng-update mipmap parent (`Z-1 .. Z-6`) yang terdampak.
    - **Overworld & End Renderer:** Top-down raymarch dengan *heightmap hillshade* (arah matahari barat-laut), *ambient occlusion* tebing, *water depth absorption* (air dangkal pirus $\rightarrow$ laut dalam biru tua), *biome colormap blending* (`3×3` / `5×5` kernel halus), serta layer `Day` & `Night` (memancarkan cahaya blok `light_emission` seperti lentera/lava/stove menyala).
    - **Nether Auto Roof-Cut Renderer:** Scan dari `Y=122` turun mencari rongga udara pertama dengan lantai solid untuk layer utama Nether, ditambah layer opsional `Nether Roof` (`Y=127..128` ke atas) bagi jalur transportasi atap bedrock.
    - Pembatasan pekerja ketat dengan thread pool `rayon` ukuran `config.render.worker_threads` (default `2`) + encoding WebP kompak ke `*.tiles.db`.
  - **Verification Gate:** `cargo test -p tile-engine && cargo clippy -p tile-engine -- -D warnings` (termasuk benchmark ukuran tile 1 region `.mca` Hoshisora memastikan cepat & ukuran kecil).

- **Task 4B `[GEMINI-BIG]` — `crates/wasm-3d` (Client-Side Greedy Mesher + WebGPU / WebGL2)**
  - **Owned Paths:** `crates/wasm-3d/**`
  - **Deliverables:**
    - Crate `cdylib` (`wasm32-unknown-unknown` dengan `wasm-bindgen`, tanpa bloat std yang tidak perlu; dioptimasi `wasm-opt -Oz` `< 250 KB`).
    - Dekoder `zstd` ringan (`ruzstd` pure-Rust di WASM) untuk membuka paket `H3D1` di dalam Web Worker tanpa menahan main thread UI.
    - **Greedy Mesher** untuk permukaan kubus standar + **Custom Element Mesher** untuk blok furnitur/dekorasi Polymer dari `models.bin`, lengkap dengan *4-corner smooth vertex ambient occlusion* dan pewarnaan biome.
    - Renderer **WebGPU** (shader WGSL untuk opaque pass, alpha-cutout daun/tanaman, dan translucent air/kaca + pencahayaan matahari Day/Night & blocklight) dengan **fallback WebGL2** otomatis jika browser pengunjung belum mengaktifkan WebGPU, plus kontrol kamera orbit/free-fly halus.
  - **Verification Gate:** `cargo test -p wasm-3d && cargo check -p wasm-3d --target wasm32-unknown-unknown`

- **Task 4C `[GEMINI-SMALL]` — `web/` (Modern Web Guidance Native Frontend)**
  - **Owned Paths:** `web/**`
  - **Kewajiban Pertama:** Jalankan `npx -y modern-web-guidance@latest search` & `retrieve` untuk `dialog`, `popover`, `anchor positioning`, `view transitions`, `container queries`, dan `dark mode` sebelum menulis kode!
  - **Deliverables:**
    - Antarmuka peta gelap modern berestetika tinggi (*glassmorphism* ringan dengan kontras WCAG AA, ramah layar sentuh mobile maupun desktop) menggunakan HTML5 murni + CSS Baseline + TypeScript tipis:
      - **2D Slippy Map Canvas:** Pan/zoom 60fps (mouse wheel, pinch-zoom mobile), tile prefetching, cross-fade mulus antar level zoom, koordinat `(X, Z, Chunk, Region)` live di pojok layar.
      - **Tombol "3D View" Kontekstual:** Membuka/memadukan viewport 3D (`bridge3d.ts`) tepat di titik koordinat yang sedang dilihat menggunakan View Transitions API.
      - **HUD Controls (`popover="auto"` + CSS Anchor Positioning):** Pemilih dimensi (`Overworld`, `Nether`, `The End`), switch `Day / Night`, switch `Nether Roof` (muncul kontekstual saat di Nether), dan toggle daftar player online.
      - **Live Player Overlay (`live.ts`):** Menampilkan kepala skin player + nametag, interpolasi gerak halus `1s`, klik nama player di sidebar untuk *follow camera*, dan otomatis fallback WebSocket $\rightarrow$ SSE jika WS gagal.
      - **Command / Search Modal (`<dialog>` via `Ctrl+K` / tombol cari):** Lompat instan ke koordinat `X Z`, nama player online, atau Public Marker.
      - **Ruler / Measure Tool (`tools.ts`):** Klik multi-titik untuk mengukur jarak blok Euclidean, jarak Manhattan/Nether portal (`÷8` / `×8` kalkulator koordinat Nether otomatis!), dan luas area chunk/blok.
      - **Local Browser Bookmarks (`tools.ts`):** Simpan titik favorit pribadi di browser (`localStorage`) + tombol salin **Shareable URL** (`#overworld:576:67:-787:4:2d`).
  - **Verification Gate:** `cd web && bun run build` + verifikasi ukuran bundle JS awal `< 50 KB` gzipped.

---

### Fase 5 — Integrasi Server `hoshisora-cli` (`Axum`)
*Prerequisite: Fase 2C, 3B, 4A, 4B, 4C lulus gate.*

- **Task 5.1 `[GEMINI-BIG]` — `crates/hoshisora-cli` HTTP/WS/SSE Server & Scheduler**
  - **Owned Paths:** `crates/hoshisora-cli/**`
  - **Deliverables:**
    - Server `axum` tunggal yang menyajikan:
      - Static assets `web/dist` + WASM 3D tersemat (`rust-embed` atau folder `dist/`, dengan `Content-Encoding: br/zstd/gzip` & cache immutable);
      - `GET /api/v1/meta` (daftar dimensi, spawn, world border, batas zoom, revisi aset);
      - `GET /api/v1/tiles/{dim}/{layer}/{z}/{tx}/{tz}.webp` (baca instan dari koneksi pool read-only SQLite WAL + `ETag` `304 Not Modified`);
      - `GET /api/v1/chunk3d/{dim}/{cx}/{cz}` (panggil `chunk-slicer` + `64 MB` LRU + rate-limit per IP);
      - `GET /api/v1/assets/atlas.webp` & `GET /api/v1/assets/models.bin`;
      - `GET /api/v1/avatar/{skin_hash}.webp` (render & cache kepala skin `16×16` dari tekstur Mojang/Ely.by);
      - `GET /api/v1/markers` (gabungan marker publik dari `config.toml` + `world/hoshisora-maps-markers.json`);
      - `GET /api/v1/live/ws` & `GET /api/v1/live/sse` (broadcast `tokio::sync::broadcast` hemat memori dari listener Unix socket companion mod);
      - `GET /healthz` (untuk healthcheck Zero-502 Caddy & SafeLine WAF).
    - Dukungan penuh `base_path` (semua route & path aset HTML menyesuaikan dinamis bila dipasang di balik `/map`).
    - Subcommands CLI: `setup-assets`, `render [--full | --dim ...]`, `serve`, `proxy-config`, dan `doctor`.
  - **Verification Gate:** `cargo test --workspace && cargo build --release`

---

### Fase 6 — Uji Validasi Dunia Nyata Hoshisora 26.2 & Audit Ponytail
*Prerequisite: Fase 5 lulus gate.*

- **Task 6.1 `[GEMINI-BIG]` — Uji Integrasi Non-Destruktif & Audit Akhir**
  - **Deliverables:**
    1. Jalankan `hoshisora-maps setup-assets` dan uji render sampel region aktif Hoshisora (`Overworld`, `Nether` dengan roof-cut, `The End`) menggunakan `nice -n 15 ionice -c3` sambil memantau CPU/RAM & log tmux `minecraft:0.2` (memastikan 0 gangguan ke server Minecraft aktif!).
    2. Verifikasi ukuran database tile hasil render, waktu respons HTTP `< 5 ms` untuk cached tile, jalannya mode 3D WebGPU/WebGL2 dengan blok Polymer, dan uji simulasi fallback WebSocket $\rightarrow$ SSE.
    3. Jalankan prosedur **`/ponytail-audit`** menyeluruh pada seluruh repositori: pangkas kode mati, pastikan setiap jalur berisiko punya test, dan konfirmasi kepatuhan penuh terhadap semua 9 Goal proyek.

---

## 7. Ringkasan Target Anggaran & Kualitas (Definition of Done)

- [x] **Goal 1 (`ponytail`):** Terpasang di plugin Antigravity & di dalam workspace (`AGENTS.md`, `.agents/rules/ponytail.md`, `.agents/skills/ponytail*`).
- [x] **Goal 2 (`modern-web-guidance`):** Terpasang di `.agents/skills/modern-web-guidance` dan diintegrasikan sebagai gerbang wajib pengembangan `web/`.
- [ ] **Goal 3 (Bleeding-Edge Rust):** Rust 2024 Edition, zero-copy `.mca` `pread`, `axum`, `tokio`, Rust $\rightarrow$ WASM + WebGPU.
- [ ] **Goal 4 (Website Map Minecraft):** Peta interaktif 2D + 3D untuk Overworld, Nether (roof-cut), dan The End dengan Day/Night, Ruler, Bookmark, & Shareable URL.
- [ ] **Goal 5 (Tiny Sized Maps):** Single-file SQLite WAL WebP untuk 2D + 0 byte file mesh 3D di disk (estimasi total seluruh world 23 GB hanya **±150–400 MB**).
- [ ] **Goal 6 (Mudah Setup Reverse Proxy):** Subcommand `proxy-config` siap pakai untuk Caddy, Nginx, & SafeLine WAF + auto-fallback SSE + dukungan `base_path`.
- [ ] **Goal 7 (Live Location Player):** Update `1 Hz` dengan kepala skin (Mojang/SkinRestorer/Ely.by) & 5 filter privasi otomatis.
- [ ] **Goal 8 (Multi-Agent Ready):** Kontrak `hoshisora-protocol` tunggal, *disjoint file ownership*, pemisahan tegas `[GEMINI-BIG]` vs `[GEMINI-SMALL]`, dan *hard verification gates*.
- [ ] **Goal 9 (Polymer & polymer-patch):** Ekspor `block-appearance-manifest.json` + resolusi `resources+pack.zip` sehingga blok custom & furnitur Polymer tampil akurat di 2D & 3D.
