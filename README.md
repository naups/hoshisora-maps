# Hoshisora Maps v2

Peta web Minecraft yang membaca world Java Edition langsung dari berkas region `.mca`. Jelajahi Overworld, Nether, dan End dalam 2D, lalu pilih **3D View** untuk melihat bangunan di sekitar kamera.

[Peta MinecraftBaru](https://map.gapin.my.id/) · [Contoh konfigurasi](config.example.toml) · [Versi sebelumnya](https://github.com/naups/hoshisora-maps/tree/v1-old)

## Menjalankan dari sumber

Siapkan Rust stable dengan `rustup`, Bun, dan akses baca ke world. Jalankan dari root repositori. Versi `wasm-bindgen-cli` harus sama dengan `wasm-bindgen` di `Cargo.lock`.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
cargo build --release --locked -p hoshisora-cli
cargo build --release --locked -p wasm-3d --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir web/public/wasm \
  target/wasm32-unknown-unknown/release/wasm_3d.wasm
(cd web && bun install --frozen-lockfile && bun run build)
cp -n config.example.toml config.toml
```

Sesuaikan `config.toml` sebelum menjalankan server:

- **World:** isi `minecraft.world_dir` dan `minecraft.mc_version` sesuai server. Gunakan `server.data_dir` terpisah untuk setiap world agar tile lama tidak ikut ditampilkan.
- **Aset:** arahkan `polymer_pack` dan `manifest_path` ke berkas yang sesuai. Untuk blok mod, isi `mods_dir` atau `extra_asset_dirs` dengan direktori JAR yang berisi model dan tekstur klien. World, JAR, dan paket tekstur tidak disertakan di repositori.
- **3D:** gunakan `render.max_3d_chunk_radius` lebih dari nol. Aktifkan `enable_3d_lod` untuk menampilkan medan jauh dengan detail lebih rendah.
- **Pembaruan:** `scan_interval_secs = 300` memindai perubahan setiap lima menit. Isi `live_socket = ""` jika tidak memakai [mod pendamping](companion-mod/) untuk posisi pemain.

```sh
MAP=./target/release/hoshisora-maps
"$MAP" doctor --config config.toml
"$MAP" setup-assets --config config.toml
"$MAP" render --config config.toml
"$MAP" serve --config config.toml
```

Buka [localhost:8125](http://127.0.0.1:8125/). Render pertama membangun tile 2D di SQLite. Saat beralih ke 3D, browser mengambil chunk di sekitar kamera dan membentuk geometri dengan WebAssembly. Gunakan browser dengan WebGPU atau WebGL2.

## Deployment

Contoh konfigurasi [systemd](deploy/systemd/), [Caddy](deploy/caddy/), dan [Nginx](deploy/nginx/) tersedia di `deploy/`. Publikasikan seluruh `web/dist` bersama daemon dari revisi yang sama. Setelah mengganti mod atau resource pack, jalankan kembali `setup-assets` dan mulai ulang daemon.

Model mesin Create ditampilkan dalam posisi statis. Beberapa roda memakai pendekatan bentuk balok, dan pola tekstur tersambung dari mod tidak selalu sama dengan tampilan di dalam game.
