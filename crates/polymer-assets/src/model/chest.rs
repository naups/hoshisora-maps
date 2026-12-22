use super::{FACE_EAST, FACE_WEST, ResolvedCuboid, apply_blockstate_rotation, make_box};
use crate::pack::LayeredAssetSource;
use image::{Rgba, RgbaImage, imageops};

// Closed chest, facing north. The left half connects east; split the clasp at the seam.
pub(super) fn closed(kind: &str, yaw: i32) -> [ResolvedCuboid; 3] {
    let (skin, x0, x1, lock0, lock1, seam) = match kind {
        "left" => ("normal_left", 1., 16., 15., 16., Some(FACE_EAST)),
        "right" => ("normal_right", 0., 15., 0., 1., Some(FACE_WEST)),
        _ => ("normal", 1., 15., 7., 9., None),
    };
    let part = |from: [f32; 3], to: [f32; 3], name: &str| {
        let mut c = make_box(
            from.map(|v| v / 16.),
            to.map(|v| v / 16.),
            [""; 6],
            false,
            false,
        );
        for (face, side) in c
            .faces
            .iter_mut()
            .flatten()
            .zip(["bottom", "top", "front", "back", "side", "side"])
        {
            face.uv = [0., 0., 16., 16.];
            face.tex_id = match (name, side) {
                ("lock", _) => "hoshisora:chest/normal/lock".into(),
                ("lid", "top") => format!("hoshisora:chest/{skin}/top_{yaw}"),
                _ => format!("hoshisora:chest/{skin}/{name}_{side}"),
            };
        }
        if let Some(i) = seam {
            c.faces[i] = None;
        }
        apply_blockstate_rotation(&mut c, 0, yaw);
        c
    };
    let mut base = part([x0, 0., 1.], [x1, 9., 15.], "base");
    let mut lid = part([x0, 9., 1.], [x1, 14., 15.], "lid");
    base.faces[super::FACE_UP] = None;
    lid.faces[super::FACE_DOWN] = None;
    [base, lid, part([lock0, 7., 0.], [lock1, 11., 1.], "lock")]
}

// Entity skins are unfolded 64×64 sheets, not block sprites. Crop before atlas packing.
pub(crate) fn tile(source: &LayeredAssetSource, key: &str) -> Option<RgbaImage> {
    let (skin, face) = key.strip_prefix("hoshisora:chest/")?.split_once('/')?;
    let width = match skin {
        "normal" => 14,
        "normal_left" | "normal_right" => 15,
        _ => return None,
    };
    let side = if skin == "normal_left" { 14 + width } else { 0 };
    let (x, y, w, h) = match face {
        "base_bottom" => (14, 19, width, 14),
        "base_front" => (28 + width, 33, width, 9),
        "base_back" => (14, 33, width, 9),
        "base_side" => (side, 33, 14, 9),
        "lid_front" => (28 + width, 14, width, 5),
        "lid_back" => (14, 14, width, 5),
        "lid_side" => (side, 14, 14, 5),
        "top_0" | "top_90" | "top_180" | "top_270" => (14 + width, 0, width, 14),
        "lock" => (4, 1, 2, 4),
        _ => return None,
    };
    let path = format!("assets/minecraft/textures/entity/chest/{skin}.png");
    let sheet = source
        .read_bytes(&path)
        .and_then(|b| image::load_from_memory(&b).ok())
        .filter(|img| img.width() == img.height() && img.width().is_multiple_of(64));
    let Some(sheet) = sheet else {
        // ponytail: keep offline caches usable until setup-assets refreshes the skin sheets.
        let color = if face == "lock" {
            [186, 186, 186, 255]
        } else {
            [149, 98, 34, 255]
        };
        return Some(RgbaImage::from_pixel(16, 16, Rgba(color)));
    };
    let scale = sheet.width() / 64;
    let crop = sheet
        .crop_imm(x * scale, y * scale, w * scale, h * scale)
        .to_rgba8();
    let tile = imageops::resize(&crop, 16, 16, imageops::FilterType::Nearest);
    Some(match face {
        "top_90" => imageops::rotate270(&tile),
        "top_180" => tile,
        "top_270" => imageops::rotate90(&tile),
        _ => imageops::rotate180(&tile),
    })
}
