use super::{ResolvedCuboid, make_box};

// shortcut: static cuboid approximations until the mesh format supports Create's OBJ faces.
pub(super) fn wheel(id: &str) -> Vec<ResolvedCuboid> {
    let (radius, count, water) = match id {
        "create:block/cogwheel/block" => (8.0, 8, false),
        "create:block/large_cogwheel/block" => (16.0, 16, false),
        "create:block/large_water_wheel/block"
        | "create:block/large_water_wheel/block_extension" => (39.0, 16, true),
        _ => return Vec::new(),
    };
    let mut parts = vec![make_box(
        [0.375, 0.0, 0.375],
        [0.625, 1.0, 0.625],
        [
            "create:block/axis_top",
            "create:block/axis_top",
            "create:block/axis",
            "create:block/axis",
            "create:block/axis",
            "create:block/axis",
        ],
        false,
        false,
    )];
    let wood = "minecraft:block/oak_planks";
    let log = "minecraft:block/oak_log";
    let metal = "create:block/waterwheel_metal";
    let cog = "minecraft:block/stripped_spruce_log";
    // Dimensions are in sixteenths of a block, measured from the axle.
    let mut part = |angle: f32, width: f32, depth: f32, inner: f32, outer: f32, texture| {
        let mut c = make_box(
            [0.5 - width / 32.0, 0.5 - depth / 32.0, 0.5 + inner / 16.0],
            [0.5 + width / 32.0, 0.5 + depth / 32.0, 0.5 + outer / 16.0],
            [texture; 6],
            false,
            false,
        );
        for face in c.faces.iter_mut().flatten() {
            face.uv = [0.0, 0.0, 16.0, 16.0];
        }
        c.rot_axis = 2;
        c.rot_angle = angle;
        parts.push(c);
    };
    if water {
        part(0.0, 14.0, 14.0, -7.0, 7.0, log);
    } else {
        part(0.0, 8.0, 5.0, -4.0, 4.0, "create:block/cogwheel_axis");
    }
    for i in 0..count {
        let angle = i as f32 * 360.0 / count as f32;
        if water {
            if i % 2 == 0 {
                part(angle, 4.0, 10.0, 5.0, radius - 5.0, log);
            }
            part(angle, 14.0, 12.0, radius - 7.0, radius - 5.0, metal);
            part(angle, 2.0, 15.0, radius - 5.0, radius, wood);
        } else {
            if i % 2 == 0 {
                part(angle, 3.0, 3.0, 3.0, radius - 2.0, cog);
            }
            part(angle, 5.5, 4.0, radius - 4.5, radius - 2.0, cog);
            part(angle, 3.0, 3.0, radius - 2.0, radius + 1.0, wood);
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::apply_blockstate_rotation;

    #[test]
    fn wheel_spans_structure_cells_but_not_the_next_axle() {
        let mut wheel = wheel("create:block/large_water_wheel/block");
        for c in &mut wheel {
            apply_blockstate_rotation(c, 90, 90);
            assert!(c.from[0] >= 0.0 && c.to[0] <= 1.0);
        }
        assert!(wheel.iter().any(|c| c.to[1] > 2.5 && c.rot_axis == 1));
    }
}
