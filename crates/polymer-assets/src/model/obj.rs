//! Wavefront OBJ/MTL reader for `neoforge:obj` models. Vertices are already in block units.
use std::collections::HashMap;

/// One textured triangle in block-local units, with UVs in Minecraft `0..=16` space.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjTriangle {
    pub pos: [[f32; 3]; 3],
    pub uv: [[f32; 2]; 3],
    pub material: String,
}

fn index(raw: &str, len: usize) -> Option<usize> {
    let n = raw.parse::<isize>().ok()?;
    if n > 0 {
        usize::try_from(n - 1).ok().filter(|&i| i < len)
    } else if n < 0 {
        usize::try_from(len as isize + n).ok().filter(|&i| i < len)
    } else {
        None
    }
}

/// Parses `obj` text. `flip_v` mirrors V (NeoForge `flip_v: true`). Faces are fan-triangulated.
#[must_use]
pub fn parse_obj(text: &str, flip_v: bool) -> Vec<ObjTriangle> {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut material = String::new();
    let mut out = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(kind) = fields.next() else { continue };
        match kind {
            "v" => {
                let Some(x) = fields.next().and_then(|v| v.parse().ok()) else {
                    continue;
                };
                let Some(y) = fields.next().and_then(|v| v.parse().ok()) else {
                    continue;
                };
                let Some(z) = fields.next().and_then(|v| v.parse().ok()) else {
                    continue;
                };
                positions.push([x, y, z]);
            }
            "vt" => {
                let Some(u) = fields.next().and_then(|v| v.parse::<f32>().ok()) else {
                    continue;
                };
                let Some(v) = fields.next().and_then(|v| v.parse::<f32>().ok()) else {
                    continue;
                };
                uvs.push([u, if flip_v { 1.0 - v } else { v }]);
            }
            "usemtl" => material = fields.collect::<Vec<_>>().join(" "),
            "f" => {
                let tokens: Vec<_> = fields.collect();
                if tokens.len() < 3 {
                    continue;
                }
                let mut verts = Vec::with_capacity(tokens.len());
                let mut valid = true;
                for token in tokens {
                    let mut parts = token.split('/');
                    let Some(pos_idx) = parts.next().and_then(|v| index(v, positions.len())) else {
                        valid = false;
                        break;
                    };
                    let uv_idx = parts
                        .next()
                        .filter(|v| !v.is_empty())
                        .and_then(|v| index(v, uvs.len()));
                    verts.push((pos_idx, uv_idx));
                }
                if !valid {
                    continue;
                }
                for i in 1..verts.len() - 1 {
                    let tri = [verts[0], verts[i], verts[i + 1]];
                    out.push(ObjTriangle {
                        pos: tri.map(|(p, _)| positions[p]),
                        uv: tri.map(|(_, uv)| uv.map_or([0.0, 0.0], |i| uvs[i]).map(|v| v * 16.0)),
                        material: material.clone(),
                    });
                }
            }
            _ => {}
        }
    }
    out
}

#[must_use]
pub fn parse_mtl_materials(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut current = None;
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        match fields.next() {
            Some("newmtl") => current = Some(fields.collect::<Vec<_>>().join(" ")),
            Some("map_Kd") => {
                if let Some(name) = current.as_ref() {
                    out.insert(name.clone(), fields.collect::<Vec<_>>().join(" "));
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quad_and_flips_v() {
        let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0.25\nvt 1 0.25\nvt 1 0.75\nvt 0 0.75\nusemtl gear\nf 1/1 2/2 3/3 4/4";
        let tris = parse_obj(obj, true);
        assert_eq!(tris.len(), 2);
        assert_eq!(
            tris[0].pos,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
        );
        assert_eq!(
            tris[1].pos,
            [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(tris[0].uv[0][1], 12.0);
        assert_eq!(tris[0].material, "gear");
    }

    #[test]
    fn parses_missing_uv_and_negative_indices() {
        let tris = parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3//1 -2//1 -1//1", false);
        assert_eq!(tris.len(), 1);
        assert_eq!(tris[0].pos[2], [0.0, 1.0, 0.0]);
        assert_eq!(tris[0].uv, [[0.0, 0.0]; 3]);
    }

    #[test]
    fn parses_mtl_materials() {
        let mtl = "newmtl a\nmap_Kd #0\nnewmtl b\nmap_Kd #particle\n";
        let mats = parse_mtl_materials(mtl);
        assert_eq!(mats.get("a"), Some(&"#0".to_string()));
        assert_eq!(mats.get("b"), Some(&"#particle".to_string()));
    }
}
