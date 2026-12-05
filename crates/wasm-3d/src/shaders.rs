/// WebGPU WGSL shader matching `bridge3d.ts` uniform/sampler/texture bindings and 12-float vertex layout.
pub const WGSL_SHADER: &str = r#"struct Uniforms {
    viewProj: mat4x4<f32>,
    sun: vec4<f32>,
    fogColor: vec4<f32>,
    camPos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var atlas: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) tile_rect: vec4<f32>,
    @location(2) tint: vec3<f32>,
    @location(3) world_pos: vec3<f32>,
};

@vertex
fn vs_main(
    @location(0) pos: vec3<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) tile_rect: vec4<f32>,
    @location(3) tint: vec3<f32>,
) -> VsOut {
    var out: VsOut;
    out.pos = u.viewProj * vec4<f32>(pos, 1.0);
    out.local_uv = local_uv;
    out.tile_rect = tile_rect;
    out.tint = tint;
    out.world_pos = pos;
    return out;
}

fn tiled_atlas_uv(local_uv: vec2<f32>, tile_rect: vec4<f32>) -> vec2<f32> {
    let rect_min = min(tile_rect.xy, tile_rect.xy + tile_rect.zw);
    let rect_max = max(tile_rect.xy, tile_rect.xy + tile_rect.zw);
    let tex_dims = max(vec2<f32>(textureDimensions(atlas)), vec2<f32>(1.0));
    let half_texel = 0.5 / tex_dims;
    let rect_mid = 0.5 * (rect_min + rect_max);
    let uv_min = min(rect_min + half_texel, rect_mid);
    let uv_max = max(rect_max - half_texel, rect_mid);
    let tiled = tile_rect.xy + fract(local_uv) * tile_rect.zw;
    return clamp(tiled, uv_min, uv_max);
}

fn is_lod_quad(tile_rect: vec4<f32>) -> bool {
    return abs(tile_rect.z) < 1e-7 && abs(tile_rect.w) < 1e-7;
}

fn sample_tex(local_uv: vec2<f32>, tile_rect: vec4<f32>) -> vec4<f32> {
    if (is_lod_quad(tile_rect)) {
        let lod_alpha = clamp(local_uv.x, 0.0, 1.0);
        return vec4<f32>(1.0, 1.0, 1.0, lod_alpha);
    }
    return textureSampleLevel(atlas, samp, tiled_atlas_uv(local_uv, tile_rect), 0.0);
}

fn shade_color(
    tex: vec4<f32>,
    tint: vec3<f32>,
    world_pos: vec3<f32>,
    local_uv: vec2<f32>,
    tile_rect: vec4<f32>,
) -> vec4<f32> {
    let fullbright = u.sun.z > 0.5;
    let ambient = select(u.sun.w, max(u.sun.w, 1.0), fullbright);
    let day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
    let moon_tint = mix(vec3<f32>(0.78, 0.85, 1.08), vec3<f32>(1.0), day_factor);
    var rgb: vec3<f32>;
    if (is_lod_quad(tile_rect)) {
        let lod_light = select(clamp(local_uv.y, 0.05, 1.0), 1.0, local_uv.y <= 0.0);
        if (fullbright) {
            rgb = tint * mix(0.88, 1.0, lod_light);
        } else {
            rgb = tint * lod_light * ambient * moon_tint;
        }
    } else {
        var lit_tint = tint;
        if (fullbright) {
            let peak = max(tint.r, max(tint.g, tint.b));
            let target_luma = mix(0.84, 1.0, clamp(peak, 0.0, 1.0));
            let boost = clamp(target_luma / max(peak, 0.015), 1.0, 14.0);
            lit_tint = min(tint * boost, vec3<f32>(1.0));
        }
        rgb = tex.rgb * lit_tint * ambient * moon_tint;
    }
    if (u.camPos.w > u.fogColor.w) {
        let dist = distance(world_pos, u.camPos.xyz);
        let fog_t = clamp((dist - u.fogColor.w) / max(u.camPos.w - u.fogColor.w, 1.0), 0.0, 1.0);
        rgb = mix(rgb, u.fogColor.rgb, fog_t * fog_t);
    }
    return vec4<f32>(rgb, tex.a);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (u.sun.x < 1e4 && in.world_pos.y > u.sun.x) {
        discard;
    }
    let tex = sample_tex(in.local_uv, in.tile_rect);
    if (tex.a < 0.1) {
        discard;
    }
    return shade_color(tex, in.tint, in.world_pos, in.local_uv, in.tile_rect);
}

@fragment
fn fs_cutout(in: VsOut) -> @location(0) vec4<f32> {
    if (u.sun.x < 1e4 && in.world_pos.y > u.sun.x) {
        discard;
    }
    let tex = sample_tex(in.local_uv, in.tile_rect);
    if (tex.a < 0.5) {
        discard;
    }
    let out = shade_color(tex, in.tint, in.world_pos, in.local_uv, in.tile_rect);
    return vec4<f32>(out.rgb, 1.0);
}

@fragment
fn fs_translucent(in: VsOut) -> @location(0) vec4<f32> {
    if (u.sun.x < 1e4 && in.world_pos.y > u.sun.x) {
        discard;
    }
    let tex = sample_tex(in.local_uv, in.tile_rect);
    if (tex.a < 0.01) {
        discard;
    }
    return shade_color(tex, in.tint, in.world_pos, in.local_uv, in.tile_rect);
}
"#;

/// WebGL2 ES 3.00 vertex shader matching `bridge3d.ts` attribute layout (`a_pos`, `a_local_uv`, `a_tile_rect`, `a_tint`).
pub const GLSL_VERTEX_SHADER: &str = r#"#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec2 a_local_uv;
layout(location=2) in vec4 a_tile_rect;
layout(location=3) in vec3 a_tint;
uniform mat4 u_viewProj;
out vec2 v_local_uv;
out vec4 v_tile_rect;
out vec3 v_tint;
out vec3 v_world_pos;
void main() {
    gl_Position = u_viewProj * vec4(a_pos, 1.0);
    v_local_uv = a_local_uv;
    v_tile_rect = a_tile_rect;
    v_tint = a_tint;
    v_world_pos = a_pos;
}
"#;

/// WebGL2 ES 3.00 fragment shader matching `bridge3d.ts` (`u_atlas`, `u_sun`, `u_fogColor`, `u_camPos`, `u_translucent`, `u_pass`, `fragColor`).
pub const GLSL_FRAGMENT_SHADER: &str = r#"#version 300 es
precision highp float;
in vec2 v_local_uv;
in vec4 v_tile_rect;
in vec3 v_tint;
in vec3 v_world_pos;
uniform sampler2D u_atlas;
uniform vec4 u_sun;
uniform vec4 u_fogColor;
uniform vec4 u_camPos;
uniform float u_translucent;
uniform int u_pass;
out vec4 fragColor;
vec2 tiled_atlas_uv() {
    vec2 rect_min = min(v_tile_rect.xy, v_tile_rect.xy + v_tile_rect.zw);
    vec2 rect_max = max(v_tile_rect.xy, v_tile_rect.xy + v_tile_rect.zw);
    vec2 tex_dims = max(vec2(textureSize(u_atlas, 0)), vec2(1.0));
    vec2 half_texel = 0.5 / tex_dims;
    vec2 rect_mid = 0.5 * (rect_min + rect_max);
    vec2 uv_min = min(rect_min + half_texel, rect_mid);
    vec2 uv_max = max(rect_max - half_texel, rect_mid);
    vec2 tiled = v_tile_rect.xy + fract(v_local_uv) * v_tile_rect.zw;
    return clamp(tiled, uv_min, uv_max);
}
void main() {
    if (u_sun.x < 1e4 && v_world_pos.y > u_sun.x) {
        discard;
    }
    bool is_lod = abs(v_tile_rect.z) < 1e-7 && abs(v_tile_rect.w) < 1e-7;
    vec4 tex;
    if (is_lod) {
        float lod_alpha = clamp(v_local_uv.x, 0.0, 1.0);
        tex = vec4(1.0, 1.0, 1.0, lod_alpha);
    } else {
        tex = texture(u_atlas, tiled_atlas_uv());
    }
    float cutoff = (u_pass == 2 || u_translucent > 0.5) ? 0.01 : (u_pass == 1 ? 0.5 : 0.1);
    if (tex.a < cutoff) {
        discard;
    }
    bool fullbright = u_sun.z > 0.5;
    float ambient = fullbright ? max(u_sun.w, 1.0) : u_sun.w;
    float day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
    vec3 moon_tint = mix(vec3(0.78, 0.85, 1.08), vec3(1.0), day_factor);
    vec3 rgb;
    if (is_lod) {
        float lod_light = v_local_uv.y <= 0.0 ? 1.0 : clamp(v_local_uv.y, 0.05, 1.0);
        if (fullbright) {
            rgb = v_tint * mix(0.88, 1.0, lod_light);
        } else {
            rgb = v_tint * lod_light * ambient * moon_tint;
        }
    } else {
        vec3 lit_tint = v_tint;
        if (fullbright) {
            float peak = max(v_tint.r, max(v_tint.g, v_tint.b));
            float target_luma = mix(0.84, 1.0, clamp(peak, 0.0, 1.0));
            float boost = clamp(target_luma / max(peak, 0.015), 1.0, 14.0);
            lit_tint = min(v_tint * boost, vec3(1.0));
        }
        rgb = tex.rgb * lit_tint * ambient * moon_tint;
    }
    if (u_camPos.w > u_fogColor.w) {
        float dist = distance(v_world_pos, u_camPos.xyz);
        float fog_t = clamp((dist - u_fogColor.w) / max(u_camPos.w - u_fogColor.w, 1.0), 0.0, 1.0);
        rgb = mix(rgb, u_fogColor.rgb, fog_t * fog_t);
    }
    fragColor = vec4(rgb, u_pass == 1 ? 1.0 : tex.a);
}
"#;
