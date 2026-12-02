/// WebGPU WGSL shader matching `bridge3d.ts` uniform/sampler/texture bindings and 12-float vertex layout.
pub const WGSL_SHADER: &str = r#"struct Uniforms {
    viewProj: mat4x4<f32>,
    sun: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var atlas: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) tile_rect: vec4<f32>,
    @location(2) tint: vec3<f32>,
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

fn shade_color(tex: vec4<f32>, tint: vec3<f32>) -> vec4<f32> {
    let fullbright = u.sun.z > 0.5;
    let ambient = select(u.sun.w, max(u.sun.w, 1.0), fullbright);
    let day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
    let moon_tint = mix(vec3<f32>(0.78, 0.85, 1.08), vec3<f32>(1.0), day_factor);
    var lit_tint = tint;
    if (fullbright) {
        let peak = max(tint.r, max(tint.g, tint.b));
        let boost = clamp(0.8 / max(peak, 0.001), 1.0, 5.0);
        lit_tint = min(tint * boost, vec3<f32>(1.0));
    }
    return vec4<f32>(tex.rgb * lit_tint * ambient * moon_tint, tex.a);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas, samp, tiled_atlas_uv(in.local_uv, in.tile_rect));
    if (tex.a < 0.1) {
        discard;
    }
    return shade_color(tex, in.tint);
}

@fragment
fn fs_translucent(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas, samp, tiled_atlas_uv(in.local_uv, in.tile_rect));
    if (tex.a < 0.01) {
        discard;
    }
    return shade_color(tex, in.tint);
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
void main() {
    gl_Position = u_viewProj * vec4(a_pos, 1.0);
    v_local_uv = a_local_uv;
    v_tile_rect = a_tile_rect;
    v_tint = a_tint;
}
"#;

/// WebGL2 ES 3.00 fragment shader matching `bridge3d.ts` (`u_atlas`, `u_sun`, `u_translucent`, `fragColor`).
pub const GLSL_FRAGMENT_SHADER: &str = r#"#version 300 es
precision highp float;
in vec2 v_local_uv;
in vec4 v_tile_rect;
in vec3 v_tint;
uniform sampler2D u_atlas;
uniform vec4 u_sun;
uniform float u_translucent;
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
    vec4 tex = texture(u_atlas, tiled_atlas_uv());
    float cutoff = u_translucent > 0.5 ? 0.01 : 0.1;
    if (tex.a < cutoff) {
        discard;
    }
    bool fullbright = u_sun.z > 0.5;
    float ambient = fullbright ? max(u_sun.w, 1.0) : u_sun.w;
    float day_factor = clamp((ambient - 0.32) / 0.68, 0.0, 1.0);
    vec3 moon_tint = mix(vec3(0.78, 0.85, 1.08), vec3(1.0), day_factor);
    vec3 lit_tint = v_tint;
    if (fullbright) {
        float peak = max(v_tint.r, max(v_tint.g, v_tint.b));
        float boost = clamp(0.8 / max(peak, 0.001), 1.0, 5.0);
        lit_tint = min(v_tint * boost, vec3(1.0));
    }
    fragColor = vec4(tex.rgb * lit_tint * ambient * moon_tint, tex.a);
}
"#;
