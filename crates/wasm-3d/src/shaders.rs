/// WebGPU WGSL shader matching `bridge3d.ts` uniform/sampler/texture bindings and 8-float vertex layout.
pub const WGSL_SHADER: &str = r#"struct Uniforms {
    viewProj: mat4x4<f32>,
    sun: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var atlas: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec3<f32>,
};

@vertex
fn vs_main(
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec3<f32>,
) -> VsOut {
    var out: VsOut;
    out.pos = u.viewProj * vec4<f32>(pos, 1.0);
    out.uv = uv;
    out.tint = tint;
    return out;
}

fn shade_color(tex: vec4<f32>, tint: vec3<f32>) -> vec4<f32> {
    let day_factor = clamp((u.sun.w - 0.32) / 0.68, 0.0, 1.0);
    let moon_tint = mix(vec3<f32>(0.78, 0.85, 1.08), vec3<f32>(1.0), day_factor);
    return vec4<f32>(tex.rgb * tint * u.sun.w * moon_tint, tex.a);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas, samp, in.uv);
    if (tex.a < 0.1) {
        discard;
    }
    return shade_color(tex, in.tint);
}

@fragment
fn fs_translucent(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(atlas, samp, in.uv);
    if (tex.a < 0.01) {
        discard;
    }
    return shade_color(tex, in.tint);
}
"#;

/// WebGL2 ES 3.00 vertex shader matching `bridge3d.ts` attribute layout (`a_pos`, `a_uv`, `a_tint`).
pub const GLSL_VERTEX_SHADER: &str = r#"#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec2 a_uv;
layout(location=2) in vec3 a_tint;
uniform mat4 u_viewProj;
out vec2 v_uv;
out vec3 v_tint;
void main() {
    gl_Position = u_viewProj * vec4(a_pos, 1.0);
    v_uv = a_uv;
    v_tint = a_tint;
}
"#;

/// WebGL2 ES 3.00 fragment shader matching `bridge3d.ts` (`u_atlas`, `u_sun`, `u_translucent`, `fragColor`).
pub const GLSL_FRAGMENT_SHADER: &str = r#"#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_tint;
uniform sampler2D u_atlas;
uniform vec4 u_sun;
uniform float u_translucent;
out vec4 fragColor;
void main() {
    vec4 tex = texture(u_atlas, v_uv);
    float cutoff = u_translucent > 0.5 ? 0.01 : 0.1;
    if (tex.a < cutoff) {
        discard;
    }
    float day_factor = clamp((u_sun.w - 0.32) / 0.68, 0.0, 1.0);
    vec3 moon_tint = mix(vec3(0.78, 0.85, 1.08), vec3(1.0), day_factor);
    fragColor = vec4(tex.rgb * v_tint * u_sun.w * moon_tint, tex.a);
}
"#;
