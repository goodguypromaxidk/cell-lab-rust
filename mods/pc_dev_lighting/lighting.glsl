#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform sampler2D Texture;
uniform float u_pass;
uniform float u_shadow_darkness;
uniform float u_shadow_softness;
uniform float u_light_shafts;
uniform float u_bloom;
uniform float u_bloom_radius;
uniform float u_signal_glow;
uniform float u_quality;
uniform vec2 u_sun_dir;
uniform vec2 u_texel_size;
uniform float u_time;
uniform vec2 u_dish_center_uv;
uniform vec2 u_dish_radius_uv;
uniform float u_ribbon_pad;
uniform float u_cell_weight;

void main() {
    if (u_pass < 0.5) {
        // PASS 0: 1:1 PC Dev Blog crisp directional shadow column with round cap
        float pad = max(u_ribbon_pad, 1.0);
        float dist_norm = abs((uv.y - 0.5) * 2.0 * pad);
        float spread = u_shadow_softness * uv.x * 1.4;
        float half_w = 1.0 + spread;
        float edge_aa = mix(clamp(v_color.a * 0.45, 0.002, 0.03), 0.25 + spread, u_shadow_softness);

        float across = 1.0 - smoothstep(half_w - edge_aa, half_w + edge_aa, dist_norm);
        float cap_t = clamp(uv.x / 0.011, 0.0, 1.0);
        float cap_w = sqrt(max(0.0, 1.0 - (1.0 - cap_t) * (1.0 - cap_t)));
        float cap_mask = 1.0 - smoothstep(cap_w * half_w - edge_aa, cap_w * half_w + edge_aa, dist_norm);
        float start_mask = mix(cap_mask, 1.0, smoothstep(0.008, 0.012, uv.x));

        float alpha = across * start_mask;
        if (alpha <= 0.003) discard;
        float w = u_cell_weight * alpha * v_color.r;
        gl_FragColor = vec4(w, w, w, w);
        return;
    }

    if (u_pass < 1.5) {
        // PASS 1: Clean PC Dev Blog layered shadow composite clipped to Petri dish
        vec2 safe_r = max(u_dish_radius_uv, vec2(0.0001));
        vec2 dp = (uv - u_dish_center_uv) / safe_r;
        float dish_mask = 1.0 - smoothstep(0.996, 1.001, length(dp));
        if (dish_mask <= 0.003) discard;

        float occ = texture2D(Texture, uv).r;
        if (u_shadow_softness > 0.02 && u_quality > 1.5) {
            vec2 perp = vec2(-u_sun_dir.y, u_sun_dir.x) * u_texel_size * mix(1.0, 4.0, u_shadow_softness);
            occ = (occ * 2.0 + texture2D(Texture, clamp(uv + perp, 0.0, 1.0)).r + texture2D(Texture, clamp(uv - perp, 0.0, 1.0)).r) * 0.25;
        }

        float dark_k = mix(0.0, 1.85, u_shadow_darkness);
        float shadow_a = clamp((1.0 - exp(-occ * dark_k)) * dish_mask, 0.0, 0.72 * u_shadow_darkness);
        vec3 shadow_col = vec3(0.16, 0.18, 0.30);

        float shaft_a = 0.0;
        if (u_light_shafts > 0.005 && u_quality > 0.5) {
            float perp_coord = dot(dp, vec2(-u_sun_dir.y, u_sun_dir.x));
            float rays = 0.6 + 0.4 * sin(perp_coord * 30.0 + u_time * 0.3);
            shaft_a = clamp(exp(-occ * 4.0) * rays * u_light_shafts * 0.12 * dish_mask, 0.0, 0.20);
        }

        float out_a = clamp(shadow_a + shaft_a, 0.0, 0.85);
        vec3 out_rgb = (out_a > 0.001)
            ? (shadow_col * shadow_a + vec3(1.0, 0.96, 0.86) * shaft_a) / out_a
            : vec3(0.0);
        gl_FragColor = vec4(out_rgb, out_a);
        return;
    }

    // PASS 2 (base cell bloom via u_bloom) & PASS 3 (S1-S4 signal bioluminescence via u_signal_glow)
    float pass_intensity = (u_pass < 2.5) ? u_bloom : u_signal_glow;
    if (pass_intensity <= 0.003) discard;

    vec2 p = (uv - 0.5) * 2.0;
    float d = length(p);
    if (d >= 1.0) discard;

    float rad = clamp(u_bloom_radius, 1.0, 3.5);
    float r_core = d * rad;
    float core = exp(-r_core * r_core * 2.35) * smoothstep(1.0, 0.35, d);

    float edge_fade = 1.0 - d;
    float corona = (exp(-d * d * 3.8) * 0.52 + pow(edge_fade, 2.3) * 0.48) * smoothstep(1.0, 0.50, d);

    float scatter_boost = 0.36 + 0.20 * clamp((rad - 1.0) / 2.5, 0.0, 1.0);
    float glow = (core * 0.72 + corona * scatter_boost) * v_color.a * pass_intensity;
    if (glow <= 0.003) discard;

    float core_tint = (u_pass >= 2.5) ? clamp(core * 0.32 * v_color.a, 0.0, 0.45) : clamp(core * 0.18, 0.0, 0.25);
    vec3 out_rgb = mix(v_color.rgb, vec3(1.0), core_tint);
    gl_FragColor = vec4(out_rgb, clamp(glow, 0.0, 1.0));
}