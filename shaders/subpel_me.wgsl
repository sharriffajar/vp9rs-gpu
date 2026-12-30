// Pass 2b: Bit-exact VP9 8-tap sub-pixel motion estimation (half-pel -> quarter-pel).
// Matches vp9rs_core::me::refine_subpel_8tap (EIGHTTAP_REGULAR, phases 0, 4, 8, 12).
// Input: int_mv_buf (vec2<u32>: packed (dy_px | dx_px<<16), sad).
// Output: subpel_mv_buf (vec2<u32>: packed (dy_q8 | dx_q8<<16) in 1/8-pel units, best_sad).
// Note: allow_high_precision_mv = false => outputs are always even 1/8-pel (quarter-pel).

struct SubpelParams {
    width: u32,
    height: u32,
    stride: u32,
    blocks_x: u32,
    blocks_y: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: SubpelParams;
@group(0) @binding(1) var<storage, read> cur_y: array<u32>;
@group(0) @binding(2) var<storage, read> ref_y: array<u32>;
@group(0) @binding(3) var<storage, read> int_mv_buf: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> subpel_mv_buf: array<vec2<u32>>;

fn load_u8_clamped(buf_sel: u32, x: i32, y: i32) -> i32 {
    let cx = u32(clamp(x, 0, i32(params.width) - 1));
    let cy = u32(clamp(y, 0, i32(params.height) - 1));
    let idx = cy * params.stride + cx;
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    var word: u32 = 0u;
    if (buf_sel == 0u) {
        word = cur_y[word_idx];
    } else {
        word = ref_y[word_idx];
    }
    return i32((word >> shift) & 0xFFu);
}

fn unpack_i16(v: u32) -> i32 {
    return (i32(v) << 16u) >> 16u;
}

fn get_tap(phase_q4: i32, t: i32) -> i32 {
    // Only phases 0, 4, 8, 12 occur for quarter-pel (my8 * 2, mx8 * 2).
    if (phase_q4 == 0) {
        if (t == 3) { return 128; }
        return 0;
    } else if (phase_q4 == 4) {
        if (t == 0) { return -1; }
        if (t == 1) { return 4; }
        if (t == 2) { return -16; }
        if (t == 3) { return 112; }
        if (t == 4) { return 37; }
        if (t == 5) { return -11; }
        if (t == 6) { return 4; }
        return -1;
    } else if (phase_q4 == 8) {
        if (t == 0) { return -1; }
        if (t == 1) { return 6; }
        if (t == 2) { return -19; }
        if (t == 3) { return 78; }
        if (t == 4) { return 78; }
        if (t == 5) { return -19; }
        if (t == 6) { return 6; }
        return -1;
    } else {
        // phase_q4 == 12
        if (t == 0) { return -1; }
        if (t == 1) { return 4; }
        if (t == 2) { return -11; }
        if (t == 3) { return 37; }
        if (t == 4) { return 112; }
        if (t == 5) { return -16; }
        if (t == 6) { return 4; }
        return -1;
    }
}

fn sad_subpel_8x8(x0: i32, y0: i32, my8: i32, mx8: i32, limit: u32) -> u32 {
    let my_q4 = my8 * 2;
    let mx_q4 = mx8 * 2;
    // Signed arithmetic right shift in WGSL floors toward -infinity for two's complement.
    let iy_base = my_q4 >> 4u;
    let ix_base = mx_q4 >> 4u;
    let py = my_q4 - iy_base * 16;
    let px = mx_q4 - ix_base * 16;

    var sad: u32 = 0u;
    if (py == 0 && px == 0) {
        for (var r: i32 = 0; r < 8; r = r + 1) {
            for (var c: i32 = 0; c < 8; c = c + 1) {
                let cv = load_u8_clamped(0u, x0 + c, y0 + r);
                let rv = load_u8_clamped(1u, x0 + ix_base + c, y0 + iy_base + r);
                sad = sad + u32(abs(cv - rv));
            }
            if (sad >= limit) {
                return sad;
            }
        }
        return sad;
    }

    // Pure horizontal subpel fast path: skip unused vertical filter rows and tmp buffer.
    if (py == 0) {
        for (var r: i32 = 0; r < 8; r = r + 1) {
            let ry = y0 + iy_base + r;
            for (var c: i32 = 0; c < 8; c = c + 1) {
                let rx = x0 + ix_base + c;
                var sum: i32 = 0;
                for (var t: i32 = 0; t < 8; t = t + 1) {
                    sum = sum + load_u8_clamped(1u, rx + t - 3, ry) * get_tap(px, t);
                }
                let pv = clamp((sum + 64) >> 7u, 0, 255);
                let cv = load_u8_clamped(0u, x0 + c, y0 + r);
                sad = sad + u32(abs(cv - pv));
            }
            if (sad >= limit) {
                return sad;
            }
        }
        return sad;
    }

    // Separable horizontal pass into 15x8 temp buffer (rows -3..+11).
    var tmp: array<i32, 120>;
    for (var r: i32 = 0; r < 15; r = r + 1) {
        let ry = y0 + iy_base + r - 3;
        for (var c: i32 = 0; c < 8; c = c + 1) {
            let rx = x0 + ix_base + c;
            var sum: i32 = 0;
            if (px == 0) {
                sum = load_u8_clamped(1u, rx, ry);
            } else {
                for (var t: i32 = 0; t < 8; t = t + 1) {
                    sum = sum + load_u8_clamped(1u, rx + t - 3, ry) * get_tap(px, t);
                }
                sum = clamp((sum + 64) >> 7u, 0, 255);
            }
            tmp[r * 8 + c] = sum;
        }
    }

    // Vertical pass + SAD against cur_y with per-row early exit.
    for (var r: i32 = 0; r < 8; r = r + 1) {
        for (var c: i32 = 0; c < 8; c = c + 1) {
            var sum: i32 = 0;
            for (var t: i32 = 0; t < 8; t = t + 1) {
                sum = sum + tmp[(r + t) * 8 + c] * get_tap(py, t);
            }
            let pv = clamp((sum + 64) >> 7u, 0, 255);
            let cv = load_u8_clamped(0u, x0 + c, y0 + r);
            sad = sad + u32(abs(cv - pv));
        }
        if (sad >= limit) {
            return sad;
        }
    }
    return sad;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blk = gid.x;
    let total_blocks = params.blocks_x * params.blocks_y;
    if (blk >= total_blocks) {
        return;
    }

    let bx = i32(blk % params.blocks_x);
    let by = i32(blk / params.blocks_x);
    let x0 = bx * 8;
    let y0 = by * 8;

    let mv_word = int_mv_buf[blk].x;
    let int_dy = unpack_i16(mv_word & 0xFFFFu);
    let int_dx = unpack_i16((mv_word >> 16u) & 0xFFFFu);

    var best_my8 = int_dy * 8;
    var best_mx8 = int_dx * 8;
    var best_sad = sad_subpel_8x8(x0, y0, best_my8, best_mx8, 0xFFFFFFFFu);

    // Half-pel ring (step of 4 in 1/8-pel units).
    let half_dy = array<i32, 8>(-4, 4, 0, 0, -4, -4, 4, 4);
    let half_dx = array<i32, 8>(0, 0, -4, 4, -4, 4, -4, 4);
    if (best_sad > 0u) {
        let base_my8 = best_my8;
        let base_mx8 = best_mx8;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let cy = base_my8 + half_dy[i];
            let cx = base_mx8 + half_dx[i];
            let s = sad_subpel_8x8(x0, y0, cy, cx, best_sad);
            if (s < best_sad) {
                best_sad = s;
                best_my8 = cy;
                best_mx8 = cx;
            }
        }
    }

    // Quarter-pel ring around the half-pel winner (step of 2 in 1/8-pel units).
    let q_dy = array<i32, 8>(-2, 2, 0, 0, -2, -2, 2, 2);
    let q_dx = array<i32, 8>(0, 0, -2, 2, -2, 2, -2, 2);
    if (best_sad > 0u) {
        let base_my8 = best_my8;
        let base_mx8 = best_mx8;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let cy = base_my8 + q_dy[i];
            let cx = base_mx8 + q_dx[i];
            let s = sad_subpel_8x8(x0, y0, cy, cx, best_sad);
            if (s < best_sad) {
                best_sad = s;
                best_my8 = cy;
                best_mx8 = cx;
            }
        }
    }

    let packed = (u32(best_my8) & 0xFFFFu) | ((u32(best_mx8) & 0xFFFFu) << 16u);
    subpel_mv_buf[blk] = vec2<u32>(packed, best_sad);
}
