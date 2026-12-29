// Pass 5c: Bit-exact VP9 filter8 vertical deblocking pass matching vp9rs-core loopfilter.rs.
// Each thread owns one 8-pixel-tall vertical edge at (bx * 8, by * 8) and writes
// columns x0-3..x0+4 exclusively (strictly disjoint across bx * 8 => race-free!).

struct LfApplyParams {
    width: u32,
    height: u32,
    stride: u32,
    blocks_x: u32,
    blocks_y: u32,
    lim: i32,
    mblim: i32,
    hev_thr: i32,
}

@group(0) @binding(0) var<uniform> params: LfApplyParams;
@group(0) @binding(1) var<storage, read> src_plane: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_plane: array<u32>;

fn load_u8(x: u32, y: u32) -> i32 {
    let idx = y * params.stride + x;
    let word = src_plane[idx >> 2u];
    let shift = (idx & 3u) << 3u;
    return i32((word >> shift) & 0xFFu);
}

fn signed_char(v: i32) -> i32 {
    return (v << 24u) >> 24u;
}

fn pack4(a: i32, b: i32, c: i32, d: i32) -> u32 {
    return u32(a & 0xFF)
        | (u32(b & 0xFF) << 8u)
        | (u32(c & 0xFF) << 16u)
        | (u32(d & 0xFF) << 24u);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let edge_idx = gid.x;
    let total_edges = params.blocks_x * params.blocks_y;
    if (edge_idx >= total_edges) {
        return;
    }

    let bx = edge_idx % params.blocks_x;
    let by = edge_idx / params.blocks_x;
    let x0 = bx * 8u;
    let y0 = by * 8u;
    let stride_w = params.stride >> 2u;
    let x0_w = x0 >> 2u;

    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        let y = y0 + r;
        let rw = y * stride_w + x0_w;
        var q0 = load_u8(x0, y);
        var q1 = load_u8(x0 + 1u, y);
        var q2 = load_u8(x0 + 2u, y);
        let q3 = load_u8(x0 + 3u, y);
        let c4 = load_u8(x0 + 4u, y);

        if (x0 >= 4u && x0 + 3u < params.width) {
            let p3 = load_u8(x0 - 4u, y);
            var p2 = load_u8(x0 - 3u, y);
            var p1 = load_u8(x0 - 2u, y);
            var p0 = load_u8(x0 - 1u, y);

            let mask_ok = abs(p3 - p2) <= params.lim
                && abs(p2 - p1) <= params.lim
                && abs(p1 - p0) <= params.lim
                && abs(q3 - q2) <= params.lim
                && abs(q2 - q1) <= params.lim
                && abs(q1 - q0) <= params.lim
                && (abs(p0 - q0) * 2 + (abs(p1 - q1) >> 1u)) <= params.mblim;

            if (mask_ok) {
                let hev = abs(p1 - p0) > params.hev_thr || abs(q1 - q0) > params.hev_thr;
                let flat = abs(p1 - p0) <= 1
                    && abs(q1 - q0) <= 1
                    && abs(p2 - p0) <= 1
                    && abs(q2 - q0) <= 1
                    && abs(p3 - p0) <= 1
                    && abs(q3 - q0) <= 1;
                if (!flat) {
                    let ps1 = p1 - 128;
                    let ps0 = p0 - 128;
                    let qs0 = q0 - 128;
                    let qs1 = q1 - 128;
                    var filt: i32 = 0;
                    if (hev) {
                        filt = signed_char(ps1 - qs1);
                    }
                    filt = signed_char(filt + 3 * (qs0 - ps0));
                    let f1 = signed_char(filt + 4) >> 3u;
                    let f2 = signed_char(filt + 3) >> 3u;
                    q0 = clamp(qs0 - f1 + 128, 0, 255);
                    p0 = clamp(ps0 + f2 + 128, 0, 255);
                    if (!hev) {
                        let outer = (f1 + 1) >> 1u;
                        q1 = clamp(qs1 - outer + 128, 0, 255);
                        p1 = clamp(ps1 + outer + 128, 0, 255);
                    }
                } else {
                    let op2 = (p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3u;
                    let op1 = (p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3u;
                    let op0 = (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3u;
                    let oq0 = (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3u;
                    let oq1 = (p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3u;
                    let oq2 = (p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3u;
                    p2 = op2;
                    p1 = op1;
                    p0 = op0;
                    q0 = oq0;
                    q1 = oq1;
                    q2 = oq2;
                }
            }
            // Write exclusively owned word left of x0 (x0-4..x0-1).
            dst_plane[rw - 1u] = pack4(p3, p2, p1, p0);
        }

        // Write exclusively owned word right of x0 (x0+0..x0+3).
        dst_plane[rw] = pack4(q0, q1, q2, q3);

        // If this is the rightmost block, also pass through x0+4..x0+7.
        if (x0 + 8u >= params.width) {
            let c5 = load_u8(x0 + 5u, y);
            let c6 = load_u8(x0 + 6u, y);
            let c7 = load_u8(x0 + 7u, y);
            dst_plane[rw + 1u] = pack4(c4, c5, c6, c7);
        }
    }
}
