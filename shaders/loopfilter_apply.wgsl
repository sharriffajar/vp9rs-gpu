// Pass 5b: Bit-exact VP9 filter8 horizontal deblocking pass matching vp9rs-core loopfilter.rs.
// Each thread processes one 8-pixel-wide horizontal edge at (bx * 8, by * 8), reading/writing
// rows y-3..y+2 (strictly disjoint across by * 8 for interior 8-row edges => race-free!).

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

    // Copy this block's 8x8 pixels first so unfiltered pixels pass through intact.
    var rows: array<array<i32, 8>, 8>;
    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            rows[r][c] = load_u8(x0 + c, y0 + r);
        }
    }

    // Apply horizontal filter8 on edge y0 when inside bounds (modifies rows y0-3..y0+2).
    if (y0 >= 4u && y0 + 3u < params.height) {
        var op2: array<i32, 8>;
        var op1: array<i32, 8>;
        var op0: array<i32, 8>;
        var oq0: array<i32, 8>;
        var oq1: array<i32, 8>;
        var oq2: array<i32, 8>;
        var any_filtered: bool = false;

        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let x = x0 + i;
            let p3 = load_u8(x, y0 - 4u);
            let p2 = load_u8(x, y0 - 3u);
            let p1 = load_u8(x, y0 - 2u);
            let p0 = load_u8(x, y0 - 1u);
            let q0 = rows[0][i];
            let q1 = rows[1][i];
            let q2 = rows[2][i];
            let q3 = rows[3][i];

            op2[i] = p2;
            op1[i] = p1;
            op0[i] = p0;
            oq0[i] = q0;
            oq1[i] = q1;
            oq2[i] = q2;

            let mask_ok = abs(p3 - p2) <= params.lim
                && abs(p2 - p1) <= params.lim
                && abs(p1 - p0) <= params.lim
                && abs(q3 - q2) <= params.lim
                && abs(q2 - q1) <= params.lim
                && abs(q1 - q0) <= params.lim
                && (abs(p0 - q0) * 2 + (abs(p1 - q1) >> 1u)) <= params.mblim;

            if (!mask_ok) {
                continue;
            }
            any_filtered = true;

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
                oq0[i] = clamp(qs0 - f1 + 128, 0, 255);
                op0[i] = clamp(ps0 + f2 + 128, 0, 255);
                if (!hev) {
                    let outer = (f1 + 1) >> 1u;
                    oq1[i] = clamp(qs1 - outer + 128, 0, 255);
                    op1[i] = clamp(ps1 + outer + 128, 0, 255);
                }
            } else {
                op2[i] = (p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3u;
                op1[i] = (p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3u;
                op0[i] = (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3u;
                oq0[i] = (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3u;
                oq1[i] = (p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3u;
                oq2[i] = (p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3u;
            }
        }

        if (any_filtered) {
            let rm3 = (y0 - 3u) * stride_w + x0_w;
            let rm2 = (y0 - 2u) * stride_w + x0_w;
            let rm1 = (y0 - 1u) * stride_w + x0_w;
            dst_plane[rm3] = pack4(op2[0], op2[1], op2[2], op2[3]);
            dst_plane[rm3 + 1u] = pack4(op2[4], op2[5], op2[6], op2[7]);
            dst_plane[rm2] = pack4(op1[0], op1[1], op1[2], op1[3]);
            dst_plane[rm2 + 1u] = pack4(op1[4], op1[5], op1[6], op1[7]);
            dst_plane[rm1] = pack4(op0[0], op0[1], op0[2], op0[3]);
            dst_plane[rm1 + 1u] = pack4(op0[4], op0[5], op0[6], op0[7]);
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                rows[0][i] = oq0[i];
                rows[1][i] = oq1[i];
                rows[2][i] = oq2[i];
            }
        } else {
            let rm3 = (y0 - 3u) * stride_w + x0_w;
            let rm2 = (y0 - 2u) * stride_w + x0_w;
            let rm1 = (y0 - 1u) * stride_w + x0_w;
            dst_plane[rm3] = src_plane[rm3];
            dst_plane[rm3 + 1u] = src_plane[rm3 + 1u];
            dst_plane[rm2] = src_plane[rm2];
            dst_plane[rm2 + 1u] = src_plane[rm2 + 1u];
            dst_plane[rm1] = src_plane[rm1];
            dst_plane[rm1 + 1u] = src_plane[rm1 + 1u];
        }
    }

    // Write rows y0+0..y0+2 (and y0+3..y0+4 unconditionally; rows y0+5..y0+7 may be written
    // by the next block's edge above y0+8 if that edge filters, so guard only when last row).
    for (var r: u32 = 0u; r < 5u; r = r + 1u) {
        let rw = (y0 + r) * stride_w + x0_w;
        dst_plane[rw] = pack4(rows[r][0], rows[r][1], rows[r][2], rows[r][3]);
        dst_plane[rw + 1u] = pack4(rows[r][4], rows[r][5], rows[r][6], rows[r][7]);
    }
    if (y0 + 8u >= params.height) {
        for (var r: u32 = 5u; r < 8u; r = r + 1u) {
            let rw = (y0 + r) * stride_w + x0_w;
            dst_plane[rw] = pack4(rows[r][0], rows[r][1], rows[r][2], rows[r][3]);
            dst_plane[rw + 1u] = pack4(rows[r][4], rows[r][5], rows[r][6], rows[r][7]);
        }
    }
}
