// Pass 5: Bit-exact horizontal loop filter edge mask matching vp9rs-core loopfilter.rs.
// Each thread evaluates one 8-pixel-wide horizontal edge at (bx * 8, by * 8).

struct LfMaskParams {
    width: u32,
    height: u32,
    stride: u32,
    blocks_x: u32,
    blocks_y: u32,
    lim: u32,
    mblim: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> params: LfMaskParams;
@group(0) @binding(1) var<storage, read> plane: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_mask: array<u32>;

fn load_u8(x: u32, y: u32) -> i32 {
    let idx = y * params.stride + x;
    let word = plane[idx >> 2u];
    let shift = (idx & 3u) << 3u;
    return i32((word >> shift) & 0xFFu);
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
    let y = by * 8u;
    if (y < 4u || y + 3u >= params.height) {
        out_mask[edge_idx] = 0u;
        return;
    }
    let x0 = bx * 8u;
    let lim = i32(params.lim);
    let mblim = i32(params.mblim);
    var mask: u32 = 0u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let x = x0 + i;
        let p3 = load_u8(x, y - 4u);
        let p2 = load_u8(x, y - 3u);
        let p1 = load_u8(x, y - 2u);
        let p0 = load_u8(x, y - 1u);
        let q0 = load_u8(x, y);
        let q1 = load_u8(x, y + 1u);
        let q2 = load_u8(x, y + 2u);
        let q3 = load_u8(x, y + 3u);
        let ok = abs(p3 - p2) <= lim
            && abs(p2 - p1) <= lim
            && abs(p1 - p0) <= lim
            && abs(q3 - q2) <= lim
            && abs(q2 - q1) <= lim
            && abs(q1 - q0) <= lim
            && (abs(p0 - q0) * 2 + (abs(p1 - q1) >> 1)) <= mblim;
        if (ok) {
            mask = mask | (1u << i);
        }
    }
    out_mask[edge_idx] = mask;
}
