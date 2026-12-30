// Pass 2: Bit-exact 8x8 block SAD motion estimation over packed u8 luma planes.
// Each u32 word holds 4 little-endian luma bytes. Stride must be a multiple of 4.

struct MeParams {
    width: u32,
    height: u32,
    stride: u32,
    blocks_x: u32,
    blocks_y: u32,
    search_range: i32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: MeParams;
@group(0) @binding(1) var<storage, read> cur_y: array<u32>;
@group(0) @binding(2) var<storage, read> ref_y: array<u32>;
// Output per 8x8 block: packed (best_dy: i16, best_dx: i16) in .x, best_sad: u32 in .y.
@group(0) @binding(3) var<storage, read_write> out_mv: array<vec2<u32>>;

fn load_px(buf_sel: u32, x: u32, y: u32) -> u32 {
    let idx = y * params.stride + x;
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    var word: u32 = 0u;
    if (buf_sel == 0u) {
        word = cur_y[word_idx];
    } else {
        word = ref_y[word_idx];
    }
    return (word >> shift) & 0xFFu;
}

fn sad_8x8_limit(x0: u32, y0: u32, rx0: u32, ry0: u32, limit: u32) -> u32 {
    var sad: u32 = 0u;
    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            let a = i32(load_px(0u, x0 + c, y0 + r));
            let b = i32(load_px(1u, rx0 + c, ry0 + r));
            sad = sad + u32(abs(a - b));
        }
        if (sad >= limit) {
            return sad;
        }
    }
    return sad;
}

fn pack_mv(dy: i32, dx: i32) -> u32 {
    let dy_u = u32(dy) & 0xFFFFu;
    let dx_u = u32(dx) & 0xFFFFu;
    return dy_u | (dx_u << 16u);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blk_idx = gid.x;
    let total_blocks = params.blocks_x * params.blocks_y;
    if (blk_idx >= total_blocks) {
        return;
    }

    let bx = blk_idx % params.blocks_x;
    let by = blk_idx / params.blocks_x;
    let x0 = bx * 8u;
    let y0 = by * 8u;

    let max_x = i32(params.width) - 8;
    let max_y = i32(params.height) - 8;
    // Clamp and round down to even so stride-2 search always visits dy=0 / dx=0.
    let r = (clamp(params.search_range, 0, 128) / 2) * 2;

    var best_sad = sad_8x8_limit(x0, y0, x0, y0, 0xFFFFFFFFu);
    var best_dy: i32 = 0;
    var best_dx: i32 = 0;

    if (best_sad > 0u) {
        for (var dy: i32 = -r; dy <= r; dy = dy + 2) {
            let ry = i32(y0) + dy;
            if (ry < 0 || ry > max_y) {
                continue;
            }
            for (var dx: i32 = -r; dx <= r; dx = dx + 2) {
                if (dy == 0 && dx == 0) {
                    continue;
                }
                let rx = i32(x0) + dx;
                if (rx < 0 || rx > max_x) {
                    continue;
                }
                let s = sad_8x8_limit(x0, y0, u32(rx), u32(ry), best_sad);
                if (s < best_sad) {
                    best_sad = s;
                    best_dy = dy;
                    best_dx = dx;
                }
            }
        }
    }

    out_mv[blk_idx] = vec2<u32>(pack_mv(best_dy, best_dx), best_sad);
}
