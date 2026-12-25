"""推理引擎内部使用的分页 INT8 写入和带缓存的 Prefill 读取。"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _quant_store(x, pool, scales, head, d, DIM: tl.constexpr):
    # 每个 token 的每个 KV 头有一个独立的 FP32 scale。与 kv_quant.py 的舍入方式一致。
    peak = tl.max(tl.abs(x), axis=0)
    scale = tl.where(peak > 0, peak * (1.0 / 127.0), 1.0)
    code = libdevice.rint(tl.div_rn(x, scale))
    tl.store(pool + head * DIM + d, tl.maximum(-127., tl.minimum(127., code)).to(tl.int8))
    tl.store(scales + head, scale)


@triton.jit
def _store(k, v, k_stride, v_stride, kc, vc, ks, vs, slots, num_slots,
           HEADS: tl.constexpr, DIM: tl.constexpr):
    token = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(slots + token)
    if slot < 0 or slot >= num_slots:
        return
    d = tl.arange(0, DIM)
    src = h * DIM + d
    # V 可能是 QKV 投影拆出的视图，token 之间的步长与 K 不同。
    key = tl.load(k + token.to(tl.int64) * k_stride + src).to(tl.float32)
    value = tl.load(v + token.to(tl.int64) * v_stride + src).to(tl.float32)
    head = slot.to(tl.int64) * HEADS + h
    _quant_store(key, kc, ks, head, d, DIM)
    _quant_store(value, vc, vs, head, d, DIM)


def store_int8_kv(k, v, kc, vc, ks, vs, slots):
    """调度器保证每个有效槽位只有一个写入者。跳过 -1 填充。"""
    n, heads, dim = k.shape
    assert k.shape == v.shape and k.stride()[1:] == v.stride()[1:] == (dim, 1)
    assert slots.numel() == n and kc.shape[2:] == (heads, dim)
    _store[(n, heads)](k, v, k.stride(0), v.stride(0), kc, vc, ks, vs, slots,
                      kc.size(0) * kc.size(1), heads, dim, num_warps=1)


@triton.jit
def _unpack(kc, vc, ks, vs, pages, k, v, num_pages,
            BLOCK: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, WIDTH: tl.constexpr):
    # pages 每行存放物理页号与有效长度。块表中的重复物理页共用一个临时页。
    token = tl.program_id(0)
    row = token // BLOCK
    offset = token % BLOCK
    page = tl.load(pages + row * 2)
    valid = tl.load(pages + row * 2 + 1)
    if offset >= valid or page < 0 or page >= num_pages:
        return
    src = (page.to(tl.int64) * BLOCK + offset) * HEADS
    d = tl.arange(0, WIDTH)
    mask = d < HEADS * DIM
    dst = token.to(tl.int64) * HEADS * DIM + d
    key = tl.load(kc + src * DIM + d, mask, other=0).to(tl.float32)
    value = tl.load(vc + src * DIM + d, mask, other=0).to(tl.float32)
    tl.store(k + dst, key * tl.load(ks + src + d // DIM, mask, other=0.), mask)
    tl.store(v + dst, value * tl.load(vs + src + d // DIM, mask, other=0.), mask)


def unpack_int8_pages(kc, vc, ks, vs, pages):
    """仅为本层本轮要读的物理页创建临时 BF16 K/V。"""
    n, block, heads, dim = kc.shape
    out = torch.empty((2, len(pages), block, heads, dim), device=kc.device, dtype=torch.bfloat16)
    k, v = out.unbind()
    _unpack[(len(pages) * block,)](kc, vc, ks, vs, pages, k, v, n, block, heads, dim, triton.next_power_of_2(heads * dim))
    return k, v
