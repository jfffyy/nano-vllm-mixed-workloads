"""用 Qwen3 的真实 Q/K/V 分离 INT8 量化误差和分页读写误差。"""

import argparse
import csv
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from nanovllm import LLM, SamplingParams
from nanovllm.kernels.kv_quant import dequantize_kv, quantize_kv, read_kv_cache, write_kv_cache
from nanovllm.layers.attention import Attention, store_kvcache


TEXTS = {
    "chat": "我刚学完 C++，请用一个生活中的例子解释什么是缓存。",
    "numbers": "仓库周一收到 128 箱苹果，周二发出 37 箱，周三又收到 64 箱。每箱有 24 个苹果，现在有多少个苹果？",
    "document": """共享会议室使用说明
一、每间会议室每天开放时间为九点到十八点。登记时请填写团队名称、预计人数和使用起止时间。每次预约以半小时为单位，同一团队一天最多可预约两小时。
二、小会议室最多容纳六人，只配备白板。大会议室最多容纳十二人，配备投影仪和视频会议设备。需要远程连线的团队应优先预约大会议室。
三、预约人如需更改时间，请在原预约开始前至少三十分钟提交变更。预约开始后十五分钟仍无人签到，系统会释放房间，其他团队可以重新预约。
四、访客参加会议时，请由预约人在前台登记并带领入场。会议结束后，预约人负责清理白板、收回转接线并在门口终端签退。
五、每周五下午四点到六点，大会议室进行设备维护。在此期间小会议室照常开放。若维护时间调整，管理员会提前一天公布新安排。
六、如遇设备故障，请在预约页面选择房间编号，填写设备名称和故障现象。管理员收到报告后，会优先为受影响的团队安排备用设备或其他时间段。
问题：一个有八名成员的小组希望周五下午四点半与外地同事开视频会议。根据以上说明，他们的预约遇到了什么限制？""",
}


def capture(llm, layers, ids, *, all_queries=False):
    """在 RoPE 之后、Attention 计算之前取样。只接受一次完整的单请求 Prefill。"""
    captured = {}

    def record(module, args):
        q, k, v = args[:3]
        if module in captured or q.size(0) != len(ids) or k.shape != v.shape or k.size(0) != len(ids):
            raise RuntimeError("输入被分块或命中了历史前缀，需要完整的单次 Prefill")
        captured[module] = ((q if all_queries else q[-1]).clone(), k.clone(), v.clone())

    hooks = [layer.register_forward_pre_hook(record) for layer in layers]
    try:
        llm.generate([ids], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
    finally:
        for hook in hooks:
            hook.remove()
    return captured


def attend_last(q, k, v, scale):
    """最后一个 query 可以看到全部位置。用 FP32 显式计算 GQA，便于检查权重。"""
    if q.size(0) % k.size(1):
        raise ValueError("Q 头数应为 KV 头数的整数倍")
    group = q.size(0) // k.size(1)
    keys = k.float().repeat_interleave(group, dim=1)
    values = v.float().repeat_interleave(group, dim=1)
    logits = torch.einsum("hd,thd->ht", q.float(), keys) * scale
    weights = logits.softmax(-1)
    return torch.einsum("ht,thd->hd", weights, values), weights


def page_controls(k, v):
    """逻辑块 0、1 分别对应物理块 3、1。写入槽位直接列出，读取时独立按页表寻址。"""
    length, heads, dim = k.shape
    device = k.device
    if not 0 < length <= 512 or k.dtype != torch.bfloat16 or v.dtype != k.dtype:
        raise ValueError("此对照使用 1 到 512 个 token 的 BF16 K/V")
    table = torch.tensor([3, 1], dtype=torch.int32, device=device)
    slots = torch.cat((torch.arange(768, 1024, device=device), torch.arange(256, 512, device=device)))
    slots = slots[:length].int()
    pos = torch.arange(length, device=device)
    pages, offsets = table[pos // 256], pos % 256
    shape = (4, 256, heads, dim)

    # 对照一：走项目原有的 BF16 写入内核，单独检查分页。
    bf = torch.full((2, *shape), torch.nan, dtype=k.dtype, device=device)
    store_kvcache(k, v, bf[0], bf[1], slots)
    bf_k, bf_v = bf[:, pages, offsets].unbind()
    torch.testing.assert_close(bf_k, k, rtol=0, atol=0)
    torch.testing.assert_close(bf_v, v, rtol=0, atol=0)

    # 对照二：直接 INT8 往返与分页 INT8 往返，分别检查编码、scale 和还原值。
    def round_trip(x):
        q, s = quantize_kv(x, check_finite=True)
        direct = dequantize_kv(q, s, x.dtype)
        pool = torch.full(shape, -128, dtype=torch.int8, device=device)
        scales = torch.full((*shape[:-1], 1), torch.nan, dtype=torch.float32, device=device)
        write_kv_cache(x, pool, scales, slots)
        paged = read_kv_cache(pool, scales, table, length, x.dtype)
        torch.testing.assert_close(pool[pages, offsets], q, rtol=0, atol=0)
        torch.testing.assert_close(scales[pages, offsets], s, rtol=0, atol=0)
        torch.testing.assert_close(paged, direct, rtol=0, atol=0)
        return direct, paged

    kd, kp = round_trip(k)
    vd, vp = round_trip(v)
    return {
        "BF16": ((k, v), (bf_k, bf_v)),
        "K": ((kd, v), (kp, bf_v)),
        "V": ((k, vd), (bf_k, vp)),
        "KV": ((kd, vd), (kp, vp)),
    }


def compare(name, layer, q, k, v, scale):
    reference, weights = attend_last(q, k, v, scale)
    quantized_weights = None
    for mode, (direct, paged) in page_controls(k, v).items():
        output, probs = attend_last(q, *direct, scale)
        restored, _ = attend_last(q, *paged, scale)
        torch.testing.assert_close(restored, output, atol=0, rtol=0)
        if not torch.isfinite(output).all():
            raise ValueError(f"{name} 第 {layer} 层 {mode} 输出存在非有限值")
        # V 不参与打分。仅保存两种不同的权重，分别对应 BF16/V 和 K/KV。
        if mode == "K":
            quantized_weights = probs
        expected = quantized_weights if "K" in mode else weights
        torch.testing.assert_close(probs, expected, atol=0, rtol=0)
        diff = (output - reference).abs()
        cosine = F.cosine_similarity(output.flatten(), reference.flatten(), dim=0)
        row = dict(
            case=name, tokens=k.size(0), layer=layer, mode=mode,
            mae=diff.mean().item(), max_abs=diff.max().item(),
            cosine=1.0 if torch.equal(output, reference) else cosine.clamp(-1, 1).item(),
            weight_max_abs=(probs - weights).abs().max().item(),
            paging_max_abs=(restored - output).abs().max().item(),
        )
        heads = [dict(case=name, tokens=k.size(0), layer=layer, mode=mode, head=h,
                      mae=err.mean().item(), max_abs=err.max().item()) for h, err in enumerate(diff.cpu())]
        pairs = torch.stack((weights, probs), dim=-1).tolist() if mode == "K" else None
        yield row, heads, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--output-dir", type=Path, default=Path(".cache/day17"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    llm = LLM(args.model_path, enforce_eager=True, max_num_seqs=8, max_model_len=1024,
              max_num_batched_tokens=512, gpu_memory_utilization=0.5)
    modules = [m for m in llm.model_runner.model.modules() if isinstance(m, Attention)]
    layers = {i: modules[i] for i in (0, 13, 27)}
    cases = {"ids": list(range(100, 357))}
    cases.update({name: llm.tokenizer.encode(text) for name, text in TEXTS.items()})
    print(torch.cuda.get_device_name(), torch.__version__, args.model_path)
    summary, per_head, per_position = [], [], []
    for name, ids in cases.items():
        if not 0 < len(ids) <= 512:
            raise ValueError(f"{name} 的长度 {len(ids)} 超出单次 Prefill 范围")
        data = capture(llm, layers.values(), ids)
        for i, module in layers.items():
            for row, heads, pairs in compare(name, i, *data[module], module.scale):
                print(name, len(ids), i, row["mode"], f'MAE={row["mae"]:.7f} cos={row["cosine"]:.7f}')
                summary.append(row)
                per_head.extend(heads)
                if pairs is not None:
                    for h, values in enumerate(pairs):
                        for pos, (before, after) in enumerate(values):
                            per_position.append(dict(case=name, layer=i, head=h, position=pos,
                                                     token_id=ids[pos], bf16_weight=before, k_int8_weight=after))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("summary.csv", summary), ("heads.csv", per_head), ("weights.csv", per_position)):
        with (args.output_dir / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
