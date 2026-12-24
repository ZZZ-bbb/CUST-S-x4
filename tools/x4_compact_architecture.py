"""Export a checked trace of the released CUST-296K x4 weights. CPU only.

Run from the repository root: py -3.11 -B tools/x4_compact_architecture.py
The diagrams describe this particular deployment, so fail if it changes shape.
"""
import hashlib
import json

import torch
from torch.nn import functional as F

from x4_compact import OUT, count, setup
from x4_compact_fast import Consistency, load_deploy


@torch.inference_mode()
def trace():
    setup()
    path = OUT / 'compact_x4.pt'
    net = load_deploy(path, 'cpu')
    assert isinstance(net, Consistency)
    core = net.core
    blocks = list(core.feats)
    assert len(blocks) == 8
    assert all(p.dtype == torch.float32 for p in net.parameters())
    assert not list(net.buffers())
    assert count(net) == sum(t.numel() for t in net.state_dict().values()) == 296013
    assert len({p.data_ptr() for p in net.parameters()}) == len(list(net.parameters()))
    groups = {key: count(getattr(core, key)) for key in
              ('to_feat', 'feats', 'upconv1', 'upconv2', 'last_conv')}
    assert list(groups.values()) == [840, 229320, 32520, 32520, 813]
    assert sum(groups.values()) == count(net)
    b = blocks[0]
    units = {name: {k: count(v) for k, v in getattr(b, name).named_children()}
             for name in ('cust', 'meda')}
    for i, block in enumerate(blocks):
        ca, ma = block.cust.attn, block.meda.attn
        assert (count(block.cust), count(block.meda), count(block.mid_conv)) == (9090, 11445, 8130)
        assert (ca.window_size, ca.group_size, ca.flank, ca.qvg.in_features, ca.qvg.out_features) == (8, 8, 16, 29, 89)
        assert (ma.rank_q, ma.rank_v, tuple(ma.qkv.weight.shape)) == (24, 24, (78, 29))
        assert block.patch_size == (20, 22, 24, 26)[i % 4]
        assert block.meda.stream_attn
        for name in units:
            assert {k: count(v) for k, v in getattr(block, name).named_children()} == units[name]
    assert count(b) * len(blocks) == count(core.feats)
    assert core.pixel_shuffle.upscale_factor == 2 and core.lrelu.negative_slope == 0.1
    log, hooks, values = {}, [], {}
    def observe(name):
        def hook(module, args, result):
            log.setdefault(name, []).append(list(result.shape))
            if name in ('last_conv', 'core'):
                values[name] = result
        return hook

    for name, mod in core.named_modules():
        if (not name or '.' not in name or name.startswith('feats.0.') or
                (name.startswith('feats.') and name.count('.') == 1)):
            hooks.append(mod.register_forward_hook(observe(name or 'core')))
    x = torch.rand((1, 3, 180, 320), generator=torch.Generator().manual_seed(2304))
    try:
        y = net(x)
    finally:
        for handle in hooks:
            handle.remove()
    for name in ['to_feat', 'feats'] + [f'feats.{i}' for i in range(len(blocks))]:
        assert log[name] == [[1, 30, 180, 320]]
    assert log['upconv1'] == [[1, 120, 180, 320]]
    assert log['upconv2'] == [[1, 120, 360, 640]]
    assert log['pixel_shuffle'] == log['lrelu'] == [[1, 30, 360, 640], [1, 30, 720, 1280]]
    assert log['last_conv'] == log['core'] == [list(y.shape)] == [[1, 3, 720, 1280]]
    sr = values['last_conv'] + F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
    assert torch.equal(sr, values['core'])
    low = F.interpolate(sr.clamp(0, 1), size=x.shape[-2:], mode='bicubic', antialias=True, align_corners=False)
    expected = sr + F.interpolate((x - low).clamp(-.5 / 255, .5 / 255), scale_factor=4, mode='bicubic', align_corners=False)
    assert torch.isfinite(y).all() and torch.equal(y, expected)
    return dict(
        file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        checkpoint_bytes=path.stat().st_size,
        parameters=count(net), fp32_bytes=sum(p.numel()*p.element_size() for p in net.parameters()),
        modules=groups, block_parameters=count(b), block_units=units,
        meda_windows=[a.patch_size for a in blocks], shape_order='NCHW for features; token projections use the last axis',
        input_shape=list(x.shape), output_shape=list(y.shape), forward_hooks=log,
        verified_rgb_sum_and_consistency=True,
    )


if __name__ == '__main__':
    record = trace()
    folder = OUT / 'architecture'
    folder.mkdir(exist_ok=True)
    (folder / 'trace.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(record['parameters'], record['input_shape'], '->', record['output_shape'])
    print(record['block_units'])
