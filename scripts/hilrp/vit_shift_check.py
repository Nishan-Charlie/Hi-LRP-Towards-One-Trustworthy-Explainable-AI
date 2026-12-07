"""Does a patch-aligned cyclic shift commute with the ViT forward pass? (premise of the equivariance theorem)"""
import torch
import timm

torch.manual_seed(0)
x = torch.randn(4, 3, 224, 224)
xs = torch.roll(x, shifts=(16, 32), dims=(2, 3))
for name in ("vit_base_patch16_224", "deit_base_patch16_224"):
    m = timm.create_model(name, pretrained=True).eval()
    with torch.no_grad():
        a, b = m(x), m(xs)
    pe = m.pos_embed[0, m.num_prefix_tokens:].detach()
    print(name, "max logit diff:", float((a - b).abs().max()),
          "| top1 same:", (a.argmax(1) == b.argmax(1)).tolist(),
          "| pos-embed std over positions:", round(float(pe.std(0).mean()), 4))
    m.pos_embed.data[:, m.num_prefix_tokens:] = pe.mean(0, keepdim=True)
    with torch.no_grad():
        a, b = m(x), m(xs)
    print("   position embedding made constant -> max logit diff:", float((a - b).abs().max()))
