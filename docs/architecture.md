# Network architecture

![Inference flow](../assets/architecture.svg)

The three networks have the same architecture (`cellroi.unet.UNet(1, 24, 4, {"fg": 1})`):

* 2D encoder-decoder with skip connections, depth 4;
* channel widths 24, 48, 96, 192, 384;
* each block: two 3 x 3 convolutions (no bias), each followed by GroupNorm (8 groups) and GELU;
* 2 x 2 max pooling down, 2 x 2 transposed convolution up;
* one 1 x 1 output head (one logit per pixel);
* input of any size: reflect-padded to a multiple of 16 and cropped back.

Parameters: 4,367,641 per network, 13,102,923 in total.

| Network | File | Role | Training target | Patch sampling |
|---|---|---|---|---|
| U24 | `u24_full.pt` | primary foreground Pu | gold and silver foreground | random augmented crops, centred mostly on foreground |
| GMS25 | `gms25_full.pt` | complementary foreground Pg | same as U24 | 6 of 8 patches as U24, 2 of 8 guided to gold-annotated cells |
| B0 | `b0_full.pt` | regional markers Pm | gold tracking regions (TRA > 0) | crops centred mostly on tracking regions |
