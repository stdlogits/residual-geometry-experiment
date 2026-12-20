# Figures

Drawn by `scripts/figures.py` from `data/summary/` (no model). Each figure's footer names its findings section and source. They are drawn in [Logprob](https://github.com/stdlogits/logprob), as neuron-lens's figures are: r in the R-lens's cyan, s in the S-lens's violet, c, the core both lenses share, in a deep blue between them, d in the ink and the norm coordinates n in a light grey.

## 1. The coordinate sectors along depth: the core holds the readout through mid-depth, then gives it up to r and d

![The coordinate sectors along depth: the core holds the readout through mid-depth, then gives it up to r and d](22_sectors_depth.png)

Qwen3-8B's core is 365 coordinates at L8 and shrinks to 127 at L35 as the two lenses' top coordinates part; it carries 0.54-0.74 of the readout at L4-L22, then r and d take over (0.31-0.39 and 0.23-0.44 at L23-L35). Gemma 4's core carries 0.77-0.95 at L1-L7, collapses at L8-L10, and returns at L11 with its norm coordinate, which then holds most of the residual's energy (0.74-0.94 at L12-L26); late, d holds the most readout (0.49-0.63 at L40-L46). Of c, r, s and d, the core is the most token-bound and the most persistent through mid-depth in both models; Gemma's L4-L10 keep almost nothing four layers on.

## 2. The core is one block of coordinates; late, the R-lens leaves it for coordinates that were dark

![The core is one block of coordinates; late, the R-lens leaves it for coordinates that were dark](22_sector_map.png)

1,867 of Qwen3-8B's 4,096 coordinates are outside d at some layer, and 275 are in the core at half its layers or more: one block that runs the depth. Late, the R-lens's top coordinates move off it: of the 311 core coordinates at L16, 189 are s at L32 (still the S-lens's, no longer the R-lens's) and 69 still c, while 210 of the 323 r coordinates at L35 were d at L16. Gemma 4 draws the lenses' sets afresh at its early layers, so 3,665 of its 3,840 coordinates pass through them; its core forms at L11 and goes the same way late (131 of the 207 at L20 are s at L44, and 291 of the 356 r coordinates at L44 were d at L20).

## 3. Qwen3-8B's S-lens set holds through the depth while its R-lens set drifts; Gemma 4 starts its sets over at L8 and L11

![Qwen3-8B's S-lens set holds through the depth while its R-lens set drifts; Gemma 4 starts its sets over at L8 and L11](22_sector_overlap.png)

Qwen3-8B's core at L8 and L20 share 0.58 of their coordinates (Jaccard), at L8 and L32 0.15, as the core shrinks and the R-lens moves off it. Its S-lens set barely drifts (L8 against L32: 0.59) and its R-lens set does (0.16). In Gemma 4 nothing carries across L8 or L11 (the core at L4 against L12: 0.00); the core then holds through L28 (L12 against L28: 0.52), the R-lens set turns over again from L32 into a late block (L36 against L44: 0.69), and the S-lens set stays loose (four layers apart from L12: 0.15-0.50).

## 4. What removing each sector costs Qwen3-8B, layer by layer

![What removing each sector costs Qwen3-8B, layer by layer](22_sector_costs.png)

Removing the core costs most at L8-L12 (3.0-3.2 nats) and at most 0.17 from L29; keeping only the core costs least at L11-L17 and 5.76 at L35, and the two cross between L21 and L22. Through L11 the core removed at one position costs that position about what removing it everywhere does: it carries each position's own prediction. Removing d costs least mid-depth and most at the end, where removing it at one position costs as much as removing it everywhere.
