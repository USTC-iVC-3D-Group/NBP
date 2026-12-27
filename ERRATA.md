# Table I correction

[Next Bit Prediction, IEEE TPAMI 48(5), p. 5381](https://ieeexplore.ieee.org/abstract/document/11328862/)

Three percentages in the **lossless CR Gain** rows of Table I were calculated incorrectly. The corrections below use the bits per input point (bpp) values printed in the table.

| Anchor | Sequence | NBP bpp | Anchor bpp | Published CR Gain | Corrected CR Gain |
| --- | --- | ---: | ---: | ---: | ---: |
| G-PCC | loot | 0.579 | 0.712 | −23.0% | **−18.7%** |
| G-PCC | red&black | 0.681 | 0.834 | −22.5% | **−18.3%** |
| SparsePCGC | loot | 0.579 | 0.596 | −2.4% | **−2.9%** |

For each sequence, CR Gain = 100 × (NBP bpp / anchor bpp − 1)%. Negative values indicate a reduction in bitrate. For example, the comparison against G-PCC on loot gives 100 × (0.579 / 0.712 − 1) = −18.6798, which rounds to −18.7%.

## Effect on the averages

The six-sequence averages in Table I and the accompanying discussion on page 5381 should be read with the following recalculation. We average the six individual gains before rounding to one decimal place. The inputs are the three-decimal bpp values in the printed table.

| Anchor | Published mean | Recomputed mean | Rounded mean |
| --- | ---: | ---: | ---: |
| G-PCC | −22.0% | −20.6319% | **−20.6%** |
| SparsePCGC | −3.5% | −3.5539% | **−3.6%** |

The correction leaves the reported bpp measurements and the lossy BD-BR comparisons unchanged.
