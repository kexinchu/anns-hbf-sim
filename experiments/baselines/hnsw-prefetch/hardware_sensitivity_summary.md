# Fixed-policy hardware sensitivity

Holdout prefix 256, no retuning. Modeled microseconds per query. Ordinary/rank are frozen host256-validation winners; Gorder uses budgets128/64, Porder128/128. Host0-resident skips already bank-resident speculative pages. These are fixed-policy sensitivities, not per-hardware optimal policies.

| Setting | Gorder none | Gorder ordinary | Gorder rank | Porder none | Porder ordinary | Porder rank |
|---|---:|---:|---:|---:|---:|---:|
| default | 223.546 | 108.316 | 107.983 | 225.418 | 108.700 | 108.810 |
| host0_resident | 224.416 | 155.347 | 154.923 | 226.196 | 155.704 | 155.951 |
| host32 | 224.399 | 150.585 | 137.554 | 226.183 | 151.385 | 151.164 |
| slots1 | 227.477 | 119.541 | 119.236 | 229.488 | 120.126 | 120.237 |
| slots4 | 221.937 | 97.559 | 98.409 | 224.000 | 98.532 | 98.607 |
| sense1 | 96.314 | 45.506 | 45.613 | 96.822 | 45.609 | 45.610 |
| sense12 | 910.013 | 447.183 | 445.031 | 919.243 | 449.529 | 449.929 |

Naive host0 retained in raw hardware_sensitivity.json is not the fair resident-aware comparison. Gorder matched ordinary64 diagnostics: corrected host0 154.883125us versus rank64 154.923125us; host32 ordinary64 137.711375us. See separately tuned host0 experiments for hardware-specific selection.
